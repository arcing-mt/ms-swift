# Copyright (c) ModelScope Contributors. All rights reserved.
import ctypes
import json
import os
import subprocess
import torch
import unittest
from importlib.util import find_spec
from pathlib import Path
from threading import Lock
from transformers.utils import is_torch_musa_available
from types import SimpleNamespace
from unittest.mock import Mock, patch

from swift.callbacks.musa_ce_allgather import MusaCeAllGatherCallback, _McclAllGather
from swift.callbacks.musa_moe_reduce import _SCATTER, MusaMoEReduceCallback
from swift.model.models.glm_musa_native import _SharedGateUp


class TestGlmLayouts(unittest.TestCase):

    def test_shared_gate_up(self):
        x, g, u = [
            torch.randn(*shape, dtype=torch.float64, requires_grad=True) for shape in ((2, 5, 7), (3, 7), (3, 7))
        ]
        joined = _SharedGateUp.apply(x, g, u)
        original = torch.cat((x @ g.t(), x @ u.t()), -1)
        torch.testing.assert_close(joined, original)
        dy = torch.randn_like(joined)
        for a, b in zip(torch.autograd.grad(joined, (x, g, u), dy), torch.autograd.grad(original, (x, g, u), dy)):
            torch.testing.assert_close(a, b)

    @unittest.skipUnless(is_torch_musa_available(), 'requires a MUSA device')
    def test_layout_and_gradients(self):
        from swift.model.models.glm_musa_native import native_interleaved_rope
        from swift.model.models.glm_musa_qkv import _pack_q_rope, _PackKV

        options = dict(device='musa', dtype=torch.bfloat16)
        q = torch.randn(2, 17, 20, 256, **options).transpose(1, 2).requires_grad_()
        k = torch.randn(2, 1, 17, 576, **options)[..., 512:].requires_grad_()
        x = torch.randn(2, 1, 17, 20 * 448, **options).requires_grad_()
        for tables in (1, 2):
            angles = torch.randn(tables, 17, 32, device='musa').repeat(1, 1, 2)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            query, rot = _pack_q_rope(q, k, cos, sin)
            key, value = _PackKV.apply(x, rot)
            qr, kr = native_interleaved_rope(q[..., 192:], k, cos, sin)
            a, b = x.view(2, 17, 20, 448).transpose(1, 2).split([192, 256], dim=-1)
            reference = (torch.cat((q[..., :192], qr), -1), torch.cat((a, kr.expand(-1, 20, -1, -1)), -1), b)
            actual = (query, key, value)
            dy = (torch.randn_like(query), torch.randn_like(key), torch.randn(2, 17, 20, 256,
                                                                              **options).transpose(1, 2))
            grads = torch.autograd.grad(actual, (q, k, x), dy)
            targets = torch.autograd.grad(reference, (q, k, x), dy)
            for out, expected in zip(actual + grads, reference + targets):
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @unittest.skipUnless(
        find_spec('triton') and find_spec('transformers.models.glm4_moe_lite'), 'requires Triton and GLM-4 MoE Lite')
    def test_loader_scoping(self):
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (Glm4MoeLiteAttention, Glm4MoeLiteConfig,
                                                                              Glm4MoeLiteMLP, Glm4MoeLiteMoE)

        from swift.model.models.glm import Glm4MoeLiteLoader, ModelLoader
        from swift.model.models.glm_musa_native import native_mlp, shared_mlp
        from swift.model.models.glm_musa_qkv import qkv_attention

        config = Glm4MoeLiteConfig(
            hidden_size=32,
            intermediate_size=64,
            moe_intermediate_size=32,
            n_routed_experts=4,
            q_lora_rank=16,
            kv_lora_rank=16)
        model = torch.nn.ModuleList([Glm4MoeLiteAttention(config, 0), Glm4MoeLiteMLP(config), Glm4MoeLiteMoE(config)])
        loader = object.__new__(Glm4MoeLiteLoader)
        loader.experts_impl = None
        with patch.object(
                ModelLoader, 'get_model', return_value=model), patch.dict(
                    os.environ,
                    MUSA_NATIVE_GLM_KERNELS='true',
                    MUSA_QKV_LAYOUT='true',
                    MUSA_MOE_SHARED='true',
                    MUSA_KV_DIRECT_BACKWARD='true'):
            loader.get_model('.')
        self.assertIs(model[0].forward.__func__, qkv_attention)
        self.assertIs(model[1].forward.__func__, native_mlp)
        self.assertIs(model[2].shared_experts.forward.__func__, shared_mlp)


class TestMoEReduce(unittest.TestCase):

    def test_launcher_keeps_ce_on_multiple_nodes(self):
        launcher = Path(__file__).resolve().parents[2] / 'train_glm47_flash_zero3.sh'
        env = dict(
            PATH=os.environ['PATH'],
            SWIFT_PYTHON='/bin/echo',
            NNODES='2',
            MASTER_ADDR='localhost',
            MASTER_PORT='29500',
            NODE_RANK='0')
        cmd = subprocess.check_output(['bash', str(launcher)], env=env, text=True).split()
        self.assertIn('--nnodes=2', cmd)
        self.assertLess(cmd.index('musa_ce_allgather'), cmd.index('musa_moe_reduce'))
        config = json.loads(Path(cmd[cmd.index('--deepspeed') + 1]).read_text())
        self.assertEqual(config['zero_optimization']['reduce_bucket_size'], 33554432)

    @unittest.skipUnless(find_spec('deepspeed'), 'requires DeepSpeed')
    def test_multinode_raises(self):
        trainer = Mock(is_deepspeed_enabled=True)
        trainer.model_wrapped.zero_optimization_stage.return_value = 3
        with patch.dict(os.environ, LOCAL_WORLD_SIZE='8'), \
                patch.object(torch.distributed, 'is_initialized', return_value=True), \
                patch.object(torch.distributed, 'get_world_size', return_value=16):
            with self.assertRaisesRegex(ValueError, 'single-node'):
                MusaCeAllGatherCallback(None, trainer).on_train_begin(None, None, None)

    @unittest.skipUnless(is_torch_musa_available(), 'requires a MUSA device')
    def test_ce_predivide(self):
        grad = torch.arange(8, dtype=torch.bfloat16, device='musa')
        window = torch.empty_like(grad)
        output = grad[4:]
        ace = object.__new__(_McclAllGather)
        ace.lock, ace.stream, ace.device = Lock(), torch.musa.Stream(), grad.device
        ace.send, ace.capacity = ctypes.c_void_p(window.data_ptr()), window.nbytes
        ace._bf16_window, ace.world_size = None, 2
        ace.scatter, ace.comm = Mock(), Mock()
        ace.reduce_scatter_avg(grad, output).synchronize()
        torch.testing.assert_close(window, grad / 2, rtol=0, atol=0)
        ace.scatter.assert_called_once_with(ace.send, output.data_ptr(), 4, 9, 0, ace.comm, ace.stream)

    @unittest.skipUnless(
        find_spec('deepspeed') and find_spec('transformers.models.glm4_moe_lite'),
        'requires DeepSpeed and GLM-4 MoE Lite')
    def test_bucket_routing(self):
        from deepspeed import comm as dist
        from deepspeed.comm.reduce_op import ReduceOp
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteMoE

        for avg, early in [(True, False), (True, True), (False, True)]:
            stream = Mock()
            musa = SimpleNamespace(current_stream=lambda: stream, default_stream=lambda: stream)
            with self.subTest(avg=avg, early=early), patch.object(dist, 'reduce_scatter_fn') as scatter, \
                    patch.object(dist, 'get_rank', return_value=1), \
                    patch.object(dist, 'get_world_size', return_value=2), \
                    patch.object(torch, 'musa', musa, create=True), \
                    patch.dict(os.environ, MUSA_MOE_AVG=str(avg), MUSA_MOE_EARLY_CE=str(early)):
                gate, down, other = [torch.nn.Parameter(torch.zeros(8, dtype=torch.bfloat16)) for _ in range(3)]
                for p in (gate, down, other):
                    p.grad = torch.arange(8, dtype=torch.bfloat16)
                    p.ds_numel = 8
                    p.ds_z3_leaf_module = True
                opt = Mock(
                    reduce_and_partition_stream=stream,
                    gradient_accumulation_dtype=torch.float,
                    dtype=torch.bfloat16,
                    gradient_accumulation_steps=1,
                    reduce_bucket_size=4,
                    reduce_scatter=True,
                    postscale_gradients=True,
                    gradient_predivide_factor=1,
                    all2all_process_group=None,
                    zenflow=False,
                    offload_optimizer=False,
                    use_muon=False)
                opt._gradient_averaging_world_size.return_value = 2
                opt.get_param_comm_dtype.return_value = torch.bfloat16
                original = getattr(opt, _SCATTER)
                layer = Mock(spec=Glm4MoeLiteMoE)
                layer.experts = SimpleNamespace(gate_up_proj=gate, down_proj=down)
                engine = Mock(optimizer=opt)
                engine.module.modules.return_value = [layer]
                engine.zero_optimization_stage.return_value = 3
                ag = MusaCeAllGatherCallback(None, None)
                ag.ace = Mock(rank=1, world_size=2)
                trainer = Mock(model_wrapped=engine, is_deepspeed_enabled=True)
                cb = MusaMoEReduceCallback(None, trainer)
                if early:
                    trainer.callback_handler.callbacks = []
                    with self.assertRaisesRegex(ValueError, 'initialized musa_ce_allgather'):
                        cb.on_train_begin(None, None, None)
                trainer.callback_handler.callbacks = [ag]
                cb.on_train_begin(None, None, None)
                cb.on_step_begin(None, None, None)
                reduce = getattr(opt, _SCATTER)
                if early:
                    down.grad = None
                    down.backward(torch.arange(8, dtype=torch.bfloat16))
                    ag.ace.reduce_scatter_avg.assert_called_once()
                reduce([gate], torch.bfloat16)
                shard, = reduce([down], torch.bfloat16)
                torch.testing.assert_close(shard, torch.arange(4, 8, dtype=torch.float))
                self.assertEqual(scatter.call_count, (2 - int(early)) if avg else 0)
                self.assertEqual(original.call_count, int(not avg))
                for call in scatter.call_args_list:
                    self.assertEqual(call.kwargs['op'], ReduceOp.AVG)
                self.assertEqual(stream.wait_event.call_count, int(early))
                cb.on_step_end(None, None, None)
                with self.assertRaisesRegex(RuntimeError, 'Duplicate'):
                    reduce([down], torch.bfloat16)
                reduce([other], torch.bfloat16)
                original.assert_called_with([other], torch.bfloat16)
                cb.on_train_end(None, None, None)
                self.assertIs(getattr(opt, _SCATTER), original)
