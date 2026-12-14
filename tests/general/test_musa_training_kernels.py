# Copyright (c) ModelScope Contributors. All rights reserved.
import copy
import os
import torch
import unittest
from transformers.utils import is_torch_musa_available
from types import SimpleNamespace
from unittest.mock import patch

from swift.optimizers import optimizers_map


class TestGlmRMSNormRegistration(unittest.TestCase):

    def test_opt_in_is_scoped_to_loaded_model(self):
        try:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRMSNorm
        except ImportError:
            self.skipTest('requires glm4_moe_lite in transformers')
        from swift.model.models.glm import Glm4MoeLiteLoader, ModelLoader, _glm4_musa_rms_norm

        norm = Glm4MoeLiteRMSNorm(8, eps=1e-5)
        default = copy.deepcopy(norm)
        loader = object.__new__(Glm4MoeLiteLoader)
        loader.experts_impl = None
        with patch.object(ModelLoader, 'get_model', side_effect=[default, norm]):
            with patch.dict(os.environ, MUSA_RMS_NORM='false'):
                loader.get_model('.')
            with patch.dict(os.environ, MUSA_RMS_NORM='true'):
                loader.get_model('.')
        self.assertIs(default.forward.__func__, Glm4MoeLiteRMSNorm.forward)
        self.assertIs(norm.forward.__func__, _glm4_musa_rms_norm)
        x = torch.randn(2, 8)
        torch.testing.assert_close(norm(x), default(x), rtol=0, atol=0)


class TestGlmDirectKV(unittest.TestCase):

    def test_packed_kv_layout(self):
        from swift.model.models.glm_musa_native import _PackKV
        for batch, seq in [(1, 7), (3, 11)]:
            projected = torch.randn(batch, 1, seq, 3 * (4 + 6), requires_grad=True)
            rotary = torch.randn(batch, 1, seq, 2, requires_grad=True)
            key, value = _PackKV.apply(projected, rotary, 4, 6)
            k, v = projected.view(batch, seq, 3, 10).transpose(1, 2).split((4, 6), dim=-1)
            torch.testing.assert_close(key, torch.cat((k, rotary.expand(-1, 3, -1, -1)), dim=-1))
            torch.testing.assert_close(value, v)
            dk, dv = torch.randn_like(key), torch.randn_like(value)
            dx, dr = torch.autograd.grad((key, value), (projected, rotary), (dk, dv))
            packed = torch.cat((dk[..., :4], dv), dim=-1).transpose(1, 2).reshape_as(projected)
            torch.testing.assert_close(dx, packed)
            torch.testing.assert_close(dr, dk[..., 4:].sum(1, keepdim=True))


class TestGlmChunkedCrossEntropy(unittest.TestCase):

    @unittest.skipUnless(is_torch_musa_available(), 'requires a MUSA device')
    def test_chunked_head_loss_predictions_and_gradients(self):
        from swift.model.models.glm_musa_cross_entropy import _ChunkedLinearCrossEntropy

        torch.manual_seed(42)
        hidden = torch.randn(2, 23, 64, device='musa', dtype=torch.bfloat16, requires_grad=True)
        weight = torch.randn(128, 64, device='musa', dtype=torch.bfloat16, requires_grad=True)
        labels = torch.randint(128, (2, 23), device='musa')
        labels[:, :4] = -100
        logits = torch.nn.functional.linear(hidden, weight)
        reference = torch.nn.functional.cross_entropy(logits.flatten(0, 1).float(), labels.flatten())
        loss, predictions = _ChunkedLinearCrossEntropy.apply(hidden, weight, labels, 16)
        torch.testing.assert_close(loss, reference, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(predictions, logits.argmax(dim=-1))
        grads = torch.autograd.grad(loss * 0.25, (hidden, weight))
        expected = torch.autograd.grad(reference * 0.25, (hidden, weight))
        for grad, target in zip(grads, expected):
            relative_error = (grad.float() - target.float()).norm() / target.float().norm()
            self.assertLess(relative_error.item(), 0.01)

    def test_loss_and_logits_gradient(self):
        from transformers.loss.loss_utils import ForCausalLMLoss

        from swift.model.models.glm_musa_cross_entropy import glm_chunked_causal_lm_loss

        generator = torch.Generator().manual_seed(42)
        vocab = 83
        values = torch.randn(4, 133, vocab, dtype=torch.bfloat16, generator=generator)
        labels = torch.randint(vocab, (4, 133), generator=generator)
        labels[:, :13] = -100
        for device in (['cpu', 'musa'] if is_torch_musa_available() else ['cpu']):
            logits = values.to(device).requires_grad_()
            targets = labels.to(device)
            for kwargs in ({}, {'shift_labels': targets, 'num_items_in_batch': torch.tensor(700)}):
                with self.subTest(device=device, shifted='shift_labels' in kwargs):
                    expected = ForCausalLMLoss(logits, targets, vocab, **kwargs)
                    actual = glm_chunked_causal_lm_loss(logits, targets, vocab, **kwargs)
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
                    grad, = torch.autograd.grad(actual * 0.25, logits)
                    reference, = torch.autograd.grad(expected * 0.25, logits)
                    torch.testing.assert_close(grad, reference, rtol=0, atol=0)


@unittest.skipUnless(is_torch_musa_available(), 'requires a MUSA device')
class TestMusaTrainingKernels(unittest.TestCase):

    def test_glm4_packed_swiglu(self):
        from swift.model.models.glm_musa_swiglu import PackedSwiGLU

        torch.manual_seed(42)
        x = torch.randn(13, 70, device='musa', dtype=torch.bfloat16)
        # These input/gradient pairs expose rounding differences in Triton exp versus native MUSA sigmoid.
        x[0, :3] = x.new_tensor([-7.9375, -8.5625, -14.75])
        x[0, 35:38] = 1
        x.requires_grad_()
        dy = torch.randn_like(x)[:, ::2]
        dy[0, :3] = dy.new_tensor([1.0078125, 1.1484375, 1.484375])
        dy.requires_grad_()
        g, u = x.chunk(2, dim=-1)
        ref = torch.nn.functional.silu(g.float()).to(x.dtype) * u
        out = PackedSwiGLU.apply(x)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        for higher_order in (False, True):
            grad, = torch.autograd.grad(out, x, dy, create_graph=higher_order, retain_graph=True)
            target, = torch.autograd.grad(ref, x, dy, create_graph=higher_order, retain_graph=True)
            torch.testing.assert_close(grad, target, atol=0, rtol=0)
            if higher_order:
                upstream = torch.randn_like(x)
                for actual, expected in zip(
                        torch.autograd.grad(grad, (x, dy), upstream), torch.autograd.grad(target, (x, dy), upstream)):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_glm4_split_swiglu(self):
        from swift.model.models.glm_musa_swiglu import SplitSwiGLU

        torch.manual_seed(42)
        gate = torch.randn(7, 35, device='musa', dtype=torch.bfloat16, requires_grad=True)
        up = torch.randn_like(gate)
        dy = torch.randn(7, 70, device='musa', dtype=gate.dtype)[:, ::2]
        for train_up in (False, True):
            up.requires_grad_(train_up)
            inputs = (gate, up) if train_up else (gate, )
            ref = torch.nn.functional.silu(gate) * up
            out = SplitSwiGLU.apply(gate, up)
            torch.testing.assert_close(out, ref, atol=0, rtol=0)
            for higher_order in (False, True):
                grad = torch.autograd.grad(out, inputs, dy, create_graph=higher_order, retain_graph=True)
                target = torch.autograd.grad(ref, inputs, dy, create_graph=higher_order, retain_graph=True)
                for actual, expected in zip(grad, target):
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                if higher_order:
                    upstream = torch.randn_like(gate)
                    actual = torch.autograd.grad(grad[0], inputs, upstream)
                    expected = torch.autograd.grad(target[0], inputs, upstream)
                    for a, b in zip(actual, expected):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_glm4_mlp_swiglu_registration(self):
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteMLP

        from swift.model.models.glm import Glm4MoeLiteLoader, ModelLoader, _glm4_musa_mlp

        config = SimpleNamespace(hidden_size=32, intermediate_size=64, hidden_act='silu')
        model = torch.nn.ModuleList([Glm4MoeLiteMLP(config), Glm4MoeLiteMLP(config, intermediate_size=16)])
        default = copy.deepcopy(model)
        loader = object.__new__(Glm4MoeLiteLoader)
        loader.experts_impl = None
        with patch.object(ModelLoader, 'get_model', side_effect=[default, model]):
            with patch.dict(os.environ, MUSA_MLP_SWIGLU='false'):
                loader.get_model('.')
            with patch.dict(os.environ, MUSA_MLP_SWIGLU='true'):
                loader.get_model('.')
        for original, patched in zip(default, model):
            self.assertIs(original.forward.__func__, Glm4MoeLiteMLP.forward)
            self.assertIs(patched.forward.__func__, _glm4_musa_mlp)
            for device in ('cpu', 'musa'):
                original.to(device=device, dtype=torch.bfloat16)
                patched.to(device=device, dtype=torch.bfloat16)
                x = torch.randn(2, 11, 32, device=device, dtype=torch.bfloat16, requires_grad=True)
                dy = torch.randn_like(x)
                actual, expected = patched(x), original(x)
                torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                grads = torch.autograd.grad(actual, (x, *patched.parameters()), dy)
                targets = torch.autograd.grad(expected, (x, *original.parameters()), dy)
                for a, b in zip(grads, targets):
                    torch.testing.assert_close(a, b, atol=0, rtol=0)

    def test_glm4_top4_dispatch_backward(self):
        from swift.model.models.glm_musa_moe import _Dispatch, _DispatchTop4

        torch.manual_seed(42)
        tokens, width = 71, 517
        rows = torch.randperm(tokens * 4, device='musa').view(4, tokens).T
        token_ids = rows.new_empty(tokens * 4)
        token_ids[rows] = torch.arange(tokens, device='musa')[:, None]
        x = torch.randn(tokens, width, device='musa', dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(tokens * 4, width * 2, device='musa', dtype=x.dtype)[:, ::2]
        # Sequential BF16 addition gives 2 in reverse order and 0 in forward order.
        for slot, value in enumerate((256, 1, 1, -256)):
            dy[rows[:, slot], 0] = value
        dy.requires_grad_()
        ref = _Dispatch.apply(x, token_ids, rows)
        out = _DispatchTop4.apply(x, token_ids, rows)
        torch.testing.assert_close(out, ref, atol=0, rtol=0)
        for create_graph in (False, True):
            actual, = torch.autograd.grad(out, x, dy, create_graph=create_graph, retain_graph=True)
            expected, = torch.autograd.grad(ref, x, dy, create_graph=create_graph, retain_graph=True)
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)
            self.assertTrue((actual[:, 0] == 2).all().item())
            if create_graph:
                upstream = torch.randn_like(x)
                dgrad, = torch.autograd.grad(actual, dy, upstream)
                dgrad_ref, = torch.autograd.grad(expected, dy, upstream)
                torch.testing.assert_close(dgrad, dgrad_ref, atol=0, rtol=0)

    def test_glm4_top4_combine(self):
        from swift.model.models.glm_musa_combine import WeightedCombine4, WeightedCombine4FusedBackward
        from swift.model.models.glm_musa_moe import _Combine

        torch.manual_seed(42)
        tokens, width = 71, 517
        rows = torch.randperm(tokens * 4, device='musa').view(tokens, 4)
        token_ids = rows.new_empty(tokens * 4)
        token_ids[rows] = torch.arange(tokens, device='musa')[:, None]
        values = torch.randn(tokens * 4, width * 2, device='musa', dtype=torch.bfloat16)[:, ::2].requires_grad_()
        weights = torch.rand(tokens * 4, 2, device='musa')[:, :1].requires_grad_()
        dy = torch.randn(tokens, width * 2, device='musa', dtype=torch.bfloat16)[:, ::2]
        ref = _Combine.apply((values * weights).to(values.dtype), rows, token_ids)
        inputs = (values, weights)
        expected = torch.autograd.grad(ref, inputs, dy)
        for impl in (WeightedCombine4, WeightedCombine4FusedBackward):
            actual = impl.apply(values, weights, rows, token_ids)
            torch.testing.assert_close(actual, ref, atol=0, rtol=0)
            for result, target in zip(torch.autograd.grad(actual, inputs, dy), expected):
                torch.testing.assert_close(result, target, atol=0, rtol=0)
        for i in range(2):
            args = tuple(t if j == i else t.detach() for j, t in enumerate(inputs))
            actual = WeightedCombine4FusedBackward.apply(*args, rows, token_ids)
            grad, = torch.autograd.grad(actual, args[i], dy)
            torch.testing.assert_close(grad, expected[i], atol=0, rtol=0)

    def test_glm4_top4_combine_multi_tile(self):
        from swift.model.models.glm_musa_combine import WeightedCombine4, WeightedCombine4FusedBackward

        torch.manual_seed(42)
        tokens = 71
        rows = torch.randperm(tokens * 4, device='musa').view(tokens, 4)
        token_ids = rows.new_empty(tokens * 4)
        token_ids[rows] = torch.arange(tokens, device='musa')[:, None]
        weights = torch.rand(tokens * 4, 1, device='musa', dtype=torch.float32, requires_grad=True)
        for width, stride in ((2048, 1), (2051, 2)):
            with self.subTest(width=width, stride=stride):
                values = torch.randn(tokens * 4, width * stride, device='musa', dtype=torch.bfloat16)
                values = values[:, ::stride].requires_grad_()
                dy = torch.randn(tokens, width * stride, device='musa', dtype=values.dtype)[:, ::stride]
                args = (values, weights, rows, token_ids)
                ref = WeightedCombine4.apply(*args)
                out = WeightedCombine4FusedBackward.apply(*args)
                expected = torch.autograd.grad(ref, (values, weights), dy)
                actual = torch.autograd.grad(out, (values, weights), dy)
                for result, target in zip(actual, expected):
                    torch.testing.assert_close(result, target, atol=0, rtol=0)

    def test_glm4_router_ties_and_group_selection(self):
        try:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (Glm4MoeLiteConfig,
                                                                                  Glm4MoeLiteTopkRouter)
        except ImportError:
            self.skipTest('requires glm4_moe_lite in transformers')
        from swift.model.models.glm import _glm4_musa_router

        torch.manual_seed(42)
        cfg = Glm4MoeLiteConfig(hidden_size=16, n_routed_experts=8, num_experts_per_tok=4, n_group=1, topk_group=1)
        router = Glm4MoeLiteTopkRouter(cfg).to('musa')
        x = torch.randn(3, 5, 16, device='musa', dtype=torch.bfloat16, requires_grad=True)
        for tied, groups, normalize in ((True, 1, True), (False, 1, True), (False, 1, False), (False, 2, True)):
            with torch.no_grad():
                router.num_group = groups
                router.norm_topk_prob = normalize
                if tied:
                    router.weight.zero_()
                    router.e_score_correction_bias.zero_()
                else:
                    router.weight.normal_()
                    router.e_score_correction_bias.normal_()
            expected = router(x)
            actual = _glm4_musa_router(router, x)
            for result, ref in zip(actual, expected):
                torch.testing.assert_close(result, ref, atol=0, rtol=0)
            dy = tuple(torch.randn_like(y) for y in expected[:2])
            ref = torch.autograd.grad(expected[:2], (x, router.weight), dy)
            grads = torch.autograd.grad(actual[:2], (x, router.weight), dy)
            for result, target in zip(grads, ref):
                torch.testing.assert_close(result, target, atol=0, rtol=0)

    def test_glm4_interleaved_rope(self):
        try:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import apply_rotary_pos_emb_interleave
        except ImportError:
            self.skipTest('requires GLM-4 interleaved RoPE in transformers')
        from swift.model.models.glm_musa_rope import glm_interleaved_rope

        torch.manual_seed(42)
        options = dict(device='musa', dtype=torch.bfloat16)
        q = torch.randn(2, 17, 3, 96, **options)[..., 32:].transpose(1, 2).requires_grad_()
        k = torch.randn(2, 17, 1, 96, **options)[..., 32:].transpose(1, 2).requires_grad_()
        dy = tuple(torch.randn(*v.shape, 2, **options)[..., 1] for v in (q, k))
        for batches, angle_grad in ((1, False), (2, False), (2, True)):
            with self.subTest(batches=batches, angle_grad=angle_grad):
                cos, sin = (
                    torch.randn(batches, 17, 128, **options)[..., ::2].requires_grad_(angle_grad) for _ in range(2))
                expected = apply_rotary_pos_emb_interleave(q, k, cos, sin)
                actual = glm_interleaved_rope(q, k, cos, sin)
                inputs = (q, k, cos, sin) if angle_grad else (q, k)
                ref = torch.autograd.grad(expected, inputs, dy)
                grads = torch.autograd.grad(actual, inputs, dy)
                for result, target in zip((*actual, *grads), (*expected, *ref)):
                    torch.testing.assert_close(result, target, atol=0, rtol=0)

    def test_glm4_native_rope_batch_positions(self):
        from swift.model.models.glm_musa_native import native_interleaved_rope

        torch.manual_seed(42)
        options = dict(device='musa', dtype=torch.bfloat16)
        q = torch.randn(2, 17, 3, 96, **options)[..., 32:].transpose(1, 2).requires_grad_()
        k = torch.randn(2, 17, 1, 96, **options)[..., 32:].transpose(1, 2).requires_grad_()
        dy = tuple(torch.randn_like(x) for x in (q, k))
        for tables in (1, 2):
            angles = torch.randn(tables, 17, 32, device='musa').repeat(1, 1, 2)
            cos, sin = angles.cos().bfloat16(), angles.sin().bfloat16()
            actual = native_interleaved_rope(q, k, cos, sin)
            phase = torch.atan2(sin.float(), cos.float())

            def reference(x):
                outputs = []
                for i, sample in enumerate(x):
                    seq_first = sample.transpose(0, 1).unsqueeze(1).contiguous()
                    y = torch.rope(seq_first, phase[i % tables], False, False, True)
                    outputs.append(y.squeeze(1).transpose(0, 1))
                return torch.stack(outputs)

            expected = tuple(reference(x) for x in (q, k))
            grads = torch.autograd.grad(actual, (q, k), dy)
            targets = torch.autograd.grad(expected, (q, k), dy)
            for result, target in zip((*actual, *grads), (*expected, *targets)):
                torch.testing.assert_close(result, target, atol=0, rtol=0)

    def test_glm4_sorted_experts(self):
        try:
            from transformers.integrations.moe import ALL_EXPERTS_FUNCTIONS
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteExperts
        except ImportError:
            self.skipTest('requires glm4_moe_lite and the Transformers experts registry')
        from swift.model.models.glm import Glm4MoeLiteLoader, ModelLoader

        torch.manual_seed(42)
        cfg = Glm4MoeLiteConfig(hidden_size=16, moe_intermediate_size=8, n_routed_experts=4)
        cfg._experts_implementation = 'eager'
        model = Glm4MoeLiteExperts(cfg).to(device='musa', dtype=torch.bfloat16)
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.1)
        loader = object.__new__(Glm4MoeLiteLoader)
        loader.experts_impl = 'musa_sorted'
        with patch.dict(ALL_EXPERTS_FUNCTIONS._global_mapping):
            with patch.object(ModelLoader, 'get_model', return_value=model), patch.dict(os.environ, MUSA_RMS_NORM='0'):
                loader.get_model('.')
            # Expert 2 is unused. Every active expert receives slots in a different token order.
            ids = torch.tensor([[3, 0], [1, 3], [3, 1], [0, 1], [1, 0]], device='musa')
            x = torch.randn(5, 16, device='musa', dtype=torch.bfloat16, requires_grad=True)
            dy = torch.randn_like(x)
            for dtype in (torch.float32, torch.bfloat16):
                weights = torch.rand(ids.shape, device='musa', dtype=dtype, requires_grad=True)
                results = []
                for impl in ('eager', 'musa_sorted'):
                    cfg._experts_implementation = impl
                    y = model(x, ids, weights)
                    grads = torch.autograd.grad(y, (x, weights, *model.parameters()), dy)
                    results.append((y, *grads))
                for expected, actual in zip(*results):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_glm4_rms_norm(self):
        try:
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteRMSNorm
        except ImportError:
            self.skipTest('requires glm4_moe_lite in transformers')
        from swift.model.models.glm import _glm4_musa_rms_norm

        torch.manual_seed(42)
        for width in (512, 768, 2048):
            with self.subTest(width=width):
                original = Glm4MoeLiteRMSNorm(width, eps=1e-5).to(device='musa', dtype=torch.bfloat16)
                with torch.no_grad():
                    original.weight.uniform_(0.5, 1.5)
                fused = copy.deepcopy(original)
                stride = 576 if width == 512 else width
                x = torch.randn(2, 9, stride, device='musa', dtype=torch.bfloat16)[..., :width].requires_grad_()
                y = x.detach().requires_grad_()
                ref = original(x)
                actual = _glm4_musa_rms_norm(fused, y)
                grad = torch.randn_like(ref)
                ref.backward(grad)
                actual.backward(grad)
                for result, expected in ((actual, ref), (y.grad, x.grad), (fused.weight.grad, original.weight.grad)):
                    torch.testing.assert_close(result, expected, atol=0, rtol=0)

    def test_glm4_mate_experts(self):
        try:
            import mate.gemm
            from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteConfig, Glm4MoeLiteExperts
        except ImportError:
            self.skipTest('requires MATE and GLM-4 MoE Lite')
        from swift.model.models.glm_musa_moe import glm_mate_experts

        torch.manual_seed(42)
        cfg = Glm4MoeLiteConfig(hidden_size=512, moe_intermediate_size=256, n_routed_experts=4)
        cfg._experts_implementation = 'eager'
        model = Glm4MoeLiteExperts(cfg).to(device='musa', dtype=torch.bfloat16)
        for param in model.parameters():
            torch.nn.init.normal_(param, std=0.04)
        x = torch.randn(257, 512, device='musa', dtype=torch.bfloat16, requires_grad=True)
        ids = torch.rand(257, 3, device='musa').topk(2).indices  # Expert 3 has no tokens.
        w = torch.rand(257, 2, dtype=torch.float32, device='musa', requires_grad=True)
        dy = torch.randn_like(x)
        ref = model(x, ids, w)
        params = (x, w, model.gate_up_proj, model.down_proj)
        ref_grads = torch.autograd.grad(ref, params, dy)
        for native_forward in (False, True):
            actual = glm_mate_experts(model, x, ids, w, native_forward=native_forward)
            grads = torch.autograd.grad(actual, params, dy)
            if native_forward:
                torch.testing.assert_close(actual, ref, rtol=0, atol=0)
                torch.testing.assert_close(grads[1], ref_grads[1], rtol=0, atol=0)
                model._musa_moe_direct_output = True
                direct = glm_mate_experts(model, x, ids, w, native_forward=True)
                direct_grads = torch.autograd.grad(direct, params, dy)
                for result, expected in zip((direct, *direct_grads), (actual, *grads)):
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
            for result, expected in zip((actual, *grads), (ref, *ref_grads)):
                error = (result.float() - expected.float()).norm() / expected.float().norm()
                self.assertLess(error.item(), 5e-4)
            for dw in grads[2:]:
                self.assertEqual(dw[3].count_nonzero().item(), 0)

    def test_adamw_updates(self):
        model = torch.nn.Linear(8, 8).to('musa')
        reference = copy.deepcopy(model)
        args = SimpleNamespace(
            learning_rate=0.003, adam_beta1=0.8, adam_beta2=0.95, adam_epsilon=1e-6, weight_decay=0.2)
        trainer = SimpleNamespace(model=model, optimizer=None, get_decay_parameter_names=lambda m: ['weight'])
        actual = optimizers_map['musa_fused_adamw'](args, trainer).create_optimizer()
        groups = [
            {
                'params': [reference.weight],
                'weight_decay': args.weight_decay
            },
            {
                'params': [reference.bias],
                'weight_decay': 0.0
            },
        ]
        expected = torch.optim.AdamW(
            groups,
            lr=args.learning_rate,
            betas=(args.adam_beta1, args.adam_beta2),
            eps=args.adam_epsilon,
            foreach=False)
        for _ in range(3):
            for p, q in zip(model.parameters(), reference.parameters()):
                p.grad = torch.randn_like(p)
                q.grad = p.grad.clone()
            actual.step()
            expected.step()
            for p, q in zip(model.parameters(), reference.parameters()):
                torch.testing.assert_close(p, q)
