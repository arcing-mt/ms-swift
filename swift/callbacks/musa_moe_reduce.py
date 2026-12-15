# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reduce full routed-expert gradients in GLM ZeRO-3 training."""
import torch

from swift.utils import get_env_args, get_logger
from .base import TrainerCallback
from .musa_ce_allgather import MusaCeAllGatherCallback

logger = get_logger()
_SCATTER = '_DeepSpeedZeroOptimizer_Stage3__avg_scatter_grads'


class MusaMoEReduceCallback(TrainerCallback):
    """Use MCCL AVG at bucket consumption or schedule the down projection on the CE stream."""

    def on_train_begin(self, args, state, control, **kwargs):
        from deepspeed import comm as dist
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteMoE

        engine = self.trainer.model_wrapped
        if not self.trainer.is_deepspeed_enabled or engine.zero_optimization_stage() != 3:
            raise ValueError('musa_moe_reduce requires DeepSpeed ZeRO-3')
        self.avg = get_env_args('MUSA_MOE_AVG', bool, False)
        early = get_env_args('MUSA_MOE_EARLY_CE', bool, False)
        if not (self.avg or early):
            raise ValueError('musa_moe_reduce requires MUSA_MOE_AVG or MUSA_MOE_EARLY_CE')
        experts = [m.experts for m in engine.module.modules() if isinstance(m, Glm4MoeLiteMoE)]
        if not experts:
            raise ValueError('musa_moe_reduce requires GLM-4 MoE Lite routed experts')
        self.optimizer = opt = engine.optimizer
        self.original = getattr(opt, _SCATTER)
        self.group = opt._get_param_partition_group(experts[0].down_proj)
        self.size = dist.get_world_size(group=self.group)
        self.rank = dist.get_rank(group=self.group)
        if not (opt.reduce_scatter and opt.postscale_gradients and opt.gradient_predivide_factor == 1
                and opt.all2all_process_group is None and opt.dtype == torch.bfloat16 and not opt.zenflow
                and not opt.offload_optimizer and not opt.use_muon):
            raise ValueError('musa_moe_reduce requires BF16 ZeRO-3 ReduceScatter with standard gradient averaging')
        self.ace = None
        self.pending = None
        self.hooks = []
        self.down = {id(m.down_proj) for m in experts}
        self.params = self.down.copy()
        if self.avg:
            self.params.update(id(m.gate_up_proj) for m in experts)
        for m in experts:
            for p in (m.down_proj, m.gate_up_proj):
                if id(p) not in self.params:
                    continue
                if not (p.requires_grad and p.ds_numel > opt.reduce_bucket_size and p.ds_numel % self.size == 0
                        and opt._get_param_partition_group(p) is self.group
                        and opt._gradient_averaging_world_size([p], self.size) == self.size
                        and opt.get_param_comm_dtype(p) == torch.bfloat16 and hasattr(p, 'ds_z3_leaf_module')):
                    raise ValueError('Expected separate, evenly sharded BF16 gradient buckets for routed experts')
        if early:
            callback = next(
                (c for c in self.trainer.callback_handler.callbacks if isinstance(c, MusaCeAllGatherCallback)), None)
            if callback is None or not hasattr(callback, 'ace'):
                raise ValueError('MUSA_MOE_EARLY_CE requires an initialized musa_ce_allgather callback')
            self.ace = callback.ace
            if (self.rank != self.ace.rank or self.size != self.ace.world_size
                    or opt.reduce_and_partition_stream != torch.musa.default_stream()
                    or opt.gradient_accumulation_steps != 1):
                raise ValueError(
                    'Early CE requires matching ranks, the default ZeRO stream and one microbatch per step')
            self.ace.prepare_reduce_scatter(max(m.down_proj.ds_numel * m.down_proj.element_size() for m in experts))
            self.hooks = [m.down_proj.register_post_accumulate_grad_hook(self._ready) for m in experts]
        # Only override this optimizer instance. ZeRO still owns partitioning and all non-expert buckets.
        setattr(opt, _SCATTER, self._reduce)
        logger.info(f'Enabled GLM routed expert reductions for {len(experts)} layers, AVG={self.avg}, early CE={early}')

    def on_step_begin(self, args, state, control, **kwargs):
        self.remaining = self.params.copy()

    def _partition(self, p):
        if (p.grad is None or p.grad.dtype != torch.bfloat16 or not p.grad.is_contiguous()
                or p.grad.numel() != p.ds_numel):
            raise RuntimeError('Expected a complete contiguous BF16 expert gradient')
        grad = p.grad.view(-1)
        count = grad.numel() // self.size
        return grad, grad.narrow(0, self.rank * count, count)

    @torch.no_grad()
    def _ready(self, p):
        if self.pending is not None or torch.musa.current_stream() != self.optimizer.reduce_and_partition_stream:
            raise RuntimeError('Unexpected concurrent down gradients or gradient stream')
        grad, output = self._partition(p)
        event = self.ace.reduce_scatter_avg(grad, output)
        # Hold the source until its allocation stream has queued the completion fence.
        self.pending = (p, p.grad, output, event)

    def _reduce(self, params_to_reduce, communication_data_type):
        from deepspeed import comm as dist
        from deepspeed.comm.reduce_op import ReduceOp

        if not any(id(p) in self.params for p in params_to_reduce):
            return self.original(params_to_reduce, communication_data_type)
        if len(params_to_reduce) != 1 or communication_data_type != torch.bfloat16:
            raise RuntimeError('Expected one BF16 routed expert parameter per bucket')
        p = params_to_reduce[0]
        if id(p) not in self.remaining:
            raise RuntimeError('Duplicate expert gradient reduction')
        if self.ace is not None and id(p) in self.down:
            if self.pending is None or self.pending[0] is not p or self.pending[1] is not p.grad:
                raise RuntimeError('Missing or replaced down gradient for early CE')
            _, _, output, event = self.pending
            self.optimizer.reduce_and_partition_stream.wait_event(event)
            self.pending = None
        else:
            grad, output = self._partition(p)
            dist.reduce_scatter_fn(output, grad, op=ReduceOp.AVG, group=self.group, async_op=False)
        self.remaining.remove(id(p))
        return [output.to(self.optimizer.gradient_accumulation_dtype)]

    def on_step_end(self, args, state, control, **kwargs):
        if self.remaining or self.pending is not None:
            raise RuntimeError(f'Incomplete routed expert reductions at step {state.global_step}')

    def on_substep_end(self, args, state, control, **kwargs):
        self.on_step_end(args, state, control)
        self.remaining = self.params.copy()

    def on_train_end(self, args, state, control, **kwargs):
        for hook in self.hooks:
            hook.remove()
        setattr(self.optimizer, _SCATTER, self.original)
