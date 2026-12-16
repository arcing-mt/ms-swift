# Copyright (c) ModelScope Contributors. All rights reserved.
"""Reuse GLM MATE attention output and logsumexp during decoder checkpoint replay."""
import math
import torch
from collections import deque
from contextvars import ContextVar
from functools import partial, wraps

from swift.utils import get_env_args, get_logger
from .base import TrainerCallback

logger = get_logger()
_active = ContextVar('glm_mate_checkpoint', default=None)
_GIB = 1 << 30


class _AttentionCache:
    """One copy stream and one reusable pinned slot per selected layer, local to this rank."""

    def __init__(self, num_layers):
        value = get_env_args('MUSA_ATTN_OFFLOAD_LAYERS', str, 'all')
        if value != 'all' and not value.isdecimal():
            raise ValueError(f'MUSA_ATTN_OFFLOAD_LAYERS must be all or a positive integer, got {value!r}')
        self.layers = num_layers if value == 'all' else int(value)
        if not 1 <= self.layers <= num_layers:
            raise ValueError(f'MUSA_ATTN_OFFLOAD_LAYERS must be in [1, {num_layers}], got {self.layers}')
        budget = get_env_args('MUSA_ATTN_OFFLOAD_BUDGET_GIB', float, 24.)
        self.depth = get_env_args('MUSA_ATTN_OFFLOAD_D2H_DEPTH', int, 2)
        self.prefetch = get_env_args('MUSA_ATTN_OFFLOAD_PREFETCH', int, 1)
        if not math.isfinite(budget) or budget <= 0:
            raise ValueError('MUSA_ATTN_OFFLOAD_BUDGET_GIB must be finite and positive')
        if self.depth < 1:
            raise ValueError('MUSA_ATTN_OFFLOAD_D2H_DEPTH must be positive')
        if not 0 <= self.prefetch <= self.layers:
            raise ValueError(f'MUSA_ATTN_OFFLOAD_PREFETCH must be in [0, {self.layers}]')
        self.budget = int(budget * _GIB)
        self.host_bytes = 0
        self.host = {}
        self.expert_hooks = {}
        self.deferred = None
        self.pending = []
        self.outgoing = deque()
        self.incoming = {}
        self.completed = 0
        self.compute = torch.musa.current_stream()
        self.stream = torch.musa.Stream(device=self.compute.device)

    def _slot(self, index, pair):
        old = self.host.get(index, ())
        if old and all(h.shape == t.shape and h.dtype == t.dtype for h, t in zip(old, pair)):
            return old
        size = self.host_bytes - sum(t.nbytes for t in old) + sum(t.nbytes for t in pair)
        if size > self.budget:
            raise RuntimeError(f'Attention offload layer {index} needs {size} pinned bytes per rank in total, '
                               f'exceeding MUSA_ATTN_OFFLOAD_BUDGET_GIB ({self.budget} bytes)')
        slot = tuple(torch.empty_like(t, device='cpu', pin_memory=True) for t in pair)
        if not all(t.is_pinned() for t in slot):
            raise RuntimeError(f'Attention offload failed to pin layer {index}')
        self.host[index] = slot
        self.host_bytes = size
        return slot

    def _copy(self, dst, src):
        # Both GPU allocations and subsequent reuse belong to the compute stream.
        self.stream.wait_stream(self.compute)
        with torch.musa.stream(self.stream):
            for target, source in zip(dst, src):
                target.copy_(source, non_blocking=True)
            return self.stream.record_event()

    def _release(self):
        # Keep the source alive until its allocation stream has queued the D2H fence.
        self.compute.wait_event(self.outgoing[0][0])
        self.outgoing.popleft()

    def _prefetch(self, index):
        slot = self.host[index]
        pair = tuple(torch.empty_like(t, device=self.compute.device) for t in slot)
        self.incoming[index] = self._copy(pair, slot), pair

    def store(self, index, key, output, lse):
        if index != len(self.pending):
            raise RuntimeError(f'Attention offload expected forward layer {len(self.pending)}, got {index}')
        if output.dtype != torch.bfloat16 or lse.dtype != torch.float32 or not all(
                t.device == self.compute.device and t.is_contiguous() for t in (output, lse)):
            raise RuntimeError(f'Attention offload layer {index} requires contiguous MUSA BF16 output and FP32 LSE')
        pair = output.detach(), lse.detach()
        if index in self.expert_hooks:
            self.deferred = (index, key, pair)
        else:
            self._submit(index, key, pair)

    def defer_to_experts(self, index, experts):
        # Queue D2H after ZeRO's weight dependencies so it overlaps routed expert compute.
        self.expert_hooks[index] = experts.register_forward_pre_hook(partial(self._before_experts, index))

    def _before_experts(self, index, module, args):
        if self.deferred is None:  # Checkpoint replay or evaluation.
            return
        if self.deferred[0] != index or torch.musa.current_stream() != self.compute:
            raise RuntimeError(f'Unexpected expert layer or stream for attention offload at layer {index}')
        self._submit(*self.deferred)
        self.deferred = None

    def _submit(self, index, key, pair):
        slot = self._slot(index, pair)
        self.outgoing.append((self._copy(slot, pair), pair))
        self.pending.append(key)
        if len(self.outgoing) > self.depth:
            self._release()
        if len(self.pending) == self.layers:
            for i in range(index, index - self.prefetch, -1):
                self._prefetch(i)

    def load(self, index, key):
        if index != len(self.pending) - 1 or self.pending[index] is not key:
            raise RuntimeError(f'Attention offload cache miss or out-of-order replay at layer {index}')
        if self.outgoing and len(self.pending) != self.layers:
            raise RuntimeError(f'Attention offload saved only {len(self.pending)} of {self.layers} layers')
        while self.outgoing:
            self._release()
        if not self.prefetch:
            self._prefetch(index)
        if index not in self.incoming:
            raise RuntimeError(f'Attention offload missing prefetch for layer {index}')
        ready, pair = self.incoming.pop(index)
        self.compute.wait_event(ready)
        if self.prefetch and index >= self.prefetch:
            self._prefetch(index - self.prefetch)
        self.pending.pop()
        if not self.pending:
            self.completed += 1
            if self.completed == 1:
                logger.info(f'Attention offload restored {self.layers} layers, '
                            f'{self.host_bytes / _GIB:.3f} GiB pinned payload on {self.compute.device}.')
        return pair


def _checkpoint(cache, index, checkpoint, function, *args, **kwargs):
    # Each checkpoint invocation owns its own key, including across gradient accumulation.
    key = object()
    signature = None

    def run(*a, **kw):
        called = False

        def attention(forward, **params):
            nonlocal called, signature
            if called:
                raise RuntimeError(f'Attention offload saw multiple MATE calls in layer {index}')
            called = True
            if torch.musa.current_stream() != cache.compute:
                raise RuntimeError(f'Attention offload compute stream changed at layer {index}')
            if params.get('return_max_logits') or params.get('out') is not None or params.get('cp_world_size', 1) != 1:
                raise RuntimeError('Attention offload requires standard MATE output and cp_world_size=1')
            inputs = tuple((t.shape, t.dtype, t.device) for t in (params['q'], params['k'], params['v']))
            if signature is None:
                result = forward(**params)
                cache.store(index, key, *result[:2])
                signature = inputs
                return result
            if signature != inputs:
                raise RuntimeError(f'Attention offload QKV metadata changed during replay of layer {index}')
            return cache.load(index, key)

        token = _active.set(attention)
        try:
            result = function(*a, **kw)
        finally:
            _active.reset(token)
        if not called:
            raise RuntimeError(f'Attention offload layer {index} did not call MATE _flash_attn_forward')
        if cache.deferred is not None:
            raise RuntimeError(f'Attention offload missed the expert pre-hook at layer {index}')
        return result

    return checkpoint(run, *args, **kwargs)


class MusaAttnOffloadCallback(TrainerCallback):

    def on_train_begin(self, args, state, control, model, **kwargs):
        from mate import mha_interface
        from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import Glm4MoeLiteDecoderLayer, Glm4MoeLiteMoE

        layers = [m for m in model.modules() if isinstance(m, Glm4MoeLiteDecoderLayer)]
        if not layers:
            raise ValueError('MUSA_ATTN_OFFLOAD requires GLM-4.7-Flash decoder layers')
        self.cache = _AttentionCache(len(layers))
        self.checked = 0
        self.originals = {}
        for index, layer in enumerate(layers[:self.cache.layers]):
            attn = layer.self_attn
            if not layer.gradient_checkpointing or not callable(getattr(layer, '_gradient_checkpointing_func', None)):
                raise ValueError(f'MUSA_ATTN_OFFLOAD requires gradient checkpointing at layer {index}')
            if attn.config._attn_implementation != 'flash_attention_3' or attn.attention_dropout:
                raise ValueError('MUSA_ATTN_OFFLOAD requires flash_attention_3 with zero attention dropout')
            self.originals[layer] = layer._gradient_checkpointing_func

        original = mha_interface._flash_attn_forward

        @wraps(original)
        def dispatch(*a, **kw):
            # Evaluation and unselected layers never enter a selected checkpoint.
            active = _active.get()
            if active is None:
                return original(*a, **kw)
            return active(original, *a, **kw)

        self.forward = original
        mha_interface._flash_attn_forward = dispatch
        for index, (layer, checkpoint) in enumerate(self.originals.items()):
            layer._gradient_checkpointing_func = partial(_checkpoint, self.cache, index, checkpoint)
            if isinstance(layer.mlp, Glm4MoeLiteMoE):
                self.cache.defer_to_experts(index, layer.mlp.experts)

    def on_step_end(self, args, state, control, **kwargs):
        if self.cache.pending or self.cache.completed != self.checked + 1:
            raise RuntimeError(f'Incomplete attention offload at step {state.global_step}, '
                               f'{len(self.cache.pending)} layers pending, '
                               f'{self.cache.completed} microbatches restored')
        self.checked = self.cache.completed

    on_substep_end = on_step_end

    def on_train_end(self, args, state, control, **kwargs):
        from mate import mha_interface
        mha_interface._flash_attn_forward = self.forward
        for hook in self.cache.expert_hooks.values():
            hook.remove()
        for layer, checkpoint in self.originals.items():
            layer._gradient_checkpointing_func = checkpoint
        self.cache.stream.synchronize()
        if self.cache.pending or not self.cache.completed:
            raise RuntimeError('Training ended without completing attention offload')
        del self.cache
