# Copyright (c) ModelScope Contributors. All rights reserved.
import torch


def _group_mm(x, weight, counts, transpose):
    from mate.gemm import ragged_m_moe_gemm_16bit
    width = weight.shape[1] if transpose else weight.shape[2]
    out = x.new_empty((x.shape[0], width))
    return ragged_m_moe_gemm_16bit(
        x.contiguous(),
        weight.contiguous(),
        counts,
        out,
        gemm_mode='per_expert',
        major_b_mode='K' if transpose else 'N',
        backend='mubin')


class _GroupedLinear(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, counts, native_splits):
        ctx.save_for_backward(x, weight, counts)
        if native_splits is not None:
            return torch.cat([
                torch.nn.functional.linear(rows, matrix)
                for rows, matrix in zip(x.split(native_splits), weight.unbind())
            ])
        return _group_mm(x, weight, counts, True)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        from mate.gemm import ragged_k_moe_gemm_16bit
        x, weight, counts = ctx.saved_tensors
        dx = _group_mm(dy, weight, counts, False) if ctx.needs_input_grad[0] else None
        dw = None
        if ctx.needs_input_grad[1]:
            dw = ragged_k_moe_gemm_16bit(dy.contiguous(), x.contiguous(), counts, torch.zeros_like(weight))
        return dx, dw, None, None


class _NativeLinearDirectOutput(_GroupedLinear):

    @staticmethod
    def forward(ctx, x, weight, counts, native_splits):
        ctx.save_for_backward(x, weight, counts)
        out = x.new_empty((x.shape[0], weight.shape[1]))
        for rows, matrix, dst in zip(x.split(native_splits), weight.unbind(), out.split(native_splits)):
            torch.mm(rows, matrix.T, out=dst)
        return out


def _expert_sum(rows, indices):
    # Eager performs one low-precision addition per expert, in expert ID order.
    out = rows[indices[:, 0]]
    for j in range(1, indices.shape[1]):
        out = out + rows[indices[:, j]]
    return out


class _Dispatch(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, token_ids, by_expert):
        ctx.save_for_backward(by_expert)
        return x.index_select(0, token_ids)

    @staticmethod
    def backward(ctx, grad):
        by_expert, = ctx.saved_tensors
        # Autograd visits the original expert branches in reverse creation order.
        return _expert_sum(grad, by_expert.flip((1, ))), None, None


class _DispatchTop4(_Dispatch):

    @staticmethod
    def backward(ctx, grad):
        if torch.is_grad_enabled():
            return _Dispatch.backward(ctx, grad)
        from .glm_musa_combine import expert_sum4
        by_expert, = ctx.saved_tensors
        return expert_sum4(grad, by_expert), None, None


class _Combine(torch.autograd.Function):

    @staticmethod
    def forward(ctx, rows, by_expert, token_ids):
        ctx.save_for_backward(token_ids)
        return _expert_sum(rows, by_expert)

    @staticmethod
    def backward(ctx, grad):
        token_ids, = ctx.saved_tensors
        return grad.index_select(0, token_ids), None, None


def glm_mate_experts(self, hidden_states, top_k_index, top_k_weights, *, native_forward=False):
    if self.config.model_type != 'glm4_moe_lite':
        raise ValueError('musa_mate experts require glm4_moe_lite.')
    if not top_k_index.numel():
        return torch.zeros_like(hidden_states)
    if hidden_states.device.type != 'musa' or hidden_states.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError('MATE grouped experts require FP16 or BF16 hidden states on MUSA.')
    if self.gate_up_proj.dtype != hidden_states.dtype or self.down_proj.dtype != hidden_states.dtype:
        raise ValueError('MATE grouped experts require matching projection and hidden state dtypes.')
    tokens = hidden_states.shape[0]
    # Match eager's [slot, token] traversal within each expert, including in its weight gradient.
    experts, order = top_k_index.T.reshape(-1).sort(stable=True)
    counts = torch.searchsorted(experts, torch.arange(self.num_experts + 1, device=experts.device)).diff().int()
    native_splits = counts.tolist() if native_forward else None
    token_ids = order % tokens
    slot_ids = order // tokens
    inverse = torch.empty_like(order)
    inverse.scatter_(0, order, torch.arange(order.numel(), device=order.device))
    by_expert = inverse.view_as(top_k_index.T).T.gather(1, top_k_index.argsort(1))
    dispatch = _Dispatch
    if (getattr(self, '_musa_moe_dispatch_backward', False) and top_k_index.size(1) == 4
            and hidden_states.dtype == torch.bfloat16 and hidden_states.size(1) > 0):
        dispatch = _DispatchTop4
    x = dispatch.apply(hidden_states, token_ids, by_expert)
    linear = _GroupedLinear.apply
    if native_forward and getattr(self, '_musa_moe_direct_output', False):
        # mm(out=...) bypasses autocast. Keep the usual linear if autocast would change dtype.
        if not torch.is_autocast_enabled('musa') or torch.get_autocast_dtype('musa') == x.dtype:
            linear = _NativeLinearDirectOutput.apply
    packed = linear(x, self.gate_up_proj, counts, native_splits)
    if (getattr(self, '_musa_moe_swiglu', False) and self.config.hidden_act == 'silu' and packed.dtype == torch.bfloat16
            and packed.is_contiguous()):
        if getattr(self, '_musa_native_swiglu', False):
            activated = torch.nn.functional.swish_glu(packed)
        else:
            from .glm_musa_swiglu import PackedSwiGLU
            activated = PackedSwiGLU.apply(packed)
    else:
        gate, up = packed.chunk(2, dim=-1)
        activated = self.act_fn(gate) * up
    values = linear(activated, self.down_proj, counts, native_splits)
    del activated
    weights = top_k_weights[token_ids, slot_ids, None]
    if (getattr(self, '_musa_moe_combine', False) and by_expert.size(1) == 4 and values.dtype == torch.bfloat16
            and weights.dtype == torch.float32 and values.size(1) > 0):
        from .glm_musa_combine import WeightedCombine4, WeightedCombine4FusedBackward
        if getattr(self, '_musa_moe_combine_backward', False):
            return WeightedCombine4FusedBackward.apply(values, weights, by_expert, token_ids)
        return WeightedCombine4.apply(values, weights, by_expert, token_ids)
    weighted = (values * weights).to(hidden_states.dtype)
    return _Combine.apply(weighted, by_expert, token_ids)
