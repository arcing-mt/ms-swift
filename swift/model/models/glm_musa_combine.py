# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _sum4_kernel(VALUES, WEIGHTS, ROWS, OUT, WIDTH: tl.constexpr, VS0, VS1, WS, RS0, RS1, BLOCK: tl.constexpr):
    token = tl.program_id(0).to(tl.int64)
    cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK, ), 0, tl.bfloat16)
    for slot in tl.static_range(4):
        # Dispatch backward visits experts in the reverse of the output weighting order.
        index = 3 - slot if WEIGHTS is None else slot
        row = tl.load(ROWS + token * RS0 + index * RS1).to(tl.int64)
        term = tl.load(VALUES + row * VS0 + cols * VS1, cols < WIDTH, 0)
        if WEIGHTS is not None:
            weight = tl.load(WEIGHTS + row * WS)
            term = (term.to(tl.float32) * weight).to(tl.bfloat16)
        if slot == 0:
            acc = term
        else:
            acc = (acc.to(tl.float32) + term.to(tl.float32)).to(tl.bfloat16)
    tl.store(OUT + token * WIDTH + cols, acc, cols < WIDTH)


def expert_sum4(values, by_expert, weights=None):
    """Sum weighted expert outputs in forward order, or unweighted dispatch gradients in reverse order."""
    tokens, width = by_expert.size(0), values.size(1)
    out = values.new_empty((tokens, width))
    block = min(1024, triton.next_power_of_2(width))
    with torch.musa.device(values.device):
        _sum4_kernel[(tokens, triton.cdiv(width, block))](
            values,
            weights,
            by_expert,
            out,
            width,
            *values.stride(),
            0 if weights is None else weights.stride(0),
            *by_expert.stride(),
            block,
            enable_fp_fusion=False)
    return out


class WeightedCombine4(torch.autograd.Function):

    @staticmethod
    def forward(ctx, values, weights, by_expert, token_ids):
        ctx.save_for_backward(values, weights, token_ids)
        return expert_sum4(values, by_expert, weights)

    @staticmethod
    def backward(ctx, dy):
        values, weights, token_ids = ctx.saved_tensors
        grad = dy.index_select(0, token_ids).float()
        dvalues = (grad * weights).to(values.dtype) if ctx.needs_input_grad[0] else None
        # Keep torch's FP32 reduction order for the routing-weight gradient.
        dweights = (grad * values).sum(-1, keepdim=True) if ctx.needs_input_grad[1] else None
        return dvalues, dweights, None, None


@triton.jit
def _combine_backward(DY, V, W, TOKENS, DV, DW, WIDTH: tl.constexpr, GS0, GS1, VS0, VS1, WS, TS, BLOCK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    token = tl.load(TOKENS + row * TS).to(tl.int64)
    if DV is not None:
        weight = tl.load(W + row * WS)
    # One program owns the whole row. Accumulate four consecutive FP32 products
    # per lane in order across tiles before reducing the lane sums.
    dot = tl.full((BLOCK // 4, ), 0, tl.float32)
    for start in range(0, WIDTH, BLOCK):
        col = start + tl.arange(0, BLOCK)
        mask = col < WIDTH
        grad = tl.load(DY + token * GS0 + col * GS1, mask, 0).to(tl.float32)
        if DV is not None:
            tl.store(DV + row * WIDTH + col, grad * weight, mask)
        if DW is not None:
            value = tl.load(V + row * VS0 + col * VS1, mask, 0).to(tl.float32)
            even, odd = tl.split(tl.reshape(grad * value, (BLOCK // 2, 2)))
            p0, p2 = tl.split(tl.reshape(even, (BLOCK // 4, 2)))
            p1, p3 = tl.split(tl.reshape(odd, (BLOCK // 4, 2)))
            dot = dot + p0 + p1 + p2 + p3
    if DW is not None:
        tl.store(DW + row, tl.sum(dot, axis=0))


class WeightedCombine4FusedBackward(WeightedCombine4):

    @staticmethod
    def backward(ctx, dy):
        values, weights, token_ids = ctx.saved_tensors
        if torch.is_grad_enabled() or dy.dtype != torch.bfloat16 or not values.numel():
            return WeightedCombine4.backward(ctx, dy)
        rows, width = values.shape
        dvalues = values.new_empty((rows, width)) if ctx.needs_input_grad[0] else None
        dweights = weights.new_empty((rows, 1)) if ctx.needs_input_grad[1] else None
        # Four columns per lane, from one to eight warps per row.
        block = min(1024, triton.next_power_of_2(max(128, width)))
        with torch.musa.device(values.device):
            _combine_backward[(rows, )](
                dy,
                values,
                weights,
                token_ids,
                dvalues,
                dweights,
                width,
                *dy.stride(),
                *values.stride(),
                weights.stride(0),
                token_ids.stride(0),
                block,
                num_warps=block // 128,
                enable_fp_fusion=False)
        return dvalues, dweights, None, None
