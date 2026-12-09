# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _interleaved_rope(X, C, S, Y, N, HEADS: tl.constexpr, SEQ, HALF: tl.constexpr, XB, XH, XT, XD, CB, CT, CD, SB, ST,
                      SD, BACKWARD: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    pair = i % HALF
    row = i // HALF
    t = row % SEQ
    h = row // SEQ % HEADS
    b = row // (SEQ * HEADS)
    c = tl.load(C + b * CB + t * CT + pair * CD, i < N, 0).to(tl.float32)
    s = tl.load(S + b * SB + t * ST + pair * SD, i < N, 0).to(tl.float32)
    x = X + b * XB + h * XH + t * XT
    y = Y + row * (2 * HALF)
    if BACKWARD:
        a = tl.load(x + pair * XD, i < N, 0).to(tl.float32)
        bval = tl.load(x + (pair + HALF) * XD, i < N, 0).to(tl.float32)
    else:
        a = tl.load(x + 2 * pair * XD, i < N, 0).to(tl.float32)
        bval = tl.load(x + (2 * pair + 1) * XD, i < N, 0).to(tl.float32)
    # Eager rounds each product to BF16 before adding or subtracting.
    ac = (a * c).to(tl.bfloat16).to(tl.float32)
    bs = (bval * s).to(tl.bfloat16).to(tl.float32)
    bc = (bval * c).to(tl.bfloat16).to(tl.float32)
    asine = (a * s).to(tl.bfloat16).to(tl.float32)
    if BACKWARD:
        tl.store(y + 2 * pair, ac + bs, i < N)
        tl.store(y + 2 * pair + 1, bc - asine, i < N)
    else:
        tl.store(y + pair, ac - bs, i < N)
        tl.store(y + pair + HALF, bc + asine, i < N)


def _rotate(x, cos, sin, backward):
    y = torch.empty(x.shape, device=x.device, dtype=x.dtype)
    pairs = x.numel() // 2
    with torch.musa.device(x.device):
        _interleaved_rope[(triton.cdiv(pairs, 256), )](
            x,
            cos,
            sin,
            y,
            pairs,
            x.shape[1],
            x.shape[2],
            x.shape[3] // 2,
            *x.stride(),
            0 if cos.size(0) == 1 else cos.stride(0),
            cos.stride(1),
            cos.stride(2),
            0 if sin.size(0) == 1 else sin.stride(0),
            sin.stride(1),
            sin.stride(2),
            backward,
            256,
            enable_fp_fusion=False)
    return y


class _InterleavedRoPE(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, cos, sin):
        ctx.save_for_backward(cos, sin)
        return _rotate(x, cos, sin, False)

    @staticmethod
    def backward(ctx, dy):
        cos, sin = ctx.saved_tensors
        if torch.is_grad_enabled():
            a, b = dy.chunk(2, dim=-1)
            c = cos[..., :a.shape[-1]].unsqueeze(1)
            s = sin[..., :a.shape[-1]].unsqueeze(1)
            dx = torch.stack((a * c + b * s, b * c - a * s), dim=-1).flatten(-2)
        else:
            dx = _rotate(dy, cos, sin, True)
        return dx, None, None


def glm_interleaved_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import apply_rotary_pos_emb_interleave

    if (q.device.type == 'musa' and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and q.device == k.device == cos.device == sin.device and unsqueeze_dim == 1 and q.ndim == k.ndim == 4
            and q.shape[0] == k.shape[0] and q.shape[2:] == k.shape[2:] and cos.ndim == 3 and cos.shape == sin.shape
            and cos.shape[0] in (1, q.shape[0]) and cos.shape[1:] == q.shape[2:] and q.shape[-1] % 2 == 0 and q.numel()
            and k.numel() and not (cos.requires_grad or sin.requires_grad)):
        return _InterleavedRoPE.apply(q, cos, sin), _InterleavedRoPE.apply(k, cos, sin)
    return apply_rotary_pos_emb_interleave(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)
