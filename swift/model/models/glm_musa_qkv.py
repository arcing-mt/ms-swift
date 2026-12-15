# Copyright (c) ModelScope Contributors. All rights reserved.
"""GLM-4.7-Flash MLA training layouts. Keep V as a view of the KV projection."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, R, Y, S, H: tl.constexpr, RB, RS, TILE: tl.constexpr):
    # One head per tile. Write complete rows in BHSD order.
    bh = tl.program_id(1)
    b = bh // H
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    m = i[:, None] < S
    j = tl.arange(0, 128)[None, :]
    u = tl.arange(0, 64)[None, :]
    x = X + ((b * S + i[:, None]) * H + bh % H) * 448
    y = Y + (bh * S + i[:, None]) * 256
    k0 = tl.load(x + j, m, 0)
    k1 = tl.load(x + 128 + u, m, 0)
    rot = tl.load(R + b * RB + i[:, None] * RS + u, m, 0)
    tl.store(y + j, k0, m)
    tl.store(y + 128 + u, k1, m)
    tl.store(y + 192 + u, rot, m)


@triton.jit
def _unpack_heads(DK, DV, DX, S, H: tl.constexpr):
    # Every program fills four complete adjacent heads (4 * 448 elements).
    head0 = tl.program_id(0) * 4
    t = tl.program_id(1)
    b = tl.program_id(2)
    heads = head0 + tl.arange(0, 4)[:, None]
    slot = (b * S + t) * H + heads
    read = DK + ((b * H + heads) * S + t) * 256
    write = DX + slot * 448
    a = tl.arange(0, 128)[None, :]
    u = tl.arange(0, 64)[None, :]
    v = tl.arange(0, 256)[None, :]
    dk0 = tl.load(read + a)
    dk1 = tl.load(read + 128 + u)
    dv = tl.load(DV + slot * 256 + v)
    tl.store(write + a, dk0)
    tl.store(write + 128 + u, dk1)
    tl.store(write + 192 + v, dv)


@triton.jit
def _rot_sum(DK, DR, S, H: tl.constexpr, TILE: tl.constexpr):
    b = tl.program_id(1)
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)[:, None]
    col = tl.arange(0, 64)[None, :]
    # The traced native ReduceABC kernel uses one serial accumulator per column.
    ptr = DK + ((b * H) * S + row) * 256 + 192 + col
    acc = tl.full((TILE, 64), 0, tl.float32)
    for h in tl.static_range(H):
        acc += tl.load(ptr + h * S * 256, row < S, 0).to(tl.float32)
    tl.store(DR + (b * S + row) * 64 + col, acc, row < S)


class _PackKV(torch.autograd.Function):

    @staticmethod
    def forward(ctx, projected, rotary):
        b, _, s, width = projected.shape
        h = width // 448
        if (projected.shape != (b, 1, s, h * 448) or not projected.is_contiguous() or not h or h % 4
                or rotary.shape != (b, 1, s, 64) or rotary.stride(-1) != 1 or projected.device != rotary.device
                or projected.dtype != torch.bfloat16 or rotary.dtype != projected.dtype):
            raise ValueError(
                'Expected BF16 GLM KV projection with 192+256 channels per head and a 64-channel rotary key')
        key = projected.new_empty(b, h, s, 256)
        _pack[(triton.cdiv(s, 8), b * h)](
            projected, rotary, key, s, h, rotary.stride(0), rotary.stride(2), 8, num_warps=4)
        return key, projected.view(b, s, h, 448)[..., 192:].transpose(1, 2)

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dk, dv):
        b, h, s, d = dk.shape
        if not (dk.is_contiguous() and dv.transpose(1, 2).is_contiguous() and dk.shape == dv.shape
                and dk.device == dv.device and dk.dtype == dv.dtype == torch.bfloat16):
            raise ValueError('MUSA_QKV_LAYOUT requires contiguous BHSD dK and BSHD dV')
        dx = dk.new_empty(b, 1, s, h * 448)
        dr = dk.new_empty(b, 1, s, 64)
        _unpack_heads[(h // 4, s, b)](dk, dv, dx, s, h, num_warps=4)
        _rot_sum[(triton.cdiv(s, 8), b)](dk, dr, s, h, 8, num_warps=2, enable_fp_fusion=False)
        return dx, dr


def _to_native(x, shared):
    b, h, s, d = x.shape
    if shared:
        return x.permute(2, 0, 1, 3)
    return x.transpose(1, 2).reshape(b * s, 1, h, d)


def _from_native(x, b, s, shared):
    if shared:
        return x.permute(1, 2, 0, 3)
    return x.view(b, s, x.size(2), x.size(3)).transpose(1, 2)


class _PackQ(torch.autograd.Function):

    @staticmethod
    def forward(ctx, q, phase, shared):
        ctx.shared = shared
        ctx.save_for_backward(phase)
        b, h, s, d = q.shape
        split = d - phase.size(-1)
        y = torch.empty_like(q, memory_format=torch.contiguous_format)
        xr = _to_native(q[..., split:], shared)
        yr = torch.rope(xr, phase, False, False, True)
        y[..., :split].copy_(q[..., :split])
        y[..., split:].copy_(_from_native(yr, b, s, shared))
        return y

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        phase, = ctx.saved_tensors
        b, h, s, d = dy.shape
        split = d - phase.size(-1)
        dx = dy.new_empty((b, s, h, d)).transpose(1, 2)
        dyr = _to_native(dy[..., split:], ctx.shared)
        dxr = torch.ops.aten._fused_rope_backward(dyr, phase, False, False, True)
        dx[..., :split].copy_(dy[..., :split])
        dx[..., split:].copy_(_from_native(dxr, b, s, ctx.shared))
        return dx, None, None


def _pack_q_rope(q, k, cos, sin):
    b, _, s, _ = q.shape
    if not (q.device.type == 'musa' and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and q.device == k.device == cos.device == sin.device and cos.shape == sin.shape and cos.ndim == 3
            and cos.size(0) in (1, b) and cos.shape[1:] == (s, k.size(-1))
            and not (cos.requires_grad or sin.requires_grad)):
        raise ValueError('MUSA_QKV_LAYOUT requires BF16 Q/K and fixed shared or per-sample RoPE tables')
    phase = torch.atan2(sin.float(), cos.float()).reshape(-1, cos.size(-1)).contiguous()
    shared = cos.size(0) == 1
    query = _PackQ.apply(q, phase, shared)
    key = torch.rope(_to_native(k, shared), phase, False, False, True)
    return query, _from_native(key, b, s, shared)


def qkv_attention(self, hidden_states, position_embeddings, attention_mask, past_key_values=None, **kwargs):
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import (ALL_ATTENTION_FUNCTIONS,
                                                                          eager_attention_forward)

    if not self.training:
        return type(self).forward(self, hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
    if past_key_values is not None or self.config._attn_implementation != 'flash_attention_3':
        raise ValueError('MUSA_QKV_LAYOUT requires uncached flash_attention_3 training')

    batch, seq, _ = hidden_states.shape
    q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
    q = q.view(batch, seq, -1, self.qk_head_dim).transpose(1, 2)
    latent, k = self.kv_a_proj_with_mqa(hidden_states).split((self.kv_lora_rank, self.qk_rope_head_dim), dim=-1)
    latent = self.kv_a_layernorm(latent).view(batch, 1, seq, self.kv_lora_rank)
    query, rotary = _pack_q_rope(q, k.view(batch, 1, seq, self.qk_rope_head_dim), *position_embeddings)
    del q
    key, value = _PackKV.apply(self.kv_b_proj(latent), rotary)
    attention = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation, eager_attention_forward)
    output, weights = attention(
        self, query, key, value, attention_mask, dropout=self.attention_dropout, scaling=self.scaling, **kwargs)
    return self.o_proj(output.reshape(batch, seq, -1).contiguous()), weights
