# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import triton
import triton.language as tl
from functools import lru_cache


@lru_cache(maxsize=None)
def _bf16_sigmoid_table(device):
    # All 65,536 BF16 bit patterns fit in a 256 KiB table, shared by the experts.
    with torch.inference_mode(False):
        bits = torch.arange(65536, dtype=torch.int32, device=device).to(torch.int16)
        table = bits.view(torch.bfloat16).float().sigmoid()
    # Publish the shared read-only table after initialization on the first caller's stream.
    torch.musa.current_stream(device).synchronize()
    return table


@triton.jit
def _swiglu(X, SIGMOID, DY, OUT, DX, N, WIDTH: tl.constexpr, GS0, GS1, BLOCK: tl.constexpr, UP=None, DUP=None):
    i = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row = i // WIDTH
    col = i % WIDTH
    if UP is None:
        gate_offset = row * (2 * WIDTH) + col
        up_offset = gate_offset + WIDTH
        up = tl.load(X + up_offset, i < N, 0).to(tl.float32)
    else:
        gate_offset = i
        up = tl.load(UP + i, i < N, 0).to(tl.float32)
    gate_bf16 = tl.load(X + gate_offset, i < N, 0)
    gate = gate_bf16.to(tl.float32)
    index = gate_bf16.to(tl.uint16, bitcast=True).to(tl.int32)
    sig = tl.load(SIGMOID + index)
    act = (gate * sig).to(tl.bfloat16).to(tl.float32)
    if DY is None:
        tl.store(OUT + i, act * up, i < N)
    else:
        dy = tl.load(DY + row * GS0 + col * GS1, i < N, 0).to(tl.float32)
        dact = (dy * up).to(tl.bfloat16).to(tl.float32)
        # Match muDNN SiluBwdOp with the BF16 upstream gradient from the product.
        dgate = (dact * sig) * tl.fma(gate, 1.0 - sig, 1.0)
        tl.store(DX + gate_offset, dgate, i < N)
        if DUP is None:
            tl.store(DX + gate_offset + WIDTH, dy * act, i < N)
        else:
            tl.store(DUP + i, dy * act, i < N)


class PackedSwiGLU(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        rows, channels = x.shape
        width = channels // 2
        out = x.new_empty((rows, width))
        table = _bf16_sigmoid_table(x.device)
        ctx.save_for_backward(x, table)
        with torch.musa.device(x.device):
            _swiglu[(triton.cdiv(out.numel(), 1024), )](
                x, table, None, out, None, out.numel(), width, 0, 0, 1024, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        x, table = ctx.saved_tensors
        if torch.is_grad_enabled():
            gate, up = x.chunk(2, dim=-1)
            out = torch.nn.functional.silu(gate.float()).to(x.dtype) * up
            dx, = torch.autograd.grad(out, x, dy, create_graph=True)
            return dx
        dx = torch.empty_like(x)
        with torch.musa.device(x.device):
            _swiglu[(triton.cdiv(dy.numel(), 1024), )](
                x, table, dy, None, dx, dy.numel(), dy.size(1), *dy.stride(), 1024, enable_fp_fusion=False)
        return dx


class SplitSwiGLU(torch.autograd.Function):
    """SwiGLU for separate contiguous gate/up projection outputs."""

    @staticmethod
    def forward(ctx, gate, up):
        table = _bf16_sigmoid_table(gate.device)
        ctx.save_for_backward(gate, up, table)
        out = torch.empty_like(gate)
        with torch.musa.device(gate.device):
            _swiglu[(triton.cdiv(out.numel(), 1024), )](
                gate, table, None, out, None, out.numel(), gate.size(1), 0, 0, 1024, UP=up, enable_fp_fusion=False)
        return out

    @staticmethod
    def backward(ctx, dy):
        gate, up, table = ctx.saved_tensors
        if torch.is_grad_enabled():
            out = torch.nn.functional.silu(gate) * up
            inputs = tuple(x for x in (gate, up) if x.requires_grad)
            grads = iter(torch.autograd.grad(out, inputs, dy, create_graph=True))
            return tuple(next(grads) if x.requires_grad else None for x in (gate, up))
        dg, du = torch.empty_like(gate), torch.empty_like(up)
        with torch.musa.device(gate.device):
            _swiglu[(triton.cdiv(dy.numel(), 1024), )](
                gate,
                table,
                dy,
                None,
                dg,
                dy.numel(),
                gate.size(1),
                *dy.stride(),
                1024,
                UP=up,
                DUP=du,
                enable_fp_fusion=False)
        return dg, du
