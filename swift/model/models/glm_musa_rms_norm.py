# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import triton
import triton.language as tl


@triton.jit
def _square(X, S, n, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, 0).to(tl.float32)
    tl.store(S + i, x * x, i < n)


@triton.jit
def _scale(X, R, W, Y, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, 0).to(tl.float32)
    r = tl.load(R + i // WIDTH, i < n, 0)
    w = tl.load(W + i % WIDTH).to(tl.float32)
    normalized = (x * r).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + i, normalized * w, i < n)


@triton.jit
def _grad_products(X, R, W, DY, DR, DW, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, 0).to(tl.float32)
    r = tl.load(R + i // WIDTH, i < n, 0)
    w = tl.load(W + i % WIDTH).to(tl.float32)
    dy = tl.load(DY + i, i < n, 0).to(tl.float32)
    normalized = (x * r).to(tl.bfloat16).to(tl.float32)
    grad = (dy * w).to(tl.bfloat16).to(tl.float32)
    tl.store(DR + i, grad * x, i < n)
    tl.store(DW + i, dy * normalized, i < n)


@triton.jit
def _input_grad(X, R, W, DY, C, DX, n, WIDTH: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < n, 0).to(tl.float32)
    r = tl.load(R + i // WIDTH, i < n, 0)
    c = tl.load(C + i // WIDTH, i < n, 0)
    w = tl.load(W + i % WIDTH).to(tl.float32)
    dy = tl.load(DY + i, i < n, 0).to(tl.float32)
    grad = (dy * w).to(tl.bfloat16).to(tl.float32)
    tl.store(DX + i, grad * r + c * (2.0 * x), i < n)


class _GlmRMSNorm(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, eps):
        n, width = x.numel(), weight.numel()
        grid = (triton.cdiv(n, 512), )
        with torch.musa.device(x.device):
            squares = torch.empty_like(x, dtype=torch.float32)
            _square[grid](x, squares, n, 512)
            # Preserve GLM's FP32 reduction tree and round normalized values before scaling.
            inv_rms = torch.rsqrt(squares.mean(-1, keepdim=True) + eps)
            y = torch.empty_like(x)
            _scale[grid](x, inv_rms, weight, y, n, width, 512)
        ctx.save_for_backward(x, inv_rms, weight)
        ctx.eps = eps
        return y

    @staticmethod
    def backward(ctx, dy):
        x, inv_rms, weight = ctx.saved_tensors
        n, width = x.numel(), weight.numel()
        if torch.is_grad_enabled():
            # Rebuild the differentiable eager graph for higher-order derivatives.
            xf = x.float()
            normalized = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
            y = weight * normalized.to(x.dtype)
            inputs = [t for t in (x, weight) if t.requires_grad]
            grads = iter(torch.autograd.grad(y, inputs, dy, create_graph=True))
            dx = next(grads) if x.requires_grad else None
            dw = next(grads) if weight.requires_grad else None
            return dx, dw, None
        grid = (triton.cdiv(n, 512), )
        with torch.musa.device(x.device):
            dy = dy.contiguous()
            dr = torch.empty_like(x, dtype=torch.float32)
            dw = torch.empty_like(x)
            _grad_products[grid](x, inv_rms, weight, dy, dr, dw, n, width, 512)
            # Chain rule for rsqrt -> mean -> square, with the same intermediate rounding as eager.
            coeff = ((-0.5 * dr.sum(-1, keepdim=True)) * inv_rms.pow(3)) / width
            dx = torch.empty_like(x)
            _input_grad[grid](x, inv_rms, weight, dy, coeff, dx, n, width, 512, enable_fp_fusion=False)
            return dx, dw.sum_to_size(weight.shape), None


def glm_bf16_rms_norm(x, weight, eps):
    return _GlmRMSNorm.apply(x.contiguous(), weight, eps)
