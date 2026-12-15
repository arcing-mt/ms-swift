# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn.functional as F


class _PackKV(torch.autograd.Function):
    """Keep V as a view and assemble the packed projection gradient in one allocation."""

    @staticmethod
    def forward(ctx, projected, k_rot, key_dim, value_dim):
        batch, _, seq, _ = projected.shape
        ctx.key_dim = key_dim
        ctx.shape = projected.shape
        kv = projected.view(batch, seq, -1, key_dim + value_dim).transpose(1, 2)
        key, value = kv.split((key_dim, value_dim), dim=-1)
        out = projected.new_empty((*key.shape[:-1], key_dim + k_rot.size(-1)))
        out[..., :key_dim].copy_(key)
        out[..., key_dim:].copy_(k_rot.expand(-1, key.size(1), -1, -1))
        return out, value

    @staticmethod
    def backward(ctx, dk, dv):
        dx = dr = None
        if ctx.needs_input_grad[0]:
            batch, heads, seq, value_dim = dv.shape
            dx = dv.new_empty((batch, seq, heads, ctx.key_dim + value_dim))
            dx[..., :ctx.key_dim].copy_(dk[..., :ctx.key_dim].transpose(1, 2))
            dx[..., ctx.key_dim:].copy_(dv.transpose(1, 2))
            dx = dx.view(ctx.shape)
        if ctx.needs_input_grad[1]:
            # The rotary key was shared across heads in forward.
            dr = dk[..., ctx.key_dim:].sum(1, keepdim=True)
        return dx, dr, None, None


def expand_kv(self, kv_nope, k_rot):
    if not (self.training and torch.is_grad_enabled() and kv_nope.device.type == 'musa' and kv_nope.device
            == k_rot.device and kv_nope.dtype == k_rot.dtype == torch.bfloat16 and kv_nope.ndim == k_rot.ndim == 4
            and kv_nope.shape[:3] == k_rot.shape[:3] and kv_nope.size(1) == 1 and kv_nope.numel()):
        return type(self).expand_kv(self, kv_nope, k_rot)
    return _PackKV.apply(self.kv_b_proj(kv_nope), k_rot, self.qk_nope_head_dim, self.v_head_dim)


def native_rms_norm(self, x):
    if x.device.type == 'musa' and x.dtype == self.weight.dtype == torch.bfloat16:
        return torch.rms_norm(x, (x.shape[-1], ), self.weight, self.variance_epsilon)
    return type(self).forward(self, x)


class _SharedGateUp(torch.autograd.Function):
    """Join gate/up projection and dW while retaining the two original dX products."""

    @staticmethod
    def forward(ctx, x, gate, up):
        ctx.save_for_backward(x, gate, up)
        return x.matmul(torch.cat((gate, up), 0).t())

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, dy):
        x, gate, up = ctx.saved_tensors
        dg, du = dy.chunk(2, -1)
        dx = du.matmul(up).add_(dg.matmul(gate))
        dw = dy.reshape(-1, dy.size(-1)).t().matmul(x.reshape(-1, x.size(-1)))
        return dx, *dw.chunk(2, 0)


def shared_mlp(self, x):
    if not self.training:
        return type(self).forward(self, x)
    gate, up = self.gate_proj.weight, self.up_proj.weight
    if not (x.device.type == 'musa' and x.dtype == gate.dtype == up.dtype == torch.bfloat16
            and gate.shape == up.shape == (self.intermediate_size, self.hidden_size)):
        raise ValueError('MUSA_MOE_SHARED requires gathered BF16 gate and up weights on MUSA')
    return self.down_proj(F.swish_glu(_SharedGateUp.apply(x, gate, up)))


def native_mlp(self, x):
    if x.device.type != 'musa' or x.dtype != torch.bfloat16:
        return type(self).forward(self, x)
    packed = torch.cat((self.gate_proj(x), self.up_proj(x)), dim=-1)
    return self.down_proj(F.swish_glu(packed))


def native_interleaved_rope(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    from transformers.models.glm4_moe_lite.modeling_glm4_moe_lite import apply_rotary_pos_emb_interleave

    if not (q.device.type == 'musa' and q.dtype == k.dtype == cos.dtype == sin.dtype == torch.bfloat16
            and q.device == k.device == cos.device == sin.device and q.ndim == k.ndim == 4 and unsqueeze_dim == 1
            and cos.ndim == 3 and cos.shape == sin.shape and q.shape[0] == k.shape[0] and cos.size(0) in (1, q.size(0))
            and q.shape[2:] == k.shape[2:] == cos.shape[1:] and q.size(-1) % 2 == 0 and q.numel() and k.numel()
            and not (cos.requires_grad or sin.requires_grad)):
        return apply_rotary_pos_emb_interleave(q, k, cos, sin, position_ids=position_ids, unsqueeze_dim=unsqueeze_dim)

    phase = torch.atan2(sin.float(), cos.float()).reshape(-1, cos.size(-1)).contiguous()

    def rotate(x):
        # torch_musa's MLA mode reads adjacent real/imag pairs and returns the two halves.
        if cos.size(0) == 1:
            sbhd = x.permute(2, 0, 1, 3).contiguous()
            return torch.rope(sbhd, phase, False, False, True).permute(1, 2, 0, 3)
        batch, heads, seq, dim = x.shape
        # Give each sample's position table its own rows on the native sequence axis.
        sbhd = x.transpose(1, 2).contiguous().view(batch * seq, 1, heads, dim)
        output = torch.rope(sbhd, phase, False, False, True)
        return output.view(batch, seq, heads, dim).transpose(1, 2)

    return rotate(q), rotate(k)
