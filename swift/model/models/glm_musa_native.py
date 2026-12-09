# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
import torch.nn.functional as F


def native_rms_norm(self, x):
    if x.device.type == 'musa' and x.dtype == self.weight.dtype == torch.bfloat16:
        return torch.rms_norm(x, (x.shape[-1], ), self.weight, self.variance_epsilon)
    return type(self).forward(self, x)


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
