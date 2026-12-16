# Copyright (c) ModelScope Contributors. All rights reserved.
import pytest
import torch
from inspect import signature


@pytest.mark.parametrize('length,heads,dense', [
    (4096, 10, True),
    (4103, 5, False),
    (4112, 20, False),
    (4113, 20, False),
    (4129, 10, True),
    (4145, 16, False),
])
def test_dense_causal_backward(length, heads, dense):
    pytest.importorskip('torch_musa')
    if not torch.musa.is_available() or 'S5000' not in torch.musa.get_device_name(0):
        pytest.skip('Requires S5000')
    from flash_attn_interface import flash_attn_func
    from mate.flash_attention.tilelang.flash_attention_varlen_bwd import flashattn_varlen_bwd_interface

    from swift.model.models.glm_musa_attention import _dense_backward, _supported

    # Bypass any process-wide Swift wrapper for the reference.
    reference = getattr(flashattn_varlen_bwd_interface, '__wrapped__', flashattn_varlen_bwd_interface)

    def sample(width=256):
        return torch.randn((1, length, heads, width), device='musa', dtype=torch.bfloat16)

    q, k, v = sample(), sample(), sample(256 if dense else 448)[..., :256]
    if not dense:
        q, k = (x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k))
    out, lse, *_ = flash_attn_func(q, k, v, causal=True, return_softmax_lse=True)
    inputs = (q, k, v, out.contiguous(), sample(), lse.contiguous())
    call = signature(reference).bind(*inputs, length, length, is_causal=True)
    call.apply_defaults()
    assert _supported(call.arguments)
    assert not _supported(dict(call.arguments, is_causal=False))
    expected = reference(*call.args, **call.kwargs)
    actual = _dense_backward(*inputs)
    for grad, ref in zip(actual, expected):
        error = (grad.float() - ref.float()).norm() / ref.float().norm()
        assert error.item() < 1e-3
