# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from functools import lru_cache, wraps
from inspect import signature

from swift.utils import get_logger

logger = get_logger()


@lru_cache(maxsize=1)
def _kernels():
    from mate.flash_attention.tilelang._flash_attention_bwd_post import pack_dq_from_accum_ws

    from .glm_musa_attention_kernel import make_backward, make_prepare
    return (make_prepare(), make_backward(), pack_dq_from_accum_ws(256, is_varlen=False, block_M=8, block_D=256))


def _supported(p):
    q = p['q']
    if (q.device.type != 'musa' or q.ndim != 4 or q.shape[0] < 1 or q.shape[1:] != (8202, 20, 256) or not p['is_causal']
            or p['is_bhsd'] or p['deterministic'] or p['return_softmax_d'] or p['softcap'] != 0
            or p['smscale'] not in (None, 0.0625) or p['dtype'] not in (None, 'bfloat16')
            or p['window_size'] not in ((-1, -1), (-1, 0))):
        return False
    if any(p[k] is not None for k in ('cu_seqlens_q', 'cu_seqlens_k', 'seqused_q', 'seqused_k', 'dq', 'dk', 'dv')):
        return False
    # Dispatch only for the MLA layouts validated on MP31. Batch stride may differ, e.g. a microbatch slice.
    strides = ((256, 2099712, 1), (256, 2099712, 1), (8960, 448, 1), (5120, 256, 1), (5120, 256, 1))
    for name, stride in zip(('q', 'k', 'v', 'out', 'dout'), strides):
        t = p[name]
        if (t.shape != q.shape or t.dtype != torch.bfloat16 or t.device != q.device or t.stride()[1:] != stride
                or t.stride(0) <= 0 or t.stride(0) % 8 or t.data_ptr() % 16):
            return False
    lse = p['softmax_lse']
    return (lse.shape == (q.size(0), 20, 8202) and lse.dtype == torch.float32 and lse.device == q.device
            and lse.is_contiguous() and 'S5000' in torch.musa.get_device_name(q.device))


def _dense_backward(q, k, v, out, dout, softmax_lse):
    prepare, backward, write_dq = _kernels()
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    # Reuse one sequence's temporary tensors on the caller's stream, independently of microbatch size.
    stats = q.new_empty((1, 20, 8202, 2), dtype=torch.float32)
    packed_do = q.new_empty((20, 65, 2, 128, 128))
    # All sequences have the same 10 valid rows in the last 128-row tile.
    packed_do[:, -1, :, 8202 % 128:, :].zero_()
    dq_accum = q.new_empty((1, 20, 8256, 256), dtype=torch.float32)
    for i in range(q.size(0)):
        seq = slice(i, i + 1)
        prepare(out[seq], dout[seq], None, None, packed_do, softmax_lse[seq], stats, 8202)
        dq_accum.zero_()
        backward(q[seq], k[seq], v[seq], out[seq], dq_accum, dk[seq], dv[seq], packed_do, None, None, None, None, stats,
                 8202, -1, 0, 0.0, 0.0625, 0.0625 * 1.44269504)
        write_dq(dq_accum, None, None, dq[seq])
    return dq, dk, dv


def register_glm_mate_backward():
    from mate.flash_attention.tilelang import flash_attention_varlen_bwd as mate_bwd

    original = mate_bwd.flashattn_varlen_bwd_interface
    if getattr(original, '_swift_glm47_backward', False):
        return
    params = signature(original)

    @wraps(original)
    def dispatch(*args, **kwargs):
        call = params.bind(*args, **kwargs)
        call.apply_defaults()
        p = call.arguments
        if not _supported(p):
            return original(*args, **kwargs)
        logger.info_once('Using GLM-4.7 S8202 MATE backward (tiled dO, reordered dQ, early dK/dV/dP buffer release) '
                         f'with microbatch {p["q"].size(0)}.')
        return _dense_backward(*(p[key] for key in ('q', 'k', 'v', 'out', 'dout', 'softmax_lse')))

    dispatch._swift_glm47_backward = True
    mate_bwd.flashattn_varlen_bwd_interface = dispatch
