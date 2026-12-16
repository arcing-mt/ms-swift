# Copyright (c) ModelScope Contributors. All rights reserved.
import torch
from functools import lru_cache, wraps
from inspect import signature

from swift.utils import get_logger

logger = get_logger()


@lru_cache(maxsize=16)
def _kernels(length, heads, seq_major):
    from .glm_musa_attention_kernel import make_backward, make_pack, make_prepare
    return make_prepare(length, heads), make_backward(length, heads), make_pack(length, heads, seq_major)


def _supported(p):
    q = p['q']
    if (q.device.type != 'musa' or q.ndim != 4 or q.shape[0] < 1 or q.size(3) != 256 or not p['is_causal']
            or p['is_bhsd'] or p['deterministic'] or p['return_softmax_d'] or p['softcap'] != 0
            or p['smscale'] not in (None, 0.0625) or p['dtype'] not in (None, 'bfloat16')
            or p['window_size'] not in ((-1, -1), (-1, 0))):
        return False
    if any(p[k] is not None for k in ('cu_seqlens_q', 'cu_seqlens_k', 'seqused_q', 'seqused_k', 'dq', 'dk', 'dv')):
        return False
    _, length, heads, _ = q.shape
    # Bound dispatch by complete KV tiles. All tail lengths share the same eligibility.
    if not (64 <= length // 64 <= 256 and 5 <= heads <= 32):
        return False
    dense = (heads * 256, 256, 1)
    transposed = (256, length * 256, 1)
    projected = (heads * 448, 448, 1)
    layouts = ((transposed, dense), (transposed, dense), (projected, dense), (dense, ), (dense, ))
    for name, allowed in zip(('q', 'k', 'v', 'out', 'dout'), layouts):
        t = p[name]
        if (t.shape != q.shape or t.dtype != torch.bfloat16 or t.device != q.device or t.stride()[1:] not in allowed
                or t.stride(0) <= 0 or t.stride(0) % 8 or t.data_ptr() % 16):
            return False
    lse = p['softmax_lse']
    return (lse.shape == (q.size(0), heads, length) and lse.dtype == torch.float32 and lse.device == q.device
            and lse.is_contiguous() and 'S5000' in torch.musa.get_device_name(q.device))


def _dense_backward(q, k, v, out, dout, softmax_lse):
    _, length, heads, _ = q.shape
    prepare, backward, write_dq = _kernels(length, heads, q.stride(2) == 256)
    dq, dk, dv = (torch.empty_like(t) for t in (q, k, v))
    # Reuse one sequence's temporary tensors on the caller's stream, independently of microbatch size.
    stats = q.new_empty((1, heads, length, 2), dtype=torch.float32)
    packed_do = q.new_empty((heads, (length + 127) // 128, 2, 128, 128))
    if length % 128:
        packed_do[:, -1, :, length % 128:, :].zero_()
    # Match the padded dQ head stride in make_backward.
    dq_accum = q.new_empty((1, heads, (length + 31) // 32 * 32, 256), dtype=torch.float32)
    for i in range(q.size(0)):
        seq = slice(i, i + 1)
        prepare(out[seq], dout[seq], packed_do, softmax_lse[seq], stats, dq_accum)
        backward(q[seq], k[seq], v[seq], out[seq], dq_accum, dk[seq], dv[seq], packed_do, None, None, None, None, stats,
                 length, -1, 0, 0.0, 0.0625, 0.0625 * 1.44269504)
        write_dq(dq_accum, dq[seq])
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
        logger.info_once('Using GLM-4.7 causal D256 MATE backward '
                         f'with microbatch {p["q"].size(0)}.')
        return _dense_backward(*(p[key] for key in ('q', 'k', 'v', 'out', 'dout', 'softmax_lse')))

    dispatch._swift_glm47_backward = True
    mate_bwd.flashattn_varlen_bwd_interface = dispatch
