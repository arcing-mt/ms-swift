# SPDX-License-Identifier: Apache-2.0
# Adapted from MATE 0.2.8.post2, _flash_attention_bwd_split.py and _flash_attention_bwd_post.py.
# The GLM specialization fuses dO packing with row statistics and unrolls the causal D256 backward.
from mate.flash_attention.tilelang._flash_attention_bwd_common import (JIT_COMPILE_FLAGS, JIT_PASS_CONFIGS, T,
                                                                       _annotate_sqmma, _tilelang_dtype_nbytes, cosize,
                                                                       perm_n, tilelang)


@tilelang.jit(
    out_idx=[],
    pass_configs=JIT_PASS_CONFIGS,
    verbose=False,
    compile_flags=JIT_COMPILE_FLAGS,
)
def make_backward(seqlen_q, heads_q):
    """One dense BF16 causal sequence. Use a reduced score GEMM for tails of up to 16 rows."""
    dim, block_M, block_N = 256, 64, 64
    dtype = 'bfloat16'
    score_log2_scale = 0.0625 * 1.44269504
    batch = 1
    heads_kv = heads_q
    seqlen_k = seqlen_q
    full_tiles = seqlen_q // block_M
    tail_start = full_tiles * block_M
    tail = seqlen_q % block_M
    first_wave = min(60, full_tiles)
    max_seq_q = (seqlen_q + 31) // 32 * 32
    accum_dtype = 'float'
    kv_grad_dtype = dtype
    dk_grad_heads = heads_kv
    dv_grad_heads = heads_kv
    L = block_N // 8  # 8 means 8 threads, L means Local Elem
    consumer0_threads = 256
    consumer1_threads = 256
    producer_threads = 128
    # All producers stage K/V. Only one warp issues the repeated Q/dO TMA copies.
    tma_threads = 32
    threads = consumer0_threads + consumer1_threads + producer_threads
    consumer1_start = consumer0_threads
    producer_start = consumer0_threads + consumer1_threads
    q_stride_b = T.dynamic('q_stride_b')
    q_stride_s = T.dynamic('q_stride_s')
    q_stride_h = T.dynamic('q_stride_h')
    k_stride_b = T.dynamic('k_stride_b')
    k_stride_s = T.dynamic('k_stride_s')
    k_stride_h = T.dynamic('k_stride_h')
    v_stride_b = T.dynamic('v_stride_b')
    v_stride_s = T.dynamic('v_stride_s')
    v_stride_h = T.dynamic('v_stride_h')
    o_stride_b = T.dynamic('o_stride_b')
    o_stride_s = T.dynamic('o_stride_s')
    o_stride_h = T.dynamic('o_stride_h')
    dk_stride_b = T.dynamic('dk_stride_b')
    dk_stride_s = T.dynamic('dk_stride_s')
    dk_stride_h = T.dynamic('dk_stride_h')
    dv_stride_b = T.dynamic('dv_stride_b')
    dv_stride_s = T.dynamic('dv_stride_s')
    dv_stride_h = T.dynamic('dv_stride_h')
    qk_dim = dim
    v_dim = dim
    dk_dim = dim
    dv_dim = dim
    q_shape = ((batch, seqlen_q, heads_q, qk_dim))
    k_shape = ((batch, seqlen_k, heads_kv, qk_dim))
    v_shape = ((batch, seqlen_k, heads_kv, v_dim))
    o_shape = ((batch, seqlen_q, heads_q, v_dim))
    dk_shape = ((batch, seqlen_k, dk_grad_heads, dk_dim))
    dv_shape = ((batch, seqlen_k, dv_grad_heads, dv_dim))
    q_strides = ((q_stride_b, q_stride_s, q_stride_h, 1))
    k_strides = ((k_stride_b, k_stride_s, k_stride_h, 1))
    v_strides = ((v_stride_b, v_stride_s, v_stride_h, 1))
    o_strides = ((o_stride_b, o_stride_s, o_stride_h, 1))
    q_type = T.StridedTensor(q_shape, q_strides, dtype)
    k_type = T.StridedTensor(k_shape, k_strides, dtype)
    v_type = T.StridedTensor(v_shape, v_strides, dtype)
    o_type = T.StridedTensor(o_shape, o_strides, dtype)
    dk_strides = ((dk_stride_b, dk_stride_s, dk_stride_h, 1))
    dv_strides = ((dv_stride_b, dv_stride_s, dv_stride_h, 1))
    dk_type = T.StridedTensor(dk_shape, dk_strides, kv_grad_dtype)
    dv_type = T.StridedTensor(dv_shape, dv_strides, kv_grad_dtype)
    dtype_bytes = _tilelang_dtype_nbytes(dtype)
    v_robust_bytes = cosize(v_shape, v_strides) * dtype_bytes

    def q_block(tensor, batch_idx, q_start, begin_seq, head, dim_start):

        local_q_start = q_start - begin_seq
        return tensor[
            batch_idx,
            local_q_start:local_q_start + block_M,
            head,
            dim_start:dim_start + dim // 2,
        ]

    def do_block(tensor, q_start, begin_seq, head, dim_start):
        q = q_start - begin_seq
        return tensor[head, q // 128, dim_start // 128, q % 128:q % 128 + block_M, 0:128]

    def kv_block(tensor, batch_idx, kv_start, begin_seq, head, dim_start):

        local_kv_start = kv_start - begin_seq
        return tensor[
            batch_idx,
            local_kv_start:local_kv_start + block_N,
            head,
            dim_start:dim_start + dim // 2,
        ]

    def kv_elem(tensor, batch_idx, kv_idx, begin_seq, head, dim_idx):

        return tensor[batch_idx, kv_idx - begin_seq, head, dim_idx]

    def kv_tile_e(tensor, batch_idx, kv_offset, begin_seq, head, dim_idx):
        return kv_elem(tensor, batch_idx, begin_seq + kv_offset, begin_seq, head, dim_idx)

    def kv_tile_b(tensor, batch_idx, kv_offset, begin_seq, head, dim_start):
        return kv_block(tensor, batch_idx, begin_seq + kv_offset, begin_seq, head, dim_start)

    def permuted_kv_idx(begin_seq, block_start, idx):
        return begin_seq + block_start + perm_n(idx, block_N)

    def permuted_kv_valid(begin_seq, block_start, idx, end_seq):
        return permuted_kv_idx(begin_seq, block_start, idx) < end_seq

    @T.macro
    def store_dv_half(
        tensor,
        cast,
        batch_idx,
        head,
        block_start,
        block_end,
        begin_seq,
        end_seq,
        dim_offset,
        grad_dim,
    ):
        if (block_end + begin_seq) > end_seq:
            for i, j in T.Parallel(block_N, dim // 2):
                kv_offset = block_start + i
                if begin_seq + kv_offset < end_seq:
                    if j < grad_dim - dim_offset:
                        T.copy(
                            cast[i, j],
                            kv_tile_e(
                                tensor,
                                batch_idx,
                                kv_offset,
                                begin_seq,
                                head,
                                dim_offset + j,
                            ),
                        )
        else:
            for i, j in T.Parallel(block_N, dim // 2):
                kv_offset = block_start + i
                if j < grad_dim - dim_offset:
                    T.copy(
                        cast[i, j],
                        kv_tile_e(
                            tensor,
                            batch_idx,
                            kv_offset,
                            begin_seq,
                            head,
                            dim_offset + j,
                        ),
                    )

    @T.macro
    def add_dq_tail(out, frag, batch_idx, head, row, offset, group):
        # One 16-row slice, four of the eight 8-column groups in each 64-column half.
        for i, t in T.Parallel(16, 64):
            g = (t // 8) % 4 + group
            j = (t // 32) * 64 + (g % 2) * 32 + (g // 2) * 8 + t % 8
            T.atomic_add(out[batch_idx, head, row + offset + i, dim // 2 + j], frag[offset + i, j])

    @T.macro
    def add_dq_pair(out, frag, batch_idx, head, row, offset, group):
        # One 16-row slice, two of the eight 8-column groups in each 64-column half.
        for i, t in T.Parallel(16, 32):
            g = (t // 8) % 2 + group
            j = (t // 16) * 64 + (g % 2) * 32 + (g // 2) * 8 + t % 8
            T.atomic_add(out[batch_idx, head, row + offset + i, dim // 2 + j], frag[offset + i, j])

    # Each 128-column half uses two 64 x 64 tiles. Keep the
    # existing barrier per Q half and accumulate the four products in order.
    @T.macro
    def load_qa(q, dst, batch_idx, row, head, col, ready, stage):
        _annotate_sqmma(dst[0, :, :], k_major=True)
        T.tma_copy(q[batch_idx, row:row + block_M, head, col:col + 64], dst[0, :, :], barrier=ready[stage])
        _annotate_sqmma(dst[1, :, :], k_major=True)
        T.tma_copy(q[batch_idx, row:row + block_M, head, col + 64:col + 128], dst[1, :, :], barrier=ready[stage])

    @T.macro
    def load_vt_half(desc, dst, col, block, head, ready):
        for stripe in T.unroll(4):
            T.mbarrier_expect_tx(ready, 4096)
            T.evaluate(
                T.tma_load(desc, ready[0], T.address_of(dst[stripe * 16, 0]), col, 0, stripe * 2, block, head, 0, 2, 2))

    @T.macro
    def load_vt_tail(V, dst, bz, begin_seq_kv, block_kv_start, kv_group, col, v_robust_desc):
        for stripe in T.unroll(4):
            for r, j in T.Parallel(16, dim // 2):
                i = stripe * 16 + r
                # Each group spans eight source rows. The robust descriptor guards the remainder.
                if r % 8 < (tail + 7) // 8:
                    T.copy(
                        kv_elem(
                            V,
                            bz,
                            permuted_kv_idx(begin_seq_kv, block_kv_start, i),
                            begin_seq_kv,
                            kv_group,
                            j + col,
                        ),
                        dst[i, j],
                        force_async_copy=True,
                        src_robust_desc=v_robust_desc,
                    )
                else:
                    dst[i, j] = 0.0

    @T.macro
    def load_dob(do, dst, head, row, half, ready, stage):
        _annotate_sqmma(dst, k_major=False, continuity=dim // 4)
        T.tma_copy(do[head, row // 128, half, row % 128:row % 128 + block_M, 0:64], dst[0:64, :], barrier=ready[stage])
        T.tma_copy(
            do[head, row // 128, half, row % 128:row % 128 + block_M, 64:128], dst[64:128, :], barrier=ready[stage])

    @T.macro
    def score_half(first, qa, kt, scores, clear):
        _annotate_sqmma(first[0, :, :], k_major=True)
        T.gemm(
            first[0, :, :],
            kt[0, :, :],
            scores,
            clear_accum=clear,
            wg_wait=-1,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow)
        _annotate_sqmma(qa[1, :, :], k_major=True)
        T.gemm(qa[1, :, :], kt[1, :, :], scores, wg_wait=-1, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

    # One 128-thread group computes the first 16 rows.
    @T.macro
    def score_tail(first, qa, kt, scores, clear):
        _annotate_sqmma(first[0, :, :], k_major=True)
        T.gemm(
            first[0, :16, :],
            kt[0, :, :],
            scores[:16, :],
            clear_accum=clear,
            wg_wait=-1,
            transpose_B=True,
            policy=T.GemmWarpPolicy.FullRow)
        _annotate_sqmma(qa[1, :, :], k_major=True)
        T.gemm(
            qa[1, :16, :], kt[1, :, :], scores[:16, :], wg_wait=-1, transpose_B=True, policy=T.GemmWarpPolicy.FullRow)

    @T.macro
    def store_ds(dp_accum, accs_cast, dSt_shared, dS_shared):
        # Each thread owns two eight-element groups, 16 rows apart. Convert and store
        # one group at a time, reversing the two destinations for the second group.
        for i, j in T.Parallel(block_M // 2, block_N):
            row = i // 16 * 32 + i % 16
            accs_cast[row, j] = T.cast(dp_accum[row, j], dtype)
        for i, t in T.Parallel(block_M // 2, 8):
            row = i // 16 * 32 + i % 16
            for lane_value in T.vectorized(L):
                dSt_shared[row, t * L + lane_value] = accs_cast[row, lane_value * 8 + t]
        for i, t in T.Parallel(block_M // 2, 8):
            row = i // 16 * 32 + i % 16
            for lane_value in T.vectorized(L):
                dS_shared[row, t * L + lane_value] = accs_cast[row, lane_value * 8 + t]
        T.sync_warp()
        for i, j in T.Parallel(block_M // 2, block_N):
            row = i // 16 * 32 + 16 + i % 16
            accs_cast[row, j] = T.cast(dp_accum[row, j], dtype)
        for i, t in T.Parallel(block_M // 2, 8):
            row = i // 16 * 32 + 16 + i % 16
            for lane_value in T.vectorized(L):
                dS_shared[row, t * L + lane_value] = accs_cast[row, lane_value * 8 + t]
        for i, t in T.Parallel(block_M // 2, 8):
            row = i // 16 * 32 + 16 + i % 16
            for lane_value in T.vectorized(L):
                dSt_shared[row, t * L + lane_value] = accs_cast[row, lane_value * 8 + t]
        T.sync_warp()

    @T.prim_func
    def glm47_attention_bwd(
            Q: q_type,  # type: ignore
            K: k_type,  # type: ignore
            V: v_type,  # type: ignore
            Output: o_type,  # type: ignore
            dQ_accum: T.Tensor([batch, heads_q, max_seq_q, dim], accum_dtype),  # type: ignore
            dK: dk_type,  # type: ignore
            dV: dv_type,  # type: ignore
            dO: T.Tensor([heads_q, (seqlen_q + 127) // 128, 2, 128, 128], dtype),  # type: ignore
            cu_seq_q: T.Tensor([batch + 1], T.int32),  # type: ignore
            cu_seq_kv: T.Tensor([batch + 1], T.int32),  # type: ignore
            seqused_q: T.Tensor([batch], T.int32),  # type: ignore
            seqused_k: T.Tensor([batch], T.int32),  # type: ignore
            Meta: T.Tensor([batch, heads_q, seqlen_q, 2], accum_dtype),
            max_seq_kv: T.int32,  # type: ignore
            window_size_left: T.int32,  # type: ignore
            window_size_right: T.int32,  # type: ignore
            softcap: T.float32,  # type: ignore
            smscale: T.float32,  # type: ignore
            rln2_scale: T.float32,  # type: ignore
    ):
        with T.Kernel(
                T.ceildiv(max_seq_kv, block_N),
                heads_q,
                batch,
                threads=threads,
        ) as (physical_x, by, bz):
            # At 184 KiB of shared memory per block, S5000 can run 60 blocks at once.
            # Reverse only complete KV tiles in the first wave. This groups nearby Q/dO reads and
            # pairs long causal loops with shorter ones as the first wave finishes.
            bx = T.if_then_else(physical_x < first_wave, first_wave - 1 - physical_x, physical_x)
            T.assume(qk_dim <= dim)
            T.assume(v_dim <= dim)
            T.assume(dk_dim <= dim)
            T.assume(dv_dim <= dim)
            T.assume(qk_dim % 8 == 0)
            T.assume(v_dim % 8 == 0)
            T.assume(dk_dim % 8 == 0)
            T.assume(dv_dim % 8 == 0)
            T.assume(q_stride_s % 8 == 0)
            T.assume(q_stride_h % 8 == 0)
            T.assume(k_stride_s % 8 == 0)
            T.assume(k_stride_h % 8 == 0)
            T.assume(v_stride_s % 8 == 0)
            T.assume(v_stride_h % 8 == 0)
            T.assume(o_stride_s % 8 == 0)
            T.assume(o_stride_h % 8 == 0)
            T.assume(dk_stride_s % 8 == 0)
            T.assume(dk_stride_h % 8 == 0)
            T.assume(dv_stride_s % 8 == 0)
            T.assume(dv_stride_h % 8 == 0)

            T.assume(q_stride_b % 8 == 0)
            T.assume(k_stride_b % 8 == 0)
            T.assume(v_stride_b % 8 == 0)
            T.assume(o_stride_b % 8 == 0)
            T.assume(dk_stride_b % 8 == 0)
            T.assume(dv_stride_b % 8 == 0)
            begin_seq_q = T.alloc_var(T.int32)
            end_seq_q = T.alloc_var(T.int32)
            begin_seq_kv = T.alloc_var(T.int32)
            end_seq_kv = T.alloc_var(T.int32)
            kv_group = T.alloc_var(T.int32)
            kv_group = by
            begin_seq_q = bz * seqlen_q
            end_seq_q = begin_seq_q + seqlen_q
            begin_seq_kv = bz * seqlen_k
            end_seq_kv = begin_seq_kv + seqlen_k

            # Allocate the 2-D dO tiles first so MP31 infers B32 swizzling for dV.
            # Q aliases these tiles with B16 swizzling until QK releases both halves.
            dOb_shared_0 = T.alloc_shared([2 * block_M, dim // 4], dtype)
            Qa_first = T.alloc_shared([1, block_M, 64], dtype)
            Qa_split_0 = T.view(dOb_shared_0, [2, block_M, dim // 4])
            dOb_shared_1 = T.alloc_shared([2 * block_M, dim // 4], dtype)
            Qa_split_1 = T.view(dOb_shared_1, [2, block_M, dim // 4])
            Qb_shared_0 = T.alloc_shared([block_M, dim // 2], dtype)
            dOa_shared_0 = Qb_shared_0
            Qb_shared_1 = T.alloc_shared([block_M, dim // 2], dtype)
            dOa_shared_1 = Qb_shared_1
            K_shared_0 = T.alloc_shared([block_N, dim // 2], dtype)
            K_shared_1 = T.alloc_shared([block_N, dim // 2], dtype)
            Kt_shared_0 = T.alloc_shared([2, block_N, dim // 4], dtype)
            Kt_shared_1 = T.alloc_shared([2, block_N, dim // 4], dtype)
            Vt_shared_0 = T.alloc_shared([block_N, dim // 2], dtype)
            Vt_shared_1 = T.alloc_shared([block_N, dim // 2], dtype)
            Pt_shared = T.alloc_shared([block_M, block_N], dtype)
            dSt_shared = T.alloc_shared([block_M, block_N], dtype)
            dS_shared = T.alloc_shared([block_M, block_N], dtype)

            # Release halves independently where possible. QK has one wait for both
            # halves of Qa, so a single barrier frees both for the aliased dOb loads.
            # Barriers for P and dS still protect both half-tile reads.
            bar_k = T.alloc_barrier(arrive_count=tma_threads)
            # Vt copies and Kt transposes must both finish before the first QK and dP.
            # T.alloc_barrier requires a constant count. Only the TMA warp signals full tiles.
            # All four producer warps copy the guarded tail and must signal its completion.
            bar_kt_vt = T.sblock_alloc_buffer((1, ), T.uint64, scope='shared.barrier')
            T.sblock_attr({
                'barrier_init': {
                    bar_kt_vt.data: [
                        consumer0_threads
                        + T.if_then_else(physical_x < seqlen_k // block_N, tma_threads, producer_threads)
                    ]
                }
            })
            bar_qa0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_qa1_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_qb0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_doa0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_dob0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            # Single-slot barriers alternate phase each iteration. The producer waits for
            # the previous dV and dK releases before loading Q and dO. These loads gate
            # the next P and dS, so their consumers cannot miss a phase transition.
            bar_qa0_free = T.alloc_barrier(arrive_count=consumer1_threads)
            bar_qa1_free = T.alloc_barrier(arrive_count=consumer1_threads)
            bar_qb0_free = T.alloc_barrier(arrive_count=consumer0_threads)
            bar_qb1_free = T.alloc_barrier(arrive_count=consumer0_threads)
            # Both dK waits precede the next dOa load. Waiting for dOa before dP
            # thus also protects dSt from being overwritten while dK reads it.
            bar_doa0_free = T.alloc_barrier(arrive_count=consumer0_threads)
            bar_doa1_free = T.alloc_barrier(arrive_count=consumer0_threads)
            bar_dob_free = T.alloc_barrier(arrive_count=consumer0_threads)
            bar_p_ready = T.alloc_barrier(arrive_count=consumer0_threads)
            # Each Q load waits for the previous dV to release its half. Once both Q halves are ready,
            # the previous dV has finished reading Pt, so Pt needs no separate release barrier.
            # Both consumers wait on this barrier after dSt and dS have both been written.
            bar_ds_ready = T.alloc_barrier(arrive_count=consumer0_threads)
            bar_ds_free = T.alloc_barrier(arrive_count=consumer1_threads)

            bar_setup_free = T.alloc_barrier(arrive_count=consumer0_threads + consumer1_threads)

            v_robust_desc = T.make_robust_desc(T.address_of(V[0, 0, 0, 0]), v_robust_bytes)
            meta_desc = T.make_robust_desc(T.address_of(Meta[0, 0, 0, 0]), batch * heads_q * seqlen_q * 8)
            tid = T.get_thread_binding()
            block_kv_start = bx * block_N
            block_kv_end = (bx + 1) * block_N
            local_seq_q = T.alloc_var(T.int32)
            local_seq_kv = T.alloc_var(T.int32)
            causal_offset = T.alloc_var(T.int32)
            local_seq_q = end_seq_q - begin_seq_q
            local_seq_kv = end_seq_kv - begin_seq_kv
            causal_offset = local_seq_kv - local_seq_q
            q_loop_start = T.alloc_var(T.int32)
            q_loop_end = T.alloc_var(T.int32)
            q_loop_start = begin_seq_q
            q_loop_end = end_seq_q
            q_local_start = T.alloc_var(T.int32)
            q_local_start = block_kv_start - causal_offset

            q_local_start = T.if_then_else(q_local_start > 0, q_local_start, 0)
            q_local_start = T.if_then_else(q_local_start < local_seq_q, q_local_start, local_seq_q)
            q_loop_start = (begin_seq_q + T.floordiv(q_local_start, block_M) * block_M)

            if (block_kv_start + begin_seq_kv) < end_seq_kv:
                if tid >= producer_start:
                    stage_producer = T.alloc_var(T.int32)
                    stage_producer = 0
                    T.tma_copy(
                        kv_block(
                            K,
                            bz,
                            begin_seq_kv + block_kv_start,
                            begin_seq_kv,
                            kv_group,
                            0,
                        ),
                        K_shared_0,
                        barrier=bar_k,
                    )
                    T.tma_copy(
                        kv_block(
                            K,
                            bz,
                            begin_seq_kv + block_kv_start,
                            begin_seq_kv,
                            kv_group,
                            dim // 2,
                        ),
                        K_shared_1,
                        barrier=bar_k,
                    )
                    if tid < producer_start + tma_threads:
                        T.barrier_arrive(bar_k)
                    if physical_x < seqlen_k // block_N:
                        # Exchange the two 8-way row axes to place row r at (r % 8) * 8 + r // 8.
                        # MUSA BF16 (5), byte strides, 16 x 128 tiles, B16 swizzle (1), 128B L2 promotion (2).
                        vt_desc = T.create_tma_descriptor(5, 5, V.data, dim, 8, 8, seqlen_k // block_N, heads_kv, 2,
                                                          16 * v_stride_s, 2 * v_stride_s, 128 * v_stride_s,
                                                          2 * v_stride_h, 128, 8, 2, 1, 1, 1, 1, 1, 1, 1, 0, 1, 2, 0)
                        if tid == producer_start:
                            load_vt_half(vt_desc, Vt_shared_1, dim // 2, bx, kv_group, bar_kt_vt)
                        T.barrier_wait(bar_k, 0)
                        if tid == producer_start:
                            load_vt_half(vt_desc, Vt_shared_0, 0, bx, kv_group, bar_kt_vt)
                    else:
                        # The descriptor covers only complete tiles. Guard the partial tile.
                        T.barrier_wait(bar_k, 0)
                        load_vt_tail(V, Vt_shared_0, bz, begin_seq_kv, block_kv_start, kv_group, 0, v_robust_desc)
                        load_vt_tail(V, Vt_shared_1, bz, begin_seq_kv, block_kv_start, kv_group, dim // 2,
                                     v_robust_desc)
                        T.async_copy_commit_group(0)
                        T.async_copy_wait_group(0)
                    if tid < producer_start + tma_threads or physical_x == seqlen_k // block_N:
                        T.barrier_arrive(bar_kt_vt)
                    if tid < producer_start + tma_threads:
                        for q_start in range(
                                q_loop_start,
                                q_loop_end,
                                block_M,
                        ):
                            # The previous bar_dob_free wait protects Qa_first. Only the
                            # second tile shares storage with the outstanding dV read.
                            _annotate_sqmma(Qa_first[0, :, :], k_major=True)
                            T.tma_copy(
                                Q[bz, q_start - begin_seq_q:q_start - begin_seq_q + block_M, by, :64],
                                Qa_first[0, :, :],
                                barrier=bar_qa0_ready[stage_producer])
                            T.barrier_wait(
                                bar_qa0_free,
                                stage_producer ^ 1,
                            )
                            _annotate_sqmma(Qa_split_0[1, :, :], k_major=True)
                            T.tma_copy(
                                Q[bz, q_start - begin_seq_q:q_start - begin_seq_q + block_M, by, 64:128],
                                Qa_split_0[1, :, :],
                                barrier=bar_qa0_ready[stage_producer])
                            T.barrier_arrive(bar_qa0_ready[stage_producer])

                            T.barrier_wait(
                                bar_qa1_free,
                                stage_producer ^ 1,
                            )
                            load_qa(Q, Qa_split_1, bz, q_start - begin_seq_q, by, 128, bar_qa1_ready, stage_producer)
                            T.barrier_arrive(bar_qa1_ready[stage_producer])

                            T.barrier_wait(
                                bar_doa0_free,
                                stage_producer ^ 1,
                            )
                            _annotate_sqmma(dOa_shared_0, k_major=True)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, 0),
                                dOa_shared_0,
                                barrier=bar_doa0_ready[stage_producer],
                            )

                            T.barrier_wait(
                                bar_doa1_free,
                                stage_producer ^ 1,
                            )
                            _annotate_sqmma(dOa_shared_1, k_major=True)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, dim // 2),
                                dOa_shared_1,
                                barrier=bar_doa0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_doa0_ready[stage_producer])

                            T.barrier_wait(
                                bar_dob_free,
                                stage_producer,
                            )
                            load_dob(dO, dOb_shared_0, by, q_start - begin_seq_q, 0, bar_dob0_ready, stage_producer)
                            load_dob(dO, dOb_shared_1, by, q_start - begin_seq_q, 1, bar_dob0_ready, stage_producer)
                            T.barrier_arrive(bar_dob0_ready[stage_producer])

                            T.barrier_wait(
                                bar_qb0_free,
                                stage_producer,
                            )
                            _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, 0),
                                Qb_shared_0,
                                barrier=bar_qb0_ready[stage_producer],
                            )

                            T.barrier_wait(
                                bar_qb1_free,
                                stage_producer,
                            )
                            _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, dim // 2),
                                Qb_shared_1,
                                barrier=bar_qb0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_qb0_ready[stage_producer])
                            stage_producer = stage_producer ^ 1
                    T.barrier_wait(bar_setup_free, 0)
                elif tid >= consumer1_start:
                    stage_consumer1 = T.alloc_var(T.int32)
                    phase_consumer1 = T.alloc_var(T.int32)
                    stage_consumer1 = 0
                    phase_consumer1 = 0
                    # The K transpose group has already waited for K before signaling this barrier.
                    T.barrier_wait(bar_kt_vt, 0)
                    dv_accum_0 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dq_accum = T.alloc_fragment([block_M, dim // 2], accum_dtype)
                    dq_odd = T.alloc_fragment([block_M, dim // 2], accum_dtype)
                    dv_accum_1 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dv_cast = T.alloc_fragment([block_N, dim // 2], dtype)
                    T.fill(dv_accum_0, 0.0)
                    T.fill(dv_accum_1, 0.0)
                    # Overlap 4, 2 and 6 pending dq_odd atomics per lane with the next two dV GEMMs and first dQ GEMM.
                    # They are consumed before the second dQ GEMM overwrites the fragment.
                    # Drain pending writes after the loop if the final tile extends beyond row 32.
                    for q_start in range(
                            q_loop_start,
                            q_loop_end,
                            block_M,
                    ):
                        T.barrier_wait(
                            bar_dob0_ready[stage_consumer1],
                            phase_consumer1,
                        )
                        T.barrier_wait(
                            bar_p_ready,
                            stage_consumer1,
                        )
                        _annotate_sqmma(Pt_shared, k_major=False, continuity=block_N)
                        dOb_view_0 = T.view(dOb_shared_0, [block_M, dim // 2])
                        _annotate_sqmma(dOb_view_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            Pt_shared,
                            dOb_view_0,
                            dv_accum_0,
                            clear_accum=False,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        if q_start > q_loop_start:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 48, 0)
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qa0_free)
                        dOb_view_1 = T.view(dOb_shared_1, [block_M, dim // 2])
                        _annotate_sqmma(dOb_view_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            Pt_shared,
                            dOb_view_1,
                            dv_accum_1,
                            clear_accum=False,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        if q_start > q_loop_start:
                            add_dq_pair(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 32, 4)
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qa1_free)

                        T.barrier_wait(
                            bar_ds_ready,
                            stage_consumer1,
                        )
                        _annotate_sqmma(dS_shared, k_major=True)
                        T.gemm(
                            dS_shared,
                            K_shared_0,
                            dq_accum,
                            wg_wait=-1,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        if q_start > q_loop_start:
                            add_dq_pair(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 32, 6)
                            add_dq_tail(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 48, 4)
                        T.wait_wgmma(0)
                        local_q_start = q_start - begin_seq_q
                        # Skip unused slices for small tails.
                        # Launch the second GEMM with 16 rows of the first half left to write.
                        # Permute the eight column groups independently for each 16-row slice.
                        for i, t in T.Parallel(48, dim // 2):
                            u = (i // 16) * 8 + (t // 8) % 8
                            row = (u % 3) * 16 + i % 16
                            group = ((u // 3) ^ ((u % 3) * 6)) % 8
                            j = (t // 64) * 64 + (group % 2) * 32 + (group // 2) * 8 + t % 8
                            if u % 3 == 0 or (tail > 16 and u % 3 == 1) or tail > 32 or local_q_start != tail_start:
                                T.atomic_add(dQ_accum[bz, by, local_q_start + row, j], dq_accum[row, j])
                        T.gemm(
                            dS_shared,
                            K_shared_1,
                            dq_odd,
                            wg_wait=-1,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        # Split the remaining 16 rows across the wait and dS release.
                        if q_start + 48 < q_loop_end:
                            for i, t in T.Parallel(16, 64):
                                j = (t // 32) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 2) * 8 + t % 8
                                T.atomic_add(dQ_accum[bz, by, local_q_start + 48 + i, j], dq_accum[48 + i, j])
                        T.wait_wgmma(0)
                        # The second dQ GEMM has finished reading dS. Release it before issuing atomics.
                        T.barrier_arrive(bar_ds_free)
                        # Reverse the column groups and swap adjacent groups on the second slice.
                        for i, t in T.Parallel(32, dim // 2):
                            u = (i // 16) * 8 + (t // 8) % 8
                            row = (u % 2) * 16 + i % 16
                            group = (u // 2) ^ (u % 2) ^ 7
                            j = (t // 64) * 64 + (group % 2) * 32 + (group // 2) * 8 + t % 8
                            if u % 2 == 0 or tail > 16 or local_q_start != tail_start:
                                T.atomic_add(dQ_accum[bz, by, local_q_start + row, dim // 2 + j], dq_odd[row, j])
                        if q_start + 32 < q_loop_end:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, local_q_start, 32, 0)
                        if q_start + 48 < q_loop_end:
                            for i, t in T.Parallel(16, 64):
                                j = (t // 32) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 2) * 8 + t % 8 + 16
                                T.atomic_add(dQ_accum[bz, by, local_q_start + 48 + i, j], dq_accum[48 + i, j])
                        phase_consumer1 = phase_consumer1 ^ stage_consumer1
                        stage_consumer1 = stage_consumer1 ^ 1
                    if tail == 0 or tail > 32:
                        last_row = ((seqlen_q - 1) // block_M) * block_M
                        add_dq_tail(dQ_accum, dq_odd, bz, by, last_row, 32, 4)
                        if tail == 0 or tail > 48:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, last_row, 48, 0)
                            add_dq_tail(dQ_accum, dq_odd, bz, by, last_row, 48, 4)
                    T.copy(dv_accum_0, dv_cast)
                    store_dv_half(
                        dV,
                        dv_cast,
                        bz,
                        by,
                        block_kv_start,
                        block_kv_end,
                        begin_seq_kv,
                        end_seq_kv,
                        0,
                        dv_dim,
                    )
                    T.copy(dv_accum_1, dv_cast)
                    store_dv_half(
                        dV,
                        dv_cast,
                        bz,
                        by,
                        block_kv_start,
                        block_kv_end,
                        begin_seq_kv,
                        end_seq_kv,
                        dim // 2,
                        dv_dim,
                    )
                    T.barrier_arrive(bar_setup_free)
                else:
                    stage_consumer0 = T.alloc_var(T.int32)
                    phase_consumer0 = T.alloc_var(T.int32)
                    stage_consumer0 = 0
                    phase_consumer0 = 0
                    dk_accum_0 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dk_accum_1 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    accs_accum = T.alloc_fragment([block_M, block_N], accum_dtype)
                    dp_accum = T.alloc_fragment([block_M, block_N], accum_dtype)
                    accs_cast = T.alloc_fragment([block_M, block_N], dtype)
                    lse_buffer = T.alloc_fragment([block_M], accum_dtype)
                    delta_buffer = T.alloc_fragment([block_M], accum_dtype)
                    T.barrier_wait(bar_k, 0)
                    # Transpose K in the QK group while the producer finishes loading V.
                    # Swap lane bit 3 with stripe bit 0 to distribute each 64-column half across stripes.
                    for stripe in T.unroll(4):
                        flip = ((tid >> 3) ^ stripe) & 1
                        lane = tid ^ (flip * 8)
                        i = (stripe ^ flip) * 16 + lane // 16
                        for d in T.vectorized(8):
                            col = lane % 16 * 8 + d
                            Kt_shared_0[col // 64, i, col % 64] = K_shared_0[perm_n(i, block_N), col]
                        for d in T.vectorized(8):
                            col = lane % 16 * 8 + d
                            Kt_shared_1[col // 64, i, col % 64] = K_shared_1[perm_n(i, block_N), col]
                    T.barrier_arrive(bar_kt_vt)
                    T.barrier_wait(bar_kt_vt, 0)
                    T.fill(dk_accum_0, 0.0)
                    T.fill(dk_accum_1, 0.0)
                    dk_cast_0 = T.alloc_fragment([block_N, dim // 2], dtype)
                    dk_cast_1 = T.alloc_fragment([block_N, dim // 2], dtype)
                    full_pairs = (full_tiles - bx) // 2
                    # FullRow SQMMA assigns each lane eight columns in two rows 16 apart.
                    # Low and high bytes mark masked scores for the two rows on the diagonal tile.
                    gap = (tid // 128) * 32 + (tid % 128) // 8 - (tid % 8) * 8
                    low = (255 << T.min(8, T.max(0, gap + 1))) & 255
                    high = (255 << T.min(8, T.max(0, gap + 17))) & 255
                    mask = T.alloc_var(T.int32)
                    mask = low | (high << 8)
                    for qpair in range(full_pairs):
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_first, Qa_split_0, Kt_shared_0, accs_accum, True)
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_split_1, Qa_split_1, Kt_shared_1, accs_accum, False)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair) * 64) - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free)
                        T.barrier_wait(
                            bar_doa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(dOa_shared_0, k_major=True)
                        T.gemm(
                            dOa_shared_0,
                            Vt_shared_0,
                            dp_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if qpair == 0:
                            for i, j in T.Parallel(block_M, block_N):
                                if i // 16 % 2 == 0:
                                    valid = ((mask >> (j // 8)) & 1) == 0
                                    accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb0_free)
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        # Q and KV have equal lengths and tile sizes. Only the diagonal tile needs a mask.
                        if qpair == 0:
                            for i, j in T.Parallel(block_M, block_N):
                                if i // 16 % 2 == 1:
                                    valid = ((mask >> (8 + j // 8)) & 1) == 0
                                    accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        # Release the dO/Q buffer once dP is complete, before computing P.
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free)
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair) * 64) - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free,
                            stage_consumer0 ^ 1,
                        )
                        store_ds(dp_accum, accs_cast, dSt_shared, dS_shared)
                        T.barrier_arrive(bar_ds_ready)
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_wait(
                            bar_ds_ready,
                            stage_consumer0,
                        )
                        _annotate_sqmma(dSt_shared, k_major=False, continuity=block_N)
                        _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_0,
                            dk_accum_0,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa0_free)
                        _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_1,
                            dk_accum_1,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa1_free)
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                        # The second Q tile in a pair is strictly below the causal diagonal.
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_first, Qa_split_0, Kt_shared_0, accs_accum, True)
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_split_1, Qa_split_1, Kt_shared_1, accs_accum, False)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair + 1) * 64) - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free)
                        T.barrier_wait(
                            bar_doa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(dOa_shared_0, k_major=True)
                        T.gemm(
                            dOa_shared_0,
                            Vt_shared_0,
                            dp_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb0_free)
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free)
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair + 1) * 64) - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free,
                            stage_consumer0 ^ 1,
                        )
                        store_ds(dp_accum, accs_cast, dSt_shared, dS_shared)
                        T.barrier_arrive(bar_ds_ready)
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_wait(
                            bar_ds_ready,
                            stage_consumer0,
                        )
                        _annotate_sqmma(dSt_shared, k_major=False, continuity=block_N)
                        _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_0,
                            dk_accum_0,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa0_free)
                        _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_1,
                            dk_accum_1,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa1_free)
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                    if (full_tiles - bx) % 2 == 1:
                        last_full_q = (bx + 2 * full_pairs) * block_M
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_first, Qa_split_0, Kt_shared_0, accs_accum, True)
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        score_half(Qa_split_1, Qa_split_1, Kt_shared_1, accs_accum, False)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, last_full_q - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free)
                        T.barrier_wait(
                            bar_doa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(dOa_shared_0, k_major=True)
                        T.gemm(
                            dOa_shared_0,
                            Vt_shared_0,
                            dp_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        if bx == full_tiles - 1:
                            for i, j in T.Parallel(block_M, block_N):
                                if i // 16 % 2 == 0:
                                    valid = ((mask >> (j // 8)) & 1) == 0
                                    accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb0_free)
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        if bx == full_tiles - 1:
                            for i, j in T.Parallel(block_M, block_N):
                                if i // 16 % 2 == 1:
                                    valid = ((mask >> (8 + j // 8)) & 1) == 0
                                    accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free)
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, last_full_q - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free,
                            stage_consumer0 ^ 1,
                        )
                        store_ds(dp_accum, accs_cast, dSt_shared, dS_shared)
                        T.barrier_arrive(bar_ds_ready)
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_wait(
                            bar_ds_ready,
                            stage_consumer0,
                        )
                        _annotate_sqmma(dSt_shared, k_major=False, continuity=block_N)
                        _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_0,
                            dk_accum_0,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa0_free)
                        _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_1,
                            dk_accum_1,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa1_free)
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                    for q_start in range(tail_start, seqlen_q, block_M):
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        # The small fragment maps to the first eight registers of each participating lane.
                        tail_accs_accum = T.alloc_fragment([16, block_N], accum_dtype)
                        T.fill(accs_accum, 0.0)
                        if tail <= 16:
                            if tid < 128:
                                score_tail(Qa_first, Qa_split_0, Kt_shared_0, tail_accs_accum, True)
                        else:
                            score_half(Qa_first, Qa_split_0, Kt_shared_0, accs_accum, True)
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        if tail <= 16:
                            if tid < 128:
                                score_tail(Qa_split_1, Qa_split_1, Kt_shared_1, tail_accs_accum, False)
                        else:
                            score_half(Qa_split_1, Qa_split_1, Kt_shared_1, accs_accum, False)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, q_start - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free)
                        if tail <= 16 and tid < 128:
                            for i, j in T.Parallel(16, block_N):
                                accs_accum[i, j] = tail_accs_accum[i, j]
                        T.barrier_wait(
                            bar_doa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(dOa_shared_0, k_major=True)
                        T.gemm(
                            dOa_shared_0,
                            Vt_shared_0,
                            dp_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb0_free)
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i in T.Parallel(block_M):
                            lse_buffer[i] = T.if_then_else(q_start + i < end_seq_q, lse_buffer[i], 2**30 *
                                                           (-1.44269504))
                        if (bx == full_tiles):
                            for i, j in T.Parallel(block_M, block_N):
                                accs_accum[i, j] = T.if_then_else(
                                    permuted_kv_valid(begin_seq_kv, block_kv_start, j, end_seq_kv),
                                    accs_accum[i, j],
                                    -(2**30),
                                )

                        if bx == full_tiles:
                            for i, j in T.Parallel(block_M, block_N):
                                valid = i >= perm_n(j, block_N)
                                accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free)
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready)
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, q_start - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        if not False and ((bx == full_tiles)):
                            for i, j in T.Parallel(block_M, block_N):
                                dp_accum[i, j] = T.if_then_else(
                                    permuted_kv_valid(begin_seq_kv, block_kv_start, j, end_seq_kv),
                                    dp_accum[i, j],
                                    0.0,
                                )
                        for i in T.Parallel(block_M):
                            delta_buffer[i] = T.if_then_else(q_start + i < end_seq_q, delta_buffer[i], 0.0)
                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)
                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = T.if_then_else(q_start + i < end_seq_q, dp_accum[i, j], 0.0)
                        T.barrier_wait(
                            bar_ds_free,
                            stage_consumer0 ^ 1,
                        )
                        store_ds(dp_accum, accs_cast, dSt_shared, dS_shared)
                        T.barrier_arrive(bar_ds_ready)
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_wait(
                            bar_ds_ready,
                            stage_consumer0,
                        )
                        _annotate_sqmma(dSt_shared, k_major=False, continuity=block_N)
                        _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_0,
                            dk_accum_0,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa0_free)
                        _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            dSt_shared,
                            Qb_shared_1,
                            dk_accum_1,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_doa1_free)
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                    T.copy(dk_accum_0, dk_cast_0)
                    T.copy(dk_accum_1, dk_cast_1)
                    if (block_kv_end + begin_seq_kv) > end_seq_kv:
                        for i, j in T.Parallel(block_N, dim // 2):
                            kv_offset = block_kv_start + i
                            if begin_seq_kv + kv_offset < end_seq_kv:
                                if j < dk_dim:
                                    T.copy(
                                        dk_cast_0[i, j],
                                        kv_tile_e(dK, bz, kv_offset, begin_seq_kv, by, j),
                                    )
                                if dim // 2 + j < dk_dim:
                                    T.copy(
                                        dk_cast_1[i, j],
                                        kv_tile_e(
                                            dK,
                                            bz,
                                            kv_offset,
                                            begin_seq_kv,
                                            by,
                                            dim // 2 + j,
                                        ),
                                    )
                    else:
                        for i, j in T.Parallel(block_N, dim // 2):
                            kv_offset = block_kv_start + i
                            if j < dk_dim:
                                T.copy(
                                    dk_cast_0[i, j],
                                    kv_tile_e(dK, bz, kv_offset, begin_seq_kv, by, j),
                                )
                            if dim // 2 + j < dk_dim:
                                T.copy(
                                    dk_cast_1[i, j],
                                    kv_tile_e(
                                        dK,
                                        bz,
                                        kv_offset,
                                        begin_seq_kv,
                                        by,
                                        dim // 2 + j,
                                    ),
                                )
                    T.barrier_arrive(bar_setup_free)

    return glm47_attention_bwd


@tilelang.jit(
    out_idx=[],
    pass_configs=JIT_PASS_CONFIGS,
    verbose=False,
    compile_flags=JIT_COMPILE_FLAGS,
)
def make_prepare(seqlen_q, heads):
    """Pack dO, compute row statistics and clear the FP32 dQ workspace in independent blocks."""
    dim, threads, dtype = 256, 640, 'bfloat16'
    batch = 1
    o_stride_b = T.dynamic('o_stride_b')
    o_stride_s = heads * dim
    o_stride_h = 256
    do_stride_b = T.dynamic('do_stride_b')
    do_stride_s = heads * dim
    do_stride_h = 256
    runtime_dim = 256
    # Neighboring warps read adjacent heads of the BSHD output and its gradient.
    heads_per_block = 10
    rows_per_block = threads // (heads_per_block * 32)
    values_per_lane = dim // 32
    q_shape = (batch, seqlen_q, heads, runtime_dim)
    o_type = T.StridedTensor(q_shape, (o_stride_b, o_stride_s, o_stride_h, 1), dtype)
    do_type = T.StridedTensor(q_shape, (do_stride_b, do_stride_s, do_stride_h, 1), dtype)

    # Walk 10-row blocks backwards per head.
    clear_rows = (seqlen_q + 15) // 16 * 16
    blocks_per_head = (clear_rows * dim + threads * 4 - 1) // (threads * 4)
    blocks_per_group = (seqlen_q + rows_per_block - 1) // rows_per_block
    prepare_blocks = blocks_per_group * ((heads + heads_per_block - 1) // heads_per_block)
    clear_blocks = heads * blocks_per_head

    @T.prim_func
    def compute_delta_kernel(
            Output: o_type,  # type: ignore
            dO: do_type,  # type: ignore
            packed_dO: T.Tensor([heads, (seqlen_q + 127) // 128, 2, 128, 128], dtype),
            InputLse: T.Tensor([batch, heads, seqlen_q], 'float'),
            Stats: T.Tensor([batch, heads, seqlen_q, 2], 'float'),
            Accum: T.Tensor([1, heads, (seqlen_q + 31) // 32 * 32, 256], 'float'),
    ):
        with T.Kernel(prepare_blocks + clear_blocks, threads=threads) as block:
            # Use streaming stores for the 16-byte writes to avoid displacing cached attention inputs.
            T.import_source("""
            __device__ __forceinline__ void glm_clear_four(void* ptr) {
                __stcs(reinterpret_cast<float4*>(ptr), make_float4(0, 0, 0, 0));
            }

            __device__ __forceinline__ void glm_store_do(void* out, const void* src) {
                float4 value;
                __builtin_memcpy(&value, src, sizeof(value));
                __stcs(reinterpret_cast<float4*>(out), value);
            }

            __device__ __forceinline__ void glm_write_stats(void* ptr, float lse, float delta) {
                __stcs(reinterpret_cast<float2*>(ptr), make_float2(lse, delta));
            }
            """)
            T.assume(o_stride_b % 8 == 0)
            T.assume(do_stride_b % 8 == 0)
            tid = T.get_thread_binding()
            if block < prepare_blocks:
                bx = block % blocks_per_group
                head_group = block // blocks_per_group
                warp_idx = tid // 32
                lane_idx = tid % 32
                by = head_group * heads_per_block + warp_idx % heads_per_block
                q_slot = bx * rows_per_block + warp_idx // heads_per_block
                if by < heads and q_slot < seqlen_q:
                    delta_local = T.alloc_local([1], 'float')
                    delta_local[0] = 0.0
                    d_start = lane_idx * values_per_lane
                    output_local = T.alloc_local([values_per_lane], dtype)
                    do_local = T.alloc_local([values_per_lane], dtype)
                    for d_local in T.vectorized(values_per_lane):
                        output_local[d_local] = Output[0, q_slot, by, d_start + d_local]
                        do_local[d_local] = dO[0, q_slot, by, d_start + d_local]
                    packed_ptr = T.access_ptr(
                        packed_dO[by, q_slot // 128, lane_idx // 16, q_slot % 128, (lane_idx % 16) * 8], 'w', extent=8)
                    T.evaluate(
                        T.call_extern('void', 'glm_store_do', packed_ptr, T.access_ptr(do_local[0], 'r', extent=8)))
                    for d_local in range(values_per_lane):
                        delta_local[0] += (
                            T.cast(output_local[d_local], 'float32') * T.cast(do_local[d_local], 'float32'))
                    delta_local[0] += T.shfl_xor(delta_local[0], 16)
                    delta_local[0] += T.shfl_xor(delta_local[0], 8)
                    delta_local[0] += T.shfl_xor(delta_local[0], 4)
                    delta_local[0] += T.shfl_xor(delta_local[0], 2)
                    delta_local[0] += T.shfl_xor(delta_local[0], 1)
                    if lane_idx == 0:
                        value = InputLse[0, by, q_slot]
                        scaled_lse = T.if_then_else(T.isfinite(value), value, 2**30) * (-1.44269504)
                        stats_ptr = T.access_ptr(Stats[0, by, q_slot, 0], 'w', extent=2)
                        T.evaluate(T.call_extern('void', 'glm_write_stats', stats_ptr, scaled_lse, delta_local[0]))
            else:
                clear_block = block - prepare_blocks
                head = heads - 1 - clear_block // blocks_per_head
                tile = blocks_per_head - 1 - clear_block % blocks_per_head
                idx = (tile * threads + tid) * 4
                if idx < clear_rows * dim:
                    ptr = T.access_ptr(Accum[0, head, idx // dim, idx % dim], 'w', extent=4)
                    T.evaluate(T.call_extern('void', 'glm_clear_four', ptr))

    return compute_delta_kernel


@tilelang.jit(
    out_idx=[],
    pass_configs=JIT_PASS_CONFIGS,
    verbose=False,
    compile_flags=JIT_COMPILE_FLAGS,
)
def make_pack(seqlen_q, heads, seq_major):
    """Convert dQ in reverse head order to read recently accumulated heads first."""
    stride_b = T.dynamic('stride_b')
    strides = (stride_b, heads * 256, 256, 1) if seq_major else (stride_b, 256, seqlen_q * 256, 1)

    @T.prim_func
    def glm47_pack_dq(
            Accum: T.Tensor([1, heads, (seqlen_q + 31) // 32 * 32, 256], 'float'),  # type: ignore
            Output: T.StridedTensor([1, seqlen_q, heads, 256], strides, 'bfloat16'),  # type: ignore
    ):
        with T.Kernel((seqlen_q + 2) // 3, heads, threads=96) as (bx, by):
            # Use streaming stores for the 16-byte writes to avoid displacing cached attention inputs.
            T.import_source("""
            __device__ __forceinline__ void glm_write_eight(void* out, const void* src) {
                float4 value;
                __builtin_memcpy(&value, src, sizeof(value));
                __stcs(reinterpret_cast<float4*>(out), value);
            }
            """)
            head = heads - 1 - by
            # Each warp converts one row, storing eight BF16 values per lane.
            tid = T.get_thread_binding()
            row = bx * 3 + tid // 32
            if row < seqlen_q:
                col = (tid % 32) * 8
                values = T.alloc_local([8], 'bfloat16')
                for i in T.vectorized(8):
                    values[i] = T.cast(Accum[0, head, row, col + i], 'bfloat16')

                T.evaluate(
                    T.call_extern('void', 'glm_write_eight', T.access_ptr(Output[0, row, head, col], 'w', extent=8),
                                  T.access_ptr(values[0], 'r', extent=8)))

    return glm47_pack_dq
