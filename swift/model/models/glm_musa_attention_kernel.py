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
def make_backward():
    """One dense BF16 causal sequence. Split the last 10 query rows from the full 64-row tiles."""
    dim, block_M, block_N = 256, 64, 64
    dtype = 'bfloat16'
    score_log2_scale = 0.0625 * 1.44269504
    batch = 1
    heads_q = 20
    heads_kv = heads_q
    max_seq_q = 8256
    seqlen_q = 8202
    seqlen_k = 8202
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
    k_robust_bytes = cosize(k_shape, k_strides) * dtype_bytes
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

    @T.prim_func
    def glm47_attention_bwd(
            Q: q_type,  # type: ignore
            K: k_type,  # type: ignore
            V: v_type,  # type: ignore
            Output: o_type,  # type: ignore
            dQ_accum: T.Tensor([batch, heads_q, max_seq_q, dim], accum_dtype),  # type: ignore
            dK: dk_type,  # type: ignore
            dV: dv_type,  # type: ignore
            dO: T.Tensor([heads_q, 65, 2, 128, 128], dtype),  # type: ignore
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
            # Issue KV tiles 59..0 then 60..128. This groups nearby Q/dO reads and
            # pairs long causal loops with shorter ones as the first wave finishes.
            first_wave = 60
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

            Qa_shared_0 = T.alloc_shared([block_M, dim // 2], dtype)
            dOb_shared_0 = Qa_shared_0
            Qa_shared_1 = T.alloc_shared([block_M, dim // 2], dtype)
            dOb_shared_1 = Qa_shared_1
            Qb_shared_0 = T.alloc_shared([block_M, dim // 2], dtype)
            dOa_shared_0 = Qb_shared_0
            Qb_shared_1 = T.alloc_shared([block_M, dim // 2], dtype)
            dOa_shared_1 = Qb_shared_1
            K_shared_0 = T.alloc_shared([block_N, dim // 2], dtype)
            K_shared_1 = T.alloc_shared([block_N, dim // 2], dtype)
            Kt_shared_0 = T.alloc_shared([block_N, dim // 2], dtype)
            Kt_shared_1 = T.alloc_shared([block_N, dim // 2], dtype)
            Vt_shared_0 = T.alloc_shared([block_N, dim // 2], dtype)
            Vt_shared_1 = T.alloc_shared([block_N, dim // 2], dtype)
            Pt_shared = T.alloc_shared([block_M, block_N], dtype)
            dSt_shared = T.alloc_shared([block_M, block_N], dtype)
            dS_shared = T.alloc_shared([block_M, block_N], dtype)

            # Release halves independently where possible. QK has one wait for both
            # halves of Qa, so a single barrier frees both for the aliased dOb loads.
            # Barriers for P and dS still protect both half-tile reads.
            bar_k = T.alloc_barrier(arrive_count=producer_threads)
            bar_kt = T.alloc_barrier(arrive_count=producer_threads)
            bar_vt = T.alloc_barrier(arrive_count=producer_threads)
            bar_qa0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_qa1_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_qb0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_doa0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_dob0_ready = T.alloc_barrier(arrive_count=[tma_threads, tma_threads])
            bar_qa0_free = T.alloc_barrier(arrive_count=[consumer1_threads, consumer1_threads])
            bar_qa1_free = T.alloc_barrier(arrive_count=[consumer1_threads, consumer1_threads])
            bar_qb0_free = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_qb1_free = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            # Both dK waits precede the next dOa load. Waiting for dOa before dP
            # thus also protects dSt from being overwritten while dK reads it.
            bar_doa0_free = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_doa1_free = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_dob_free = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_p_ready = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_p_free = T.alloc_barrier(arrive_count=[consumer1_threads, consumer1_threads])
            bar_ds_ready = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])
            bar_ds_free = T.alloc_barrier(arrive_count=[consumer1_threads, consumer1_threads])
            bar_dst_ready = T.alloc_barrier(arrive_count=[consumer0_threads, consumer0_threads])

            bar_setup_free = T.alloc_barrier(arrive_count=consumer0_threads + consumer1_threads)

            T.sync_threads()
            k_robust_desc = T.make_robust_desc(T.address_of(K[0, 0, 0, 0]), k_robust_bytes)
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

            causal_q_local_mask_end = T.alloc_var(T.int32)
            causal_q_mask_end = T.alloc_var(T.int32)
            causal_q_local_mask_end = block_kv_end - causal_offset
            causal_q_local_mask_end = T.if_then_else(causal_q_local_mask_end > 0, causal_q_local_mask_end, 0)
            causal_q_mask_end = (begin_seq_q + T.ceildiv(causal_q_local_mask_end, block_M) * block_M)
            causal_q_mask_end = T.if_then_else(causal_q_mask_end < end_seq_q, causal_q_mask_end, end_seq_q)

            if (block_kv_start + begin_seq_kv) < end_seq_kv:
                if tid >= producer_start:
                    stage_producer = T.alloc_var(T.int32)
                    phase_producer = T.alloc_var(T.int32)
                    prev_stage_producer = T.alloc_var(T.int32)
                    prev_phase_producer = T.alloc_var(T.int32)
                    stage_producer = 0
                    phase_producer = 0
                    prev_stage_producer = 1
                    prev_phase_producer = 1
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
                    T.barrier_arrive(bar_k)
                    for i, j in T.Parallel(block_N, dim // 2):
                        T.copy(
                            kv_elem(
                                K,
                                bz,
                                permuted_kv_idx(begin_seq_kv, block_kv_start, i),
                                begin_seq_kv,
                                kv_group,
                                j,
                            ),
                            Kt_shared_0[i, j],
                            force_async_copy=True,
                            src_robust_desc=k_robust_desc,
                        )
                    for i, j in T.Parallel(block_N, dim // 2):
                        T.copy(
                            kv_elem(
                                K,
                                bz,
                                permuted_kv_idx(begin_seq_kv, block_kv_start, i),
                                begin_seq_kv,
                                kv_group,
                                j + dim // 2,
                            ),
                            Kt_shared_1[i, j],
                            force_async_copy=True,
                            src_robust_desc=k_robust_desc,
                        )
                    for i, j in T.Parallel(block_N, dim // 2):
                        T.copy(
                            kv_elem(
                                V,
                                bz,
                                permuted_kv_idx(begin_seq_kv, block_kv_start, i),
                                begin_seq_kv,
                                kv_group,
                                j,
                            ),
                            Vt_shared_0[i, j],
                            force_async_copy=True,
                            src_robust_desc=v_robust_desc,
                        )
                    for i, j in T.Parallel(block_N, dim // 2):
                        T.copy(
                            kv_elem(
                                V,
                                bz,
                                permuted_kv_idx(begin_seq_kv, block_kv_start, i),
                                begin_seq_kv,
                                kv_group,
                                j + dim // 2,
                            ),
                            Vt_shared_1[i, j],
                            force_async_copy=True,
                            src_robust_desc=v_robust_desc,
                        )
                    T.async_copy_commit_group(0)
                    T.async_copy_wait_group(0)
                    T.barrier_arrive(bar_kt)
                    T.barrier_arrive(bar_vt)
                    if tid < producer_start + tma_threads:
                        for q_start in range(
                                q_loop_start,
                                q_loop_end,
                                block_M,
                        ):
                            T.barrier_wait(
                                bar_qa0_free[prev_stage_producer],
                                prev_phase_producer,
                            )
                            _annotate_sqmma(Qa_shared_0, k_major=True)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, 0),
                                Qa_shared_0,
                                barrier=bar_qa0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_qa0_ready[stage_producer])

                            T.barrier_wait(
                                bar_qa1_free[prev_stage_producer],
                                prev_phase_producer,
                            )
                            _annotate_sqmma(Qa_shared_1, k_major=True)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, dim // 2),
                                Qa_shared_1,
                                barrier=bar_qa1_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_qa1_ready[stage_producer])

                            T.barrier_wait(
                                bar_doa0_free[prev_stage_producer],
                                prev_phase_producer,
                            )
                            _annotate_sqmma(dOa_shared_0, k_major=True)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, 0),
                                dOa_shared_0,
                                barrier=bar_doa0_ready[stage_producer],
                            )

                            T.barrier_wait(
                                bar_doa1_free[prev_stage_producer],
                                prev_phase_producer,
                            )
                            _annotate_sqmma(dOa_shared_1, k_major=True)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, dim // 2),
                                dOa_shared_1,
                                barrier=bar_doa0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_doa0_ready[stage_producer])

                            T.barrier_wait(
                                bar_dob_free[stage_producer],
                                phase_producer,
                            )
                            _annotate_sqmma(dOb_shared_0, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, 0),
                                dOb_shared_0,
                                barrier=bar_dob0_ready[stage_producer],
                            )

                            _annotate_sqmma(dOb_shared_1, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                do_block(dO, q_start, begin_seq_q, by, dim // 2),
                                dOb_shared_1,
                                barrier=bar_dob0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_dob0_ready[stage_producer])

                            T.barrier_wait(
                                bar_qb0_free[stage_producer],
                                phase_producer,
                            )
                            _annotate_sqmma(Qb_shared_0, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, 0),
                                Qb_shared_0,
                                barrier=bar_qb0_ready[stage_producer],
                            )

                            T.barrier_wait(
                                bar_qb1_free[stage_producer],
                                phase_producer,
                            )
                            _annotate_sqmma(Qb_shared_1, k_major=False, continuity=dim // 4)
                            T.tma_copy(
                                q_block(Q, bz, q_start, begin_seq_q, by, dim // 2),
                                Qb_shared_1,
                                barrier=bar_qb0_ready[stage_producer],
                            )
                            T.barrier_arrive(bar_qb0_ready[stage_producer])
                            prev_stage_producer = stage_producer
                            prev_phase_producer = phase_producer
                            phase_producer = phase_producer ^ stage_producer
                            stage_producer = stage_producer ^ 1
                    T.barrier_wait(bar_setup_free, 0)
                elif tid >= consumer1_start:
                    stage_consumer1 = T.alloc_var(T.int32)
                    phase_consumer1 = T.alloc_var(T.int32)
                    stage_consumer1 = 0
                    phase_consumer1 = 0
                    T.barrier_wait(bar_k, 0)
                    T.barrier_wait(bar_kt, 0)
                    T.barrier_wait(bar_vt, 0)
                    dv_accum_0 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dq_accum = T.alloc_fragment([block_M, dim // 2], accum_dtype)
                    dq_odd = T.alloc_fragment([block_M, dim // 2], accum_dtype)
                    dv_accum_1 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dv_cast = T.alloc_fragment([block_N, dim // 2], dtype)
                    T.fill(dv_accum_0, 0.0)
                    T.fill(dv_accum_1, 0.0)
                    # Overlap the last three slices of dq_odd with the next dV and dQ GEMMs.
                    # They are consumed before the second dQ GEMM overwrites the fragment.
                    # The final tile has only 10 valid rows, all written in the first 32.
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
                            bar_p_ready[stage_consumer1],
                            phase_consumer1,
                        )
                        _annotate_sqmma(Pt_shared, k_major=False, continuity=block_N)
                        _annotate_sqmma(dOb_shared_0, k_major=False, continuity=dim // 4)
                        T.gemm(
                            Pt_shared,
                            dOb_shared_0,
                            dv_accum_0,
                            clear_accum=False,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        if q_start > q_loop_start:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 32, 4)
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qa0_free[stage_consumer1])
                        _annotate_sqmma(dOb_shared_1, k_major=False, continuity=dim // 4)
                        T.gemm(
                            Pt_shared,
                            dOb_shared_1,
                            dv_accum_1,
                            clear_accum=False,
                            wg_wait=-1,
                            transpose_A=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        if q_start > q_loop_start:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 48, 0)
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qa1_free[stage_consumer1])
                        T.barrier_arrive(bar_p_free[stage_consumer1])

                        T.barrier_wait(
                            bar_ds_ready[stage_consumer1],
                            phase_consumer1,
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
                            add_dq_tail(dQ_accum, dq_odd, bz, by, q_start - begin_seq_q - block_M, 48, 4)
                        T.wait_wgmma(0)
                        local_q_start = q_start - begin_seq_q
                        # Launch the second GEMM with 16 rows of the first half left to write.
                        # Visit the eight column groups in 0, 4, 1, 5, 2, 6, 3, 7 order for FP32 atomics.
                        for i, t in T.Parallel(48, dim // 2):
                            j = (t // 64) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 4) * 8 + t % 8
                            T.atomic_add(dQ_accum[bz, by, local_q_start + i, j], dq_accum[i, j])
                        T.gemm(
                            dS_shared,
                            K_shared_1,
                            dq_odd,
                            wg_wait=-1,
                            clear_accum=True,
                            policy=T.GemmWarpPolicy.FullCol,
                        )
                        # Split the remaining 16 rows across the wait and dS release.
                        # The final tile has only ten valid rows in each half.
                        if q_start + 48 < q_loop_end:
                            for i, t in T.Parallel(16, 64):
                                j = (t // 32) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 2) * 8 + t % 8
                                T.atomic_add(dQ_accum[bz, by, local_q_start + 48 + i, j], dq_accum[48 + i, j])
                        T.wait_wgmma(0)
                        for i, t in T.Parallel(16, dim // 2):
                            j = (t // 64) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 4) * 8 + t % 8
                            T.atomic_add(dQ_accum[bz, by, local_q_start + i, dim // 2 + j], dq_odd[i, j])
                        T.barrier_arrive(bar_ds_free[stage_consumer1])
                        for i, t in T.Parallel(16, dim // 2):
                            j = (t // 64) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 4) * 8 + t % 8
                            T.atomic_add(dQ_accum[bz, by, local_q_start + 16 + i, dim // 2 + j], dq_odd[16 + i, j])
                        if q_start + 32 < q_loop_end:
                            add_dq_tail(dQ_accum, dq_odd, bz, by, local_q_start, 32, 0)
                        if q_start + 48 < q_loop_end:
                            for i, t in T.Parallel(16, 64):
                                j = (t // 32) * 64 + ((t // 8) % 2) * 32 + ((t // 16) % 2) * 8 + t % 8 + 16
                                T.atomic_add(dQ_accum[bz, by, local_q_start + 48 + i, j], dq_accum[48 + i, j])
                        phase_consumer1 = phase_consumer1 ^ stage_consumer1
                        stage_consumer1 = stage_consumer1 ^ 1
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
                    prev_stage_consumer0 = T.alloc_var(T.int32)
                    prev_phase_consumer0 = T.alloc_var(T.int32)
                    stage_consumer0 = 0
                    phase_consumer0 = 0
                    prev_stage_consumer0 = 1
                    prev_phase_consumer0 = 1
                    dk_accum_0 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    dk_accum_1 = T.alloc_fragment([block_N, dim // 2], accum_dtype)
                    accs_accum = T.alloc_fragment([block_M, block_N], accum_dtype)
                    dp_accum = T.alloc_fragment([block_M, block_N], accum_dtype)
                    accs_cast = T.alloc_fragment([block_M, block_N], dtype)
                    lse_buffer = T.alloc_fragment([block_M], accum_dtype)
                    delta_buffer = T.alloc_fragment([block_M], accum_dtype)
                    T.barrier_wait(bar_k, 0)
                    T.barrier_wait(bar_kt, 0)
                    T.barrier_wait(bar_vt, 0)
                    T.fill(dk_accum_0, 0.0)
                    T.fill(dk_accum_1, 0.0)
                    dk_cast_0 = T.alloc_fragment([block_N, dim // 2], dtype)
                    dk_cast_1 = T.alloc_fragment([block_N, dim // 2], dtype)
                    for qpair in range((128 - bx) // 2):
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_0, k_major=True)
                        T.gemm(
                            Qa_shared_0,
                            Kt_shared_0,
                            accs_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_1, k_major=True)
                        T.gemm(
                            Qa_shared_1,
                            Kt_shared_1,
                            accs_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair) * 64) - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free[stage_consumer0])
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
                        T.barrier_arrive(bar_qb0_free[stage_consumer0])
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        if ((bx + 2 * qpair) * 64) < causal_q_mask_end:
                            for i, j in T.Parallel(block_M, block_N):
                                q_idx = ((bx + 2 * qpair) * 64) - begin_seq_q + i
                                k_idx = bx * block_N + perm_n(j, block_N)
                                valid = q_idx + causal_offset >= k_idx
                                accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        # Release the dO/Q buffer once dP is complete, before computing P.
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free[stage_consumer0])
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        T.barrier_wait(
                            bar_p_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready[stage_consumer0])
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair) * 64) - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        T.copy(dp_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dS_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_ds_ready[stage_consumer0])
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dSt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_arrive(bar_dst_ready[stage_consumer0])
                        T.barrier_wait(
                            bar_dst_ready[stage_consumer0],
                            phase_consumer0,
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
                        T.barrier_arrive(bar_doa0_free[stage_consumer0])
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
                        T.barrier_arrive(bar_doa1_free[stage_consumer0])
                        prev_stage_consumer0 = stage_consumer0
                        prev_phase_consumer0 = phase_consumer0
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_0, k_major=True)
                        T.gemm(
                            Qa_shared_0,
                            Kt_shared_0,
                            accs_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_1, k_major=True)
                        T.gemm(
                            Qa_shared_1,
                            Kt_shared_1,
                            accs_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair + 1) * 64) - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free[stage_consumer0])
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
                        T.barrier_arrive(bar_qb0_free[stage_consumer0])
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        if ((bx + 2 * qpair + 1) * 64) < causal_q_mask_end:
                            for i, j in T.Parallel(block_M, block_N):
                                q_idx = ((bx + 2 * qpair + 1) * 64) - begin_seq_q + i
                                k_idx = bx * block_N + perm_n(j, block_N)
                                valid = q_idx + causal_offset >= k_idx
                                accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free[stage_consumer0])
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        T.barrier_wait(
                            bar_p_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready[stage_consumer0])
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, ((bx + 2 * qpair + 1) * 64) - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        T.copy(dp_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dS_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_ds_ready[stage_consumer0])
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dSt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_arrive(bar_dst_ready[stage_consumer0])
                        T.barrier_wait(
                            bar_dst_ready[stage_consumer0],
                            phase_consumer0,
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
                        T.barrier_arrive(bar_doa0_free[stage_consumer0])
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
                        T.barrier_arrive(bar_doa1_free[stage_consumer0])
                        prev_stage_consumer0 = stage_consumer0
                        prev_phase_consumer0 = phase_consumer0
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                    if (128 - bx) % 2 == 1:
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_0, k_major=True)
                        T.gemm(
                            Qa_shared_0,
                            Kt_shared_0,
                            accs_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_1, k_major=True)
                        T.gemm(
                            Qa_shared_1,
                            Kt_shared_1,
                            accs_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, (8128) - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free[stage_consumer0])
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
                        T.barrier_arrive(bar_qb0_free[stage_consumer0])
                        _annotate_sqmma(dOa_shared_1, k_major=True)
                        T.gemm(
                            dOa_shared_1,
                            Vt_shared_1,
                            dp_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )

                        if (8128) < causal_q_mask_end:
                            for i, j in T.Parallel(block_M, block_N):
                                q_idx = (8128) - begin_seq_q + i
                                k_idx = bx * block_N + perm_n(j, block_N)
                                valid = q_idx + causal_offset >= k_idx
                                accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free[stage_consumer0])
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        T.barrier_wait(
                            bar_p_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready[stage_consumer0])
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, (8128) - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )

                        for i, j in T.Parallel(block_M, block_N):
                            dp_accum[i, j] = ((dp_accum[i, j] - delta_buffer[i]) * accs_accum[i, j] * smscale)

                        T.barrier_wait(
                            bar_ds_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        T.copy(dp_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dS_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_ds_ready[stage_consumer0])
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dSt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_arrive(bar_dst_ready[stage_consumer0])
                        T.barrier_wait(
                            bar_dst_ready[stage_consumer0],
                            phase_consumer0,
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
                        T.barrier_arrive(bar_doa0_free[stage_consumer0])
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
                        T.barrier_arrive(bar_doa1_free[stage_consumer0])
                        prev_stage_consumer0 = stage_consumer0
                        prev_phase_consumer0 = phase_consumer0
                        phase_consumer0 = phase_consumer0 ^ stage_consumer0
                        stage_consumer0 = stage_consumer0 ^ 1
                    for q_start in range(8192, 8202, 64):
                        T.barrier_wait(
                            bar_qa0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_0, k_major=True)
                        T.gemm(
                            Qa_shared_0,
                            Kt_shared_0,
                            accs_accum,
                            clear_accum=True,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        T.barrier_wait(
                            bar_qa1_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        _annotate_sqmma(Qa_shared_1, k_major=True)
                        T.gemm(
                            Qa_shared_1,
                            Kt_shared_1,
                            accs_accum,
                            wg_wait=-1,
                            transpose_B=True,
                            policy=T.GemmWarpPolicy.FullRow,
                        )
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, q_start - begin_seq_q + i, 0],
                                lse_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_dob_free[stage_consumer0])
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
                        T.barrier_arrive(bar_qb0_free[stage_consumer0])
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
                        if (bx == 128):
                            for i, j in T.Parallel(block_M, block_N):
                                accs_accum[i, j] = T.if_then_else(
                                    permuted_kv_valid(begin_seq_kv, block_kv_start, j, end_seq_kv),
                                    accs_accum[i, j],
                                    -(2**30),
                                )

                        if q_start < causal_q_mask_end:
                            for i, j in T.Parallel(block_M, block_N):
                                q_idx = q_start - begin_seq_q + i
                                k_idx = bx * block_N + perm_n(j, block_N)
                                valid = q_idx + causal_offset >= k_idx
                                accs_accum[i, j] = T.if_then_else(valid, accs_accum[i, j], -(2**30))

                        T.wait_wgmma(0)
                        T.barrier_arrive(bar_qb1_free[stage_consumer0])
                        for i, j in T.Parallel(block_M, block_N):
                            accs_accum[i, j] = T.exp2(
                                T.call_pure_extern('float32', 'fmaf', accs_accum[i, j], score_log2_scale,
                                                   lse_buffer[i]))

                        T.copy(accs_accum, accs_cast)
                        T.barrier_wait(
                            bar_p_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                Pt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_p_ready[stage_consumer0])
                        for i in T.Parallel(block_M):
                            T.copy(
                                Meta[bz, by, q_start - begin_seq_q + i, 1],
                                delta_buffer[i],
                                src_robust_desc=meta_desc,
                            )
                        if not False and ((bx == 128)):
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
                            bar_ds_free[prev_stage_consumer0],
                            prev_phase_consumer0,
                        )
                        T.copy(dp_accum, accs_cast)
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dS_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_arrive(bar_ds_ready[stage_consumer0])
                        for i, t in T.Parallel(block_M, 8):
                            base = t * L
                            for lane_value in T.vectorized(L):
                                dSt_shared[i, base + lane_value] = accs_cast[i, lane_value * 8 + t]
                        T.sync_warp()
                        T.barrier_wait(
                            bar_qb0_ready[stage_consumer0],
                            phase_consumer0,
                        )
                        T.barrier_arrive(bar_dst_ready[stage_consumer0])
                        T.barrier_wait(
                            bar_dst_ready[stage_consumer0],
                            phase_consumer0,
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
                        T.barrier_arrive(bar_doa0_free[stage_consumer0])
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
                        T.barrier_arrive(bar_doa1_free[stage_consumer0])
                        prev_stage_consumer0 = stage_consumer0
                        prev_phase_consumer0 = phase_consumer0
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
def make_prepare():
    """Pack dO and store each row's negative base-2 LSE and FP32 delta for the backward kernel."""
    dim, threads, dtype = 256, 640, 'bfloat16'
    heads = 20
    batch = T.dynamic('batch')
    seqlen_q = T.dynamic('seqlen_q')
    o_stride_b = T.dynamic('o_stride_b')
    o_stride_s = T.dynamic('o_stride_s')
    o_stride_h = T.dynamic('o_stride_h')
    do_stride_b = T.dynamic('do_stride_b')
    do_stride_s = T.dynamic('do_stride_s')
    do_stride_h = T.dynamic('do_stride_h')
    runtime_dim = T.dynamic('runtime_dim')
    num_queries = batch * seqlen_q
    # Neighboring warps read adjacent heads of the BSHD output and its gradient.
    heads_per_block = 10
    rows_per_block = threads // (heads_per_block * 32)
    values_per_lane = dim // 32
    q_shape = (batch, seqlen_q, heads, runtime_dim)
    o_type = T.StridedTensor(q_shape, (o_stride_b, o_stride_s, o_stride_h, 1), dtype)
    do_type = T.StridedTensor(q_shape, (do_stride_b, do_stride_s, do_stride_h, 1), dtype)

    def q_elem(tensor, q_idx, head, dim_idx):

        batch_idx = q_idx // seqlen_q
        local_q_idx = q_idx - batch_idx * seqlen_q
        return tensor[batch_idx, local_q_idx, head, dim_idx]

    @T.prim_func
    def compute_delta_kernel(
            Output: o_type,  # type: ignore
            dO: do_type,  # type: ignore
            cu_seq_q: T.Tensor([batch + 1], T.int32),  # type: ignore
            seqused_q: T.Tensor([batch], T.int32),  # type: ignore
            packed_dO: T.Tensor([heads, 65, 2, 128, 128], dtype),
            InputLse: T.Tensor([batch, heads, seqlen_q], 'float'),
            Stats: T.Tensor([batch, heads, seqlen_q, 2], 'float'),
            max_seq_q_arg: T.int32,  # type: ignore
    ):
        with T.Kernel(
                T.ceildiv(
                    num_queries,
                    rows_per_block,
                ),
                heads // heads_per_block,
                threads=threads,
        ) as (bx, head_group):
            T.assume(runtime_dim <= dim)
            T.assume(runtime_dim % 8 == 0)
            T.assume(o_stride_s % 8 == 0)
            T.assume(o_stride_h % 8 == 0)
            T.assume(do_stride_s % 8 == 0)
            T.assume(do_stride_h % 8 == 0)
            T.assume(o_stride_b % 8 == 0)
            T.assume(do_stride_b % 8 == 0)
            tid = T.get_thread_binding()
            warp_idx = tid // 32
            lane_idx = tid % 32
            by = head_group * heads_per_block + warp_idx % heads_per_block
            q_slot = bx * rows_per_block + warp_idx // heads_per_block
            q_idx = T.alloc_var(T.int32)
            valid_q = T.alloc_var(T.bool)
            q_idx = q_slot
            valid_q = q_slot < num_queries

            delta_local = T.alloc_local([1], 'float')
            delta_local[0] = 0.0
            d_start = lane_idx * values_per_lane
            output_local = T.alloc_fragment([values_per_lane], dtype)
            do_local = T.alloc_fragment([values_per_lane], dtype)
            if valid_q and d_start < runtime_dim:
                for d_local in T.Parallel(values_per_lane):
                    output_local[d_local] = q_elem(Output, q_idx, by, d_start + d_local)
                    do_local[d_local] = q_elem(dO, q_idx, by, d_start + d_local)
                    col = d_start + d_local
                    packed_dO[by, q_idx // 128, col // 128, q_idx % 128, col % 128] = do_local[d_local]
                for d_local in range(values_per_lane):
                    delta_local[0] += T.cast(output_local[d_local], 'float32') * T.cast(do_local[d_local], 'float32')
            delta_local[0] += T.shfl_xor(delta_local[0], 16)
            delta_local[0] += T.shfl_xor(delta_local[0], 8)
            delta_local[0] += T.shfl_xor(delta_local[0], 4)
            delta_local[0] += T.shfl_xor(delta_local[0], 2)
            delta_local[0] += T.shfl_xor(delta_local[0], 1)
            if lane_idx == 0:
                if valid_q:
                    value = InputLse[0, by, q_slot]
                    Stats[0, by, q_slot, 0] = T.if_then_else(T.isfinite(value), value, 2**30) * (-1.44269504)
                    Stats[0, by, q_slot, 1] = delta_local[0]

    return compute_delta_kernel
