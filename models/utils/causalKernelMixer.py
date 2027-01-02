"""Causal kernel mixer with strictly causal conv, FP32 scan, and per-head RMSNorm."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from .platform_kernels import get_platform_profile

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_MULTI_SLOT_CHUNK_LEN = 64
_MULTI_SLOT_CHUNK_BT = 64
_MULTI_SLOT_CHUNK_BS = 16
_MULTI_SLOT_CHUNK_MIN_SEQ_LEN = 32
_MULTI_SLOT_CHUNK_DOT_PRECISION = "auto"
_USE_FUSED_MIXER_UPROJ: bool = True


if _HAS_TRITON:
    @triton.jit
    def _linear_scan_fwd_kernel(
        a_ptr,
        b_ptr,
        init_ptr,
        h_ptr,
        T,
        D,
        HAS_INIT: tl.constexpr,
        BROADCAST_A: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        b_base = b_ptr + bh * T * D
        h_base = h_ptr + bh * T * D
        a_base = a_ptr + (bh * T if BROADCAST_A else bh * T * D)

        if HAS_INIT:
            h = tl.load(init_ptr + bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            h = tl.zeros([BLOCK_D], dtype=tl.float32)

        for t in range(T):
            b_t = tl.load(b_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if BROADCAST_A:
                a_t = tl.load(a_base + t).to(tl.float32)
            else:
                a_t = tl.load(a_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            h = a_t * h + b_t
            tl.store(h_base + t * D + offs_d, h, mask=mask_d)

    @triton.jit
    def _linear_scan_bwd_kernel(
        a_ptr,
        h_ptr,
        init_ptr,
        grad_h_ptr,
        grad_a_ptr,
        grad_b_ptr,
        grad_init_ptr,
        T,
        D,
        HAS_INIT: tl.constexpr,
        BROADCAST_A: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        h_base = h_ptr + bh * T * D
        gh_base = grad_h_ptr + bh * T * D
        gb_base = grad_b_ptr + bh * T * D
        a_base = a_ptr + (bh * T if BROADCAST_A else bh * T * D)
        ga_base = grad_a_ptr + (bh * T if BROADCAST_A else bh * T * D)

        if HAS_INIT:
            init_vec = tl.load(init_ptr + bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            init_vec = tl.zeros([BLOCK_D], dtype=tl.float32)

        dh = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rev in range(T):
            t = T - 1 - rev
            dh = dh + tl.load(gh_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            tl.store(gb_base + t * D + offs_d, dh, mask=mask_d)

            if t > 0:
                h_prev = tl.load(h_base + (t - 1) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            else:
                h_prev = init_vec

            if BROADCAST_A:
                da_t = tl.sum(dh * h_prev, axis=0)
                tl.store(ga_base + t, da_t)
                a_t = tl.load(a_base + t).to(tl.float32)
            else:
                da_t = dh * h_prev
                tl.store(ga_base + t * D + offs_d, da_t, mask=mask_d)
                a_t = tl.load(a_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            dh = dh * a_t

        if HAS_INIT:
            tl.store(grad_init_ptr + bh * D + offs_d, dh, mask=mask_d)

    @triton.jit
    def _multi_slot_scan_fwd_kernel(
        a_ptr,
        w_ptr,
        r_ptr,
        v_ptr,
        init_ptr,
        y_ptr,
        final_ptr,
        s_ckpt_ptr,
        T,
        M,
        D,
        num_chunks,
        CHUNK_LEN: tl.constexpr,
        HAS_INIT: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        SAVE_CKPT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]
        offs_md = offs_m[:, None] * D + offs_d[None, :]
        stride_md = M * D

        a_base = a_ptr + (bh * T) * M
        w_base = w_ptr + (bh * T) * M
        r_base = r_ptr + (bh * T) * M
        v_base = v_ptr + (bh * T) * D
        y_base = y_ptr + (bh * T) * D
        init_base = init_ptr + (bh * M) * D
        final_base = final_ptr + (bh * M) * D
        ckpt_base = s_ckpt_ptr + ((bh * num_chunks) * M) * D

        if HAS_INIT:
            s = tl.load(init_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            s = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for c in range(num_chunks):
            if SAVE_CKPT:
                tl.store(ckpt_base + c * stride_md + offs_md, s, mask=mask_md)
            t_start = c * CHUNK_LEN
            t_end = tl.minimum(t_start + CHUNK_LEN, T)
            chunk_len = t_end - t_start
            for k in range(chunk_len):
                t = t_start + k
                a_t = tl.load(a_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                w_t = tl.load(w_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                r_t = tl.load(r_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                v_t = tl.load(v_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

                if READ_BEFORE_WRITE:
                    y_t = tl.sum(r_t[:, None] * s, axis=0)
                    s = a_t[:, None] * s + w_t[:, None] * v_t[None, :]
                else:
                    s = a_t[:, None] * s + w_t[:, None] * v_t[None, :]
                    y_t = tl.sum(r_t[:, None] * s, axis=0)

                tl.store(y_base + t * D + offs_d, y_t, mask=mask_d)

        tl.store(final_base + offs_md, s, mask=mask_md)

    @triton.jit
    def _multi_slot_scan_bwd_kernel(
        a_ptr,
        w_ptr,
        r_ptr,
        v_ptr,
        s_ckpt_ptr,
        chunk_buf_ptr,
        grad_y_ptr,
        grad_final_ptr,
        grad_a_ptr,
        grad_w_ptr,
        grad_r_ptr,
        grad_v_ptr,
        grad_init_ptr,
        T,
        M,
        D,
        num_chunks,
        buf_len,
        CHUNK_LEN: tl.constexpr,
        HAS_INIT: tl.constexpr,
        HAS_GRAD_Y: tl.constexpr,
        HAS_GRAD_FINAL: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0).to(tl.int64)
        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]
        offs_md = offs_m[:, None] * D + offs_d[None, :]
        stride_md = M * D

        a_base = a_ptr + (bh * T) * M
        w_base = w_ptr + (bh * T) * M
        r_base = r_ptr + (bh * T) * M
        v_base = v_ptr + (bh * T) * D
        gy_base = grad_y_ptr + (bh * T) * D
        ga_base = grad_a_ptr + (bh * T) * M
        gw_base = grad_w_ptr + (bh * T) * M
        gr_base = grad_r_ptr + (bh * T) * M
        gv_base = grad_v_ptr + (bh * T) * D
        ckpt_base = s_ckpt_ptr + ((bh * num_chunks) * M) * D
        chunk_buf_base = chunk_buf_ptr + ((bh * buf_len) * M) * D
        grad_final_base = grad_final_ptr + (bh * M) * D
        grad_init_base = grad_init_ptr + (bh * M) * D

        if HAS_GRAD_FINAL:
            ds = tl.load(grad_final_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            ds = tl.zeros([BLOCK_M, BLOCK_D], dtype=tl.float32)

        for rev_c in range(num_chunks):
            c = num_chunks - 1 - rev_c
            t_start = c * CHUNK_LEN
            t_end = tl.minimum(t_start + CHUNK_LEN, T)
            chunk_len = t_end - t_start

            # Forward-replay chunk from exact FP32 checkpoint to populate chunk_buf with S_{t-1}.
            s = tl.load(ckpt_base + c * stride_md + offs_md, mask=mask_md, other=0.0).to(tl.float32)
            for k in range(chunk_len):
                t = t_start + k
                tl.store(chunk_buf_base + k * stride_md + offs_md, s, mask=mask_md)
                a_t = tl.load(a_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                w_t = tl.load(w_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                v_t = tl.load(v_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                s = a_t[:, None] * s + w_t[:, None] * v_t[None, :]

            # Ensure all warps finish writing chunk_buf before any warp reads it.
            tl.debug_barrier()

            # Backward-sweep chunk without any division by a_t.
            for rev_k in range(chunk_len):
                k = chunk_len - 1 - rev_k
                t = t_start + k
                s_prev = tl.load(chunk_buf_base + k * stride_md + offs_md, mask=mask_md, other=0.0).to(tl.float32)
                a_t = tl.load(a_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                w_t = tl.load(w_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                r_t = tl.load(r_base + t * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                v_t = tl.load(v_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                if HAS_GRAD_Y:
                    gy_t = tl.load(gy_base + t * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                else:
                    gy_t = tl.zeros([BLOCK_D], dtype=tl.float32)

                if READ_BEFORE_WRITE:
                    grad_a_t = tl.sum(ds * s_prev, axis=1)
                    grad_w_t = tl.sum(ds * v_t[None, :], axis=1)
                    grad_v_t = tl.sum(ds * w_t[:, None], axis=0)
                    grad_r_t = tl.sum(s_prev * gy_t[None, :], axis=1)
                    ds = ds * a_t[:, None] + r_t[:, None] * gy_t[None, :]
                else:
                    grad_r_t = (
                        a_t * tl.sum(s_prev * gy_t[None, :], axis=1)
                        + w_t * tl.sum(v_t * gy_t, axis=0)
                    )
                    ds = ds + r_t[:, None] * gy_t[None, :]
                    grad_a_t = tl.sum(ds * s_prev, axis=1)
                    grad_w_t = tl.sum(ds * v_t[None, :], axis=1)
                    grad_v_t = tl.sum(ds * w_t[:, None], axis=0)
                    ds = ds * a_t[:, None]

                tl.store(ga_base + t * M + offs_m, grad_a_t, mask=mask_m)
                tl.store(gw_base + t * M + offs_m, grad_w_t, mask=mask_m)
                tl.store(gr_base + t * M + offs_m, grad_r_t, mask=mask_m)
                tl.store(gv_base + t * D + offs_d, grad_v_t, mask=mask_d)

            # Ensure all warps finish reading chunk_buf before the next chunk overwrites it.
            tl.debug_barrier()

        if HAS_INIT:
            tl.store(grad_init_base + offs_md, ds, mask=mask_md)

    @triton.jit
    def _chunk_dot(a, b, DOT_PREC: tl.constexpr):
        if DOT_PREC == "fp16":
            out = tl.dot(a.to(tl.float16), b.to(tl.float16), out_dtype=tl.float32)
        else:
            out = tl.dot(a, b, input_precision=DOT_PREC)
        return out

    @triton.jit
    def _chunk_fwd_h_fused_kernel(
        a_ptr,
        w_ptr,
        v_ptr,
        g_ptr,
        init_ptr,
        h_ckpt_ptr,
        final_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_INIT: tl.constexpr,
        CLAMP_MIN: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_H: tl.constexpr,
        BD_H: tl.constexpr,
    ):
        """Kernel 1 (Fwd-1): Fused log2 cumsum + inter-chunk state recurrence.

        Computes chunk-local ``g_c = cumsum(log2(a_c))`` in registers, writes
        transient ``g`` once (when ``id_ == 0``), and updates recurrent state ``H``.
        """
        im = tl.program_id(0)
        id_ = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_m = im * BM_H + tl.arange(0, BM_H)
        offs_d = id_ * BD_H + tl.arange(0, BD_H)
        offs_t = tl.arange(0, BT)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]
        offs_md = offs_m[:, None] * D + offs_d[None, :]
        stride_md = M * D

        stride_mt = H * M
        stride_dt = H * D
        a_base = a_ptr + (b * T_pad * H + h_idx) * M
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        ckpt_base = h_ckpt_ptr + ((bh * NT) * M) * D
        init_base = init_ptr + (bh * M) * D
        final_base = final_ptr + (bh * M) * D

        is_last_row = (offs_t == (BT - 1))[:, None]

        if HAS_INIT:
            h = tl.load(init_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            h = tl.zeros([BM_H, BD_H], dtype=tl.float32)

        for c in range(NT):
            tl.store(ckpt_base + c * stride_md + offs_md, h, mask=mask_md)
            t_off = c * BT
            offs_tm = (t_off + offs_t)[:, None] * stride_mt + offs_m[None, :]
            a_c = tl.load(a_base + offs_tm, mask=mask_m[None, :], other=1.0).to(tl.float32)
            if CLAMP_MIN:
                a_c = tl.minimum(tl.maximum(a_c, 1e-6), 1.0)
            log2_a = tl.log2(a_c)
            g_c = tl.cumsum(log2_a, axis=0)
            g_end = tl.sum(tl.where(is_last_row, g_c, 0.0), axis=0)

            if id_ == 0:
                tl.store(
                    g_base + (t_off + offs_t)[:, None] * M + offs_m[None, :],
                    g_c,
                    mask=mask_m[None, :],
                )

            w_c = tl.load(w_base + offs_tm, mask=mask_m[None, :], other=0.0).to(tl.float32)
            v_c = tl.load(
                v_base + (t_off + offs_t)[:, None] * stride_dt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)

            w_scaled = w_c * tl.exp2(g_end[None, :] - g_c)
            h = h * tl.exp2(g_end)[:, None] + _chunk_dot(tl.trans(w_scaled), v_c, DOT_PREC)

        tl.store(final_base + offs_md, h, mask=mask_md)

    @triton.jit
    def _chunk_fwd_o_sram_kernel(
        w_ptr,
        r_ptr,
        v_ptr,
        g_ptr,
        h_ckpt_ptr,
        y_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM_O: tl.constexpr,
        BD_O: tl.constexpr,
        SINGLE_M: tl.constexpr,
    ):
        """Kernel 2 (Fwd-2): On-chip SRAM fused inter + intra-chunk output kernel.

        Never materializes ``A_c`` in HBM: computes 16x16 off-diagonal ``A_pq`` blocks
        and 16-step diagonal causal columns strictly in registers/SRAM.
        """
        pid0 = tl.program_id(0)
        num_sub: tl.constexpr = BT // BS
        p = pid0 % num_sub
        id_ = pid0 // num_sub
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_i = tl.arange(0, BS)
        offs_d = id_ * BD_O + tl.arange(0, BD_O)
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        y_base = y_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D

        c_start = c * BT
        p_start = p * BS
        o_p = tl.zeros([BS, BD_O], dtype=tl.float32)
        j_limit: tl.constexpr = (BS - 1) if READ_BEFORE_WRITE else BS

        if SINGLE_M:
            offs_m = tl.arange(0, BM_O)
            mask_m = offs_m < M
            mask_md = mask_m[:, None] & mask_d[None, :]
            r_p = tl.load(
                r_base + (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            if READ_BEFORE_WRITE:
                t_loc_read = p_start + offs_i - 1
                mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                g_read_p = tl.load(
                    g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                    mask=mask_read,
                    other=0.0,
                ).to(tl.float32)
            else:
                g_read_p = tl.load(
                    g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)

            # 1. Inter-chunk contribution: (r_p * exp2(g_read_p)) @ H_c
            h_c = tl.load(
                h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
            ).to(tl.float32)
            o_p = o_p + _chunk_dot(r_p * tl.exp2(g_read_p), h_c, DOT_PREC)

            # 2. Off-diagonal sub-blocks q = 0 .. p - 1 (A_pq strictly on-chip!)
            if p > 0:
                g_ref = tl.load(
                    g_base + (c_start + p_start - 1) * M + offs_m, mask=mask_m, other=0.0
                ).to(tl.float32)
                r_p_off = r_p * tl.exp2(g_read_p - g_ref[None, :])
                for q in range(p):
                    q_start = q * BS
                    w_q = tl.load(
                        w_base + (c_start + q_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    g_q = tl.load(
                        g_base + (c_start + q_start + offs_i)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    A_pq = _chunk_dot(
                        r_p_off, tl.trans(w_q * tl.exp2(g_ref[None, :] - g_q)), DOT_PREC
                    )
                    v_q = tl.load(
                        v_base + (c_start + q_start + offs_i)[:, None] * stride_dt + offs_d[None, :],
                        mask=mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    o_p = o_p + _chunk_dot(A_pq, v_q, DOT_PREC)

            # 3. Diagonal causal sub-block q = p (vectorized BS-step column loop)
            for j_rel in range(j_limit):
                t_j = c_start + p_start + j_rel
                w_j = tl.load(w_base + t_j * stride_mt + offs_m, mask=mask_m, other=0.0).to(
                    tl.float32
                )
                g_j = tl.load(g_base + t_j * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                if READ_BEFORE_WRITE:
                    causal = offs_i > j_rel
                else:
                    causal = offs_i >= j_rel
                diff = tl.where(causal[:, None], g_read_p - g_j[None, :], -1e9)
                w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                a_col_j = tl.sum(r_p * w_j[None, :] * w_exp, axis=1)
                v_j = tl.load(v_base + t_j * stride_dt + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                o_p = o_p + a_col_j[:, None] * v_j[None, :]
        else:
            # General M > BM_O path
            # 1. Inter-chunk
            for m_start in range(0, M, BM_O):
                offs_m = m_start + tl.arange(0, BM_O)
                mask_m = offs_m < M
                mask_md = mask_m[:, None] & mask_d[None, :]
                r_p = tl.load(
                    r_base + (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                if READ_BEFORE_WRITE:
                    t_loc_read = p_start + offs_i - 1
                    mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                    g_read_p = tl.load(
                        g_base
                        + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M
                        + offs_m[None, :],
                        mask=mask_read,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    g_read_p = tl.load(
                        g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                h_c = tl.load(
                    h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                ).to(tl.float32)
                o_p = o_p + _chunk_dot(r_p * tl.exp2(g_read_p), h_c, DOT_PREC)

            # 2. Off-diagonal q = 0 .. p - 1
            if p > 0:
                g_shift: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
                for q in range(p):
                    q_start = q * BS
                    A_pq = tl.zeros([BS, BS], dtype=tl.float32)
                    for m_start in range(0, M, BM_O):
                        offs_m = m_start + tl.arange(0, BM_O)
                        mask_m = offs_m < M
                        g_ref = tl.load(
                            g_base + (c_start + p_start - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        r_p = tl.load(
                            r_base
                            + (c_start + p_start + offs_i)[:, None] * stride_mt
                            + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        g_read_p = tl.load(
                            g_base
                            + (c_start + p_start - g_shift + offs_i)[:, None] * M
                            + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        w_q = tl.load(
                            w_base
                            + (c_start + q_start + offs_i)[:, None] * stride_mt
                            + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        g_q = tl.load(
                            g_base + (c_start + q_start + offs_i)[:, None] * M + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        A_pq = A_pq + _chunk_dot(
                            r_p * tl.exp2(g_read_p - g_ref[None, :]),
                            tl.trans(w_q * tl.exp2(g_ref[None, :] - g_q)),
                            DOT_PREC,
                        )
                    v_q = tl.load(
                        v_base
                        + (c_start + q_start + offs_i)[:, None] * stride_dt
                        + offs_d[None, :],
                        mask=mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    o_p = o_p + _chunk_dot(A_pq, v_q, DOT_PREC)

            # 3. Diagonal causal sub-block q = p (accumulate a_col_j across m BEFORE * v_j)
            for j_rel in range(j_limit):
                t_j = c_start + p_start + j_rel
                a_col_j = tl.zeros([BS], dtype=tl.float32)
                if READ_BEFORE_WRITE:
                    causal = offs_i > j_rel
                else:
                    causal = offs_i >= j_rel
                for m_start in range(0, M, BM_O):
                    offs_m = m_start + tl.arange(0, BM_O)
                    mask_m = offs_m < M
                    r_p = tl.load(
                        r_base
                        + (c_start + p_start + offs_i)[:, None] * stride_mt
                        + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if READ_BEFORE_WRITE:
                        t_loc_read = p_start + offs_i - 1
                        mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                        g_read_p = tl.load(
                            g_base
                            + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M
                            + offs_m[None, :],
                            mask=mask_read,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        g_read_p = tl.load(
                            g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    w_j = tl.load(w_base + t_j * stride_mt + offs_m, mask=mask_m, other=0.0).to(
                        tl.float32
                    )
                    g_j = tl.load(g_base + t_j * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                    diff = tl.where(causal[:, None], g_read_p - g_j[None, :], -1e9)
                    w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                    a_col_j = a_col_j + tl.sum(r_p * w_j[None, :] * w_exp, axis=1)
                v_j = tl.load(v_base + t_j * stride_dt + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                o_p = o_p + a_col_j[:, None] * v_j[None, :]

        tl.store(
            y_base + (c_start + p_start + offs_i)[:, None] * stride_dt + offs_d[None, :],
            o_p,
            mask=mask_d[None, :],
        )

    @triton.jit
    def _chunk_bwd_dh_kernel(
        a_ptr,
        r_ptr,
        g_ptr,
        dy_ptr,
        grad_final_ptr,
        dh_ckpt_ptr,
        grad_init_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_INIT: tl.constexpr,
        HAS_GRAD_Y: tl.constexpr,
        HAS_GRAD_FINAL: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        CLAMP_MIN: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_H: tl.constexpr,
        BD_H: tl.constexpr,
    ):
        """Kernel 3 (Bwd-1): Recompute chunk-local g_c + reverse inter-chunk dH scan."""
        im = tl.program_id(0)
        id_ = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_m = im * BM_H + tl.arange(0, BM_H)
        offs_d = id_ * BD_H + tl.arange(0, BD_H)
        offs_t = tl.arange(0, BT)
        mask_m = offs_m < M
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]
        offs_md = offs_m[:, None] * D + offs_d[None, :]
        stride_md = M * D

        stride_mt = H * M
        stride_dt = H * D
        a_base = a_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        dh_ckpt_base = dh_ckpt_ptr + ((bh * NT) * M) * D
        grad_final_base = grad_final_ptr + (bh * M) * D
        grad_init_base = grad_init_ptr + (bh * M) * D

        is_first_row = (offs_t == 0)[:, None]
        is_last_row = (offs_t == (BT - 1))[:, None]

        if HAS_GRAD_FINAL:
            dh = tl.load(grad_final_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            dh = tl.zeros([BM_H, BD_H], dtype=tl.float32)

        for rev_c in range(NT):
            c = NT - 1 - rev_c
            tl.store(dh_ckpt_base + c * stride_md + offs_md, dh, mask=mask_md)
            t_off = c * BT
            offs_tm = (t_off + offs_t)[:, None] * stride_mt + offs_m[None, :]

            a_c = tl.load(a_base + offs_tm, mask=mask_m[None, :], other=1.0).to(tl.float32)
            if CLAMP_MIN:
                a_c = tl.minimum(tl.maximum(a_c, 1e-6), 1.0)
            log2_a = tl.log2(a_c)
            g_c = tl.cumsum(log2_a, axis=0)
            g_end = tl.sum(tl.where(is_last_row, g_c, 0.0), axis=0)

            if id_ == 0:
                tl.store(
                    g_base + (t_off + offs_t)[:, None] * M + offs_m[None, :],
                    g_c,
                    mask=mask_m[None, :],
                )

            dh = dh * tl.exp2(g_end)[:, None]

            if HAS_GRAD_Y:
                r_c = tl.load(r_base + offs_tm, mask=mask_m[None, :], other=0.0).to(tl.float32)
                if READ_BEFORE_WRITE:
                    g_read_c = tl.where(is_first_row, 0.0, tl.minimum(g_c - log2_a, 0.0))
                else:
                    g_read_c = g_c
                dy_c = tl.load(
                    dy_base + (t_off + offs_t)[:, None] * stride_dt + offs_d[None, :],
                    mask=mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)

                r_scaled = r_c * tl.exp2(g_read_c)
                dh = dh + _chunk_dot(tl.trans(r_scaled), dy_c, DOT_PREC)

        if HAS_INIT:
            tl.store(grad_init_base + offs_md, dh, mask=mask_md)

    @triton.jit
    def _chunk_bwd_dqkv_sram_kernel(
        w_ptr,
        r_ptr,
        v_ptr,
        g_ptr,
        h_ckpt_ptr,
        dh_ckpt_ptr,
        dy_ptr,
        dw_ptr,
        dr_ptr,
        dv_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        N_DV_TASKS: tl.constexpr,
        N_DR_TASKS: tl.constexpr,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
        SINGLE_M: tl.constexpr,
        SINGLE_D: tl.constexpr,
    ):
        """Kernel 4 (Bwd-2): Unified on-chip SRAM kernel for dv, dr, and dw.

        Grid ``(N_DV_TASKS + N_DR_TASKS + N_DW_TASKS, NT, B * H)`` (``12 * NT * B * H`` for
        ``M=64, D=64``) dispatches independent 16-row sub-block tasks for ``dv``, ``dr``,
        and ``dw`` concurrently on the same chunk ``(c, bh)`` so L2 cache is shared while
        keeping ``n_regs <= 128`` and ``0`` register spills, with ZERO HBM for ``A`` or ``dA``.
        """
        pid0 = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        num_sub: tl.constexpr = BT // BS
        g_shift: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
        i_start: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
        j_limit: tl.constexpr = (BS - 1) if READ_BEFORE_WRITE else BS

        offs_s = tl.arange(0, BS)
        c_start = c * BT

        stride_mt = H * M
        stride_dt = H * D
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        dw_base = dw_ptr + (b * T_pad * H + h_idx) * M
        dr_base = dr_ptr + (b * T_pad * H + h_idx) * M
        dv_base = dv_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D
        dh_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D

        if pid0 < N_DV_TASKS:
            # =================================================================
            # Task 0: dv_q = (w_q * exp2(g_end - g_q)) @ dH_{c+1} + A^T @ dy
            # =================================================================
            q = pid0 % num_sub
            id_ = pid0 // num_sub
            q_start = q * BS
            offs_d = id_ * BD + tl.arange(0, BD)
            mask_d = offs_d < D
            dv_q = tl.zeros([BS, BD], dtype=tl.float32)

            if SINGLE_M:
                offs_m = tl.arange(0, BM)
                mask_m = offs_m < M
                mask_md = mask_m[:, None] & mask_d[None, :]
                g_end = tl.load(
                    g_base + (c_start + BT - 1) * M + offs_m, mask=mask_m, other=0.0
                ).to(tl.float32)
                w_q = tl.load(
                    w_base + (c_start + q_start + offs_s)[:, None] * stride_mt + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                g_q = tl.load(
                    g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                dh_c = tl.load(
                    dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                ).to(tl.float32)
                dv_q = dv_q + _chunk_dot(w_q * tl.exp2(g_end[None, :] - g_q), dh_c, DOT_PREC)

                if HAS_GRAD_Y:
                    for i_rel in range(i_start, BS):
                        t_i = c_start + q_start + i_rel
                        r_i = tl.load(
                            r_base + t_i * stride_mt + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        g_read_i = tl.load(
                            g_base + (t_i - g_shift) * M + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        if READ_BEFORE_WRITE:
                            causal = i_rel > offs_s
                        else:
                            causal = i_rel >= offs_s
                        diff = tl.where(causal[:, None], g_read_i[None, :] - g_q, -1e9)
                        w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                        a_row_i = tl.sum(w_q * r_i[None, :] * w_exp, axis=1)
                        dy_i = tl.load(
                            dy_base + t_i * stride_dt + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        dv_q = dv_q + a_row_i[:, None] * dy_i[None, :]

                    if q < num_sub - 1:
                        g_ref = tl.load(
                            g_base + (c_start + q_start + BS - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        w_q_s_T = tl.trans(w_q * tl.exp2(g_ref[None, :] - g_q))
                        for p in range(q + 1, num_sub):
                            p_start = p * BS
                            r_p = tl.load(
                                r_base
                                + (c_start + p_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_read_p = tl.load(
                                g_base
                                + (c_start + p_start - g_shift + offs_s)[:, None] * M
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            A_pq = _chunk_dot(
                                r_p * tl.exp2(g_read_p - g_ref[None, :]), w_q_s_T, DOT_PREC
                            )
                            dy_p = tl.load(
                                dy_base
                                + (c_start + p_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            dv_q = dv_q + _chunk_dot(tl.trans(A_pq), dy_p, DOT_PREC)
            else:
                for m_start in range(0, M, BM):
                    offs_m = m_start + tl.arange(0, BM)
                    mask_m = offs_m < M
                    mask_md = mask_m[:, None] & mask_d[None, :]
                    g_end = tl.load(
                        g_base + (c_start + BT - 1) * M + offs_m, mask=mask_m, other=0.0
                    ).to(tl.float32)
                    w_q = tl.load(
                        w_base
                        + (c_start + q_start + offs_s)[:, None] * stride_mt
                        + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    g_q = tl.load(
                        g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dh_c = tl.load(
                        dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                    ).to(tl.float32)
                    dv_q = dv_q + _chunk_dot(w_q * tl.exp2(g_end[None, :] - g_q), dh_c, DOT_PREC)

                if HAS_GRAD_Y:
                    for i_rel in range(i_start, BS):
                        t_i = c_start + q_start + i_rel
                        a_row_i = tl.zeros([BS], dtype=tl.float32)
                        if READ_BEFORE_WRITE:
                            causal = i_rel > offs_s
                        else:
                            causal = i_rel >= offs_s
                        for m_start in range(0, M, BM):
                            offs_m = m_start + tl.arange(0, BM)
                            mask_m = offs_m < M
                            w_q = tl.load(
                                w_base
                                + (c_start + q_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_q = tl.load(
                                g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            r_i = tl.load(
                                r_base + t_i * stride_mt + offs_m, mask=mask_m, other=0.0
                            ).to(tl.float32)
                            g_read_i = tl.load(
                                g_base + (t_i - g_shift) * M + offs_m, mask=mask_m, other=0.0
                            ).to(tl.float32)
                            diff = tl.where(causal[:, None], g_read_i[None, :] - g_q, -1e9)
                            w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                            a_row_i = a_row_i + tl.sum(w_q * r_i[None, :] * w_exp, axis=1)
                        dy_i = tl.load(
                            dy_base + t_i * stride_dt + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        dv_q = dv_q + a_row_i[:, None] * dy_i[None, :]

                    if q < num_sub - 1:
                        for p in range(q + 1, num_sub):
                            p_start = p * BS
                            A_pq = tl.zeros([BS, BS], dtype=tl.float32)
                            for m_start in range(0, M, BM):
                                offs_m = m_start + tl.arange(0, BM)
                                mask_m = offs_m < M
                                g_ref = tl.load(
                                    g_base + (c_start + q_start + BS - 1) * M + offs_m,
                                    mask=mask_m,
                                    other=0.0,
                                ).to(tl.float32)
                                w_q = tl.load(
                                    w_base
                                    + (c_start + q_start + offs_s)[:, None] * stride_mt
                                    + offs_m[None, :],
                                    mask=mask_m[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                g_q = tl.load(
                                    g_base
                                    + (c_start + q_start + offs_s)[:, None] * M
                                    + offs_m[None, :],
                                    mask=mask_m[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                r_p = tl.load(
                                    r_base
                                    + (c_start + p_start + offs_s)[:, None] * stride_mt
                                    + offs_m[None, :],
                                    mask=mask_m[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                g_read_p = tl.load(
                                    g_base
                                    + (c_start + p_start - g_shift + offs_s)[:, None] * M
                                    + offs_m[None, :],
                                    mask=mask_m[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                A_pq = A_pq + _chunk_dot(
                                    r_p * tl.exp2(g_read_p - g_ref[None, :]),
                                    tl.trans(w_q * tl.exp2(g_ref[None, :] - g_q)),
                                    DOT_PREC,
                                )
                            dy_p = tl.load(
                                dy_base
                                + (c_start + p_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            dv_q = dv_q + _chunk_dot(tl.trans(A_pq), dy_p, DOT_PREC)

            tl.store(
                dv_base + (c_start + q_start + offs_s)[:, None] * stride_dt + offs_d[None, :],
                dv_q,
                mask=mask_d[None, :],
            )

        elif pid0 < N_DV_TASKS + N_DR_TASKS:
            # =================================================================
            # Task 1: dr_p = (dy_p @ H_c^T) * exp2(g_read_p) + intra dA_pq
            # =================================================================
            pid1 = pid0 - N_DV_TASKS
            p = pid1 % num_sub
            im = pid1 // num_sub
            p_start = p * BS
            offs_m = im * BM + tl.arange(0, BM)
            mask_m = offs_m < M

            if HAS_GRAD_Y:
                if READ_BEFORE_WRITE:
                    t_loc_read = p_start + offs_s - 1
                    mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                    g_read_p = tl.load(
                        g_base
                        + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M
                        + offs_m[None, :],
                        mask=mask_read,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    g_read_p = tl.load(
                        g_base + (c_start + p_start + offs_s)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)

                if SINGLE_D:
                    offs_d = tl.arange(0, BD)
                    mask_d = offs_d < D
                    mask_md = mask_m[:, None] & mask_d[None, :]
                    dy_p = tl.load(
                        dy_base + (c_start + p_start + offs_s)[:, None] * stride_dt + offs_d[None, :],
                        mask=mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    h_c = tl.load(
                        h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                    ).to(tl.float32)
                    dr_p = _chunk_dot(dy_p, tl.trans(h_c), DOT_PREC) * tl.exp2(g_read_p)

                    if p > 0:
                        g_ref = tl.load(
                            g_base + (c_start + p_start - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        acc_off = tl.zeros([BS, BM], dtype=tl.float32)
                        for q in range(p):
                            q_start = q * BS
                            v_q = tl.load(
                                v_base
                                + (c_start + q_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            dA_pq = _chunk_dot(dy_p, tl.trans(v_q), DOT_PREC)
                            w_q = tl.load(
                                w_base
                                + (c_start + q_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_q = tl.load(
                                g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc_off = acc_off + _chunk_dot(
                                dA_pq, w_q * tl.exp2(g_ref[None, :] - g_q), DOT_PREC
                            )
                        dr_p = dr_p + acc_off * tl.exp2(g_read_p - g_ref[None, :])

                    for j_rel in range(j_limit):
                        t_j = c_start + p_start + j_rel
                        v_j = tl.load(
                            v_base + t_j * stride_dt + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        p_col = tl.sum(dy_p * v_j[None, :], axis=1)
                        w_j = tl.load(
                            w_base + t_j * stride_mt + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        g_j = tl.load(g_base + t_j * M + offs_m, mask=mask_m, other=0.0).to(
                            tl.float32
                        )
                        if READ_BEFORE_WRITE:
                            causal = offs_s > j_rel
                        else:
                            causal = offs_s >= j_rel
                        diff = tl.where(causal[:, None], g_read_p - g_j[None, :], -1e9)
                        w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                        dr_p = dr_p + (p_col[:, None] * w_exp) * w_j[None, :]
                else:
                    dr_inter = tl.zeros([BS, BM], dtype=tl.float32)
                    for d_start in range(0, D, BD):
                        offs_d = d_start + tl.arange(0, BD)
                        mask_d = offs_d < D
                        mask_md = mask_m[:, None] & mask_d[None, :]
                        dy_p = tl.load(
                            dy_base
                            + (c_start + p_start + offs_s)[:, None] * stride_dt
                            + offs_d[None, :],
                            mask=mask_d[None, :],
                            other=0.0,
                        ).to(tl.float32)
                        h_c = tl.load(
                            h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                        ).to(tl.float32)
                        dr_inter = dr_inter + _chunk_dot(dy_p, tl.trans(h_c), DOT_PREC)
                    dr_p = dr_inter * tl.exp2(g_read_p)

                    if p > 0:
                        g_ref = tl.load(
                            g_base + (c_start + p_start - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        acc_off = tl.zeros([BS, BM], dtype=tl.float32)
                        for q in range(p):
                            q_start = q * BS
                            dA_pq = tl.zeros([BS, BS], dtype=tl.float32)
                            for d_start in range(0, D, BD):
                                offs_d = d_start + tl.arange(0, BD)
                                mask_d = offs_d < D
                                dy_p = tl.load(
                                    dy_base
                                    + (c_start + p_start + offs_s)[:, None] * stride_dt
                                    + offs_d[None, :],
                                    mask=mask_d[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                v_q = tl.load(
                                    v_base
                                    + (c_start + q_start + offs_s)[:, None] * stride_dt
                                    + offs_d[None, :],
                                    mask=mask_d[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                dA_pq = dA_pq + _chunk_dot(dy_p, tl.trans(v_q), DOT_PREC)
                            w_q = tl.load(
                                w_base
                                + (c_start + q_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_q = tl.load(
                                g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc_off = acc_off + _chunk_dot(
                                dA_pq, w_q * tl.exp2(g_ref[None, :] - g_q), DOT_PREC
                            )
                        dr_p = dr_p + acc_off * tl.exp2(g_read_p - g_ref[None, :])

                    for j_rel in range(j_limit):
                        t_j = c_start + p_start + j_rel
                        p_col = tl.zeros([BS], dtype=tl.float32)
                        for d_start in range(0, D, BD):
                            offs_d = d_start + tl.arange(0, BD)
                            mask_d = offs_d < D
                            dy_p = tl.load(
                                dy_base
                                + (c_start + p_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            v_j = tl.load(
                                v_base + t_j * stride_dt + offs_d, mask=mask_d, other=0.0
                            ).to(tl.float32)
                            p_col = p_col + tl.sum(dy_p * v_j[None, :], axis=1)
                        w_j = tl.load(
                            w_base + t_j * stride_mt + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        g_j = tl.load(g_base + t_j * M + offs_m, mask=mask_m, other=0.0).to(
                            tl.float32
                        )
                        if READ_BEFORE_WRITE:
                            causal = offs_s > j_rel
                        else:
                            causal = offs_s >= j_rel
                        diff = tl.where(causal[:, None], g_read_p - g_j[None, :], -1e9)
                        w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                        dr_p = dr_p + (p_col[:, None] * w_exp) * w_j[None, :]

                tl.store(
                    dr_base + (c_start + p_start + offs_s)[:, None] * stride_mt + offs_m[None, :],
                    dr_p,
                    mask=mask_m[None, :],
                )
            else:
                tl.store(
                    dr_base + (c_start + p_start + offs_s)[:, None] * stride_mt + offs_m[None, :],
                    tl.zeros([BS, BM], dtype=tl.float32),
                    mask=mask_m[None, :],
                )

        else:
            # =================================================================
            # Task 2: dw_q = (v_q @ dH_{c+1}^T) * exp2(g_end - g_q) + intra dA^T
            # =================================================================
            pid2 = pid0 - N_DV_TASKS - N_DR_TASKS
            q = pid2 % num_sub
            im = pid2 // num_sub
            q_start = q * BS
            offs_m = im * BM + tl.arange(0, BM)
            mask_m = offs_m < M

            g_end = tl.load(g_base + (c_start + BT - 1) * M + offs_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            g_q = tl.load(
                g_base + (c_start + q_start + offs_s)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)

            if SINGLE_D:
                offs_d = tl.arange(0, BD)
                mask_d = offs_d < D
                mask_md = mask_m[:, None] & mask_d[None, :]
                v_q = tl.load(
                    v_base + (c_start + q_start + offs_s)[:, None] * stride_dt + offs_d[None, :],
                    mask=mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)
                dh_c = tl.load(
                    dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                ).to(tl.float32)
                dw_q = _chunk_dot(v_q, tl.trans(dh_c), DOT_PREC) * tl.exp2(g_end[None, :] - g_q)

                if HAS_GRAD_Y:
                    if q < num_sub - 1:
                        g_ref = tl.load(
                            g_base + (c_start + q_start + BS - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        acc_off = tl.zeros([BS, BM], dtype=tl.float32)
                        for p in range(q + 1, num_sub):
                            p_start = p * BS
                            dy_p = tl.load(
                                dy_base
                                + (c_start + p_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            dA_pq = _chunk_dot(dy_p, tl.trans(v_q), DOT_PREC)
                            r_p = tl.load(
                                r_base
                                + (c_start + p_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_read_p = tl.load(
                                g_base
                                + (c_start + p_start - g_shift + offs_s)[:, None] * M
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc_off = acc_off + _chunk_dot(
                                tl.trans(dA_pq),
                                r_p * tl.exp2(g_read_p - g_ref[None, :]),
                                DOT_PREC,
                            )
                        dw_q = dw_q + acc_off * tl.exp2(g_ref[None, :] - g_q)

                    for i_rel in range(i_start, BS):
                        t_i = c_start + q_start + i_rel
                        dy_i = tl.load(
                            dy_base + t_i * stride_dt + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        q_col = tl.sum(v_q * dy_i[None, :], axis=1)
                        r_i = tl.load(
                            r_base + t_i * stride_mt + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        g_read_i = tl.load(
                            g_base + (t_i - g_shift) * M + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        if READ_BEFORE_WRITE:
                            causal = i_rel > offs_s
                        else:
                            causal = i_rel >= offs_s
                        diff = tl.where(causal[:, None], g_read_i[None, :] - g_q, -1e9)
                        exp_diff = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                        dw_q = dw_q + (q_col[:, None] * exp_diff) * r_i[None, :]
            else:
                dw_inter = tl.zeros([BS, BM], dtype=tl.float32)
                for d_start in range(0, D, BD):
                    offs_d = d_start + tl.arange(0, BD)
                    mask_d = offs_d < D
                    mask_md = mask_m[:, None] & mask_d[None, :]
                    v_q = tl.load(
                        v_base
                        + (c_start + q_start + offs_s)[:, None] * stride_dt
                        + offs_d[None, :],
                        mask=mask_d[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dh_c = tl.load(
                        dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
                    ).to(tl.float32)
                    dw_inter = dw_inter + _chunk_dot(v_q, tl.trans(dh_c), DOT_PREC)
                dw_q = dw_inter * tl.exp2(g_end[None, :] - g_q)

                if HAS_GRAD_Y:
                    if q < num_sub - 1:
                        g_ref = tl.load(
                            g_base + (c_start + q_start + BS - 1) * M + offs_m,
                            mask=mask_m,
                            other=0.0,
                        ).to(tl.float32)
                        acc_off = tl.zeros([BS, BM], dtype=tl.float32)
                        for p in range(q + 1, num_sub):
                            p_start = p * BS
                            dA_pq = tl.zeros([BS, BS], dtype=tl.float32)
                            for d_start in range(0, D, BD):
                                offs_d = d_start + tl.arange(0, BD)
                                mask_d = offs_d < D
                                dy_p = tl.load(
                                    dy_base
                                    + (c_start + p_start + offs_s)[:, None] * stride_dt
                                    + offs_d[None, :],
                                    mask=mask_d[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                v_q = tl.load(
                                    v_base
                                    + (c_start + q_start + offs_s)[:, None] * stride_dt
                                    + offs_d[None, :],
                                    mask=mask_d[None, :],
                                    other=0.0,
                                ).to(tl.float32)
                                dA_pq = dA_pq + _chunk_dot(dy_p, tl.trans(v_q), DOT_PREC)
                            r_p = tl.load(
                                r_base
                                + (c_start + p_start + offs_s)[:, None] * stride_mt
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            g_read_p = tl.load(
                                g_base
                                + (c_start + p_start - g_shift + offs_s)[:, None] * M
                                + offs_m[None, :],
                                mask=mask_m[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            acc_off = acc_off + _chunk_dot(
                                tl.trans(dA_pq),
                                r_p * tl.exp2(g_read_p - g_ref[None, :]),
                                DOT_PREC,
                            )
                        dw_q = dw_q + acc_off * tl.exp2(g_ref[None, :] - g_q)

                    for i_rel in range(i_start, BS):
                        t_i = c_start + q_start + i_rel
                        q_col = tl.zeros([BS], dtype=tl.float32)
                        for d_start in range(0, D, BD):
                            offs_d = d_start + tl.arange(0, BD)
                            mask_d = offs_d < D
                            v_q = tl.load(
                                v_base
                                + (c_start + q_start + offs_s)[:, None] * stride_dt
                                + offs_d[None, :],
                                mask=mask_d[None, :],
                                other=0.0,
                            ).to(tl.float32)
                            dy_i = tl.load(
                                dy_base + t_i * stride_dt + offs_d, mask=mask_d, other=0.0
                            ).to(tl.float32)
                            q_col = q_col + tl.sum(v_q * dy_i[None, :], axis=1)
                        r_i = tl.load(
                            r_base + t_i * stride_mt + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        g_read_i = tl.load(
                            g_base + (t_i - g_shift) * M + offs_m, mask=mask_m, other=0.0
                        ).to(tl.float32)
                        if READ_BEFORE_WRITE:
                            causal = i_rel > offs_s
                        else:
                            causal = i_rel >= offs_s
                        diff = tl.where(causal[:, None], g_read_i[None, :] - g_q, -1e9)
                        exp_diff = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                        dw_q = dw_q + (q_col[:, None] * exp_diff) * r_i[None, :]

            tl.store(
                dw_base + (c_start + q_start + offs_s)[:, None] * stride_mt + offs_m[None, :],
                dw_q,
                mask=mask_m[None, :],
            )

    @triton.jit
    def _chunk_bwd_da_kernel(
        a_ptr,
        w_ptr,
        r_ptr,
        dw_ptr,
        dr_ptr,
        h_ckpt_ptr,
        final_ptr,
        dh_ckpt_ptr,
        da_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        CLAMP_MIN: tl.constexpr,
        BT: tl.constexpr,
        BM_DA: tl.constexpr,
        BD_DA: tl.constexpr,
    ):
        """Kernel 5 (Bwd-3): Exact FP64 reverse accumulator for da (n_regs <= 50, 0 spills)."""
        im = tl.program_id(0)
        c = tl.program_id(1).to(tl.int64)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_m = im * BM_DA + tl.arange(0, BM_DA)
        mask_m = offs_m < M

        if c + 1 < NT:
            h_next_base = h_ckpt_ptr + ((bh * NT + c + 1) * M) * D
        else:
            h_next_base = final_ptr + (bh * M) * D
        dh_next_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D

        acc = tl.zeros([BM_DA], dtype=tl.float64)
        for d_start in range(0, D, BD_DA):
            offs_d = d_start + tl.arange(0, BD_DA)
            mask_d = offs_d < D
            mask_md = mask_m[:, None] & mask_d[None, :]
            offs_md = offs_m[:, None] * D + offs_d[None, :]
            h_tile = tl.load(h_next_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
            dh_tile = tl.load(dh_next_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
            acc = acc + tl.sum(h_tile * dh_tile, axis=1).to(tl.float64)

        stride_mt = H * M
        base = (b * T_pad * H + c * BT * H + h_idx) * M + offs_m
        for rev_s in range(BT):
            s = BT - 1 - rev_s
            off = base + s * stride_mt
            a_s = tl.load(a_ptr + off, mask=mask_m, other=1.0).to(tl.float32)
            if CLAMP_MIN:
                a_s = tl.maximum(a_s, 1e-6)
            w_s = tl.load(w_ptr + off, mask=mask_m, other=0.0).to(tl.float64)
            dw_s = tl.load(dw_ptr + off, mask=mask_m, other=0.0).to(tl.float64)
            if HAS_GRAD_Y:
                r_s = tl.load(r_ptr + off, mask=mask_m, other=0.0).to(tl.float64)
                dr_s = tl.load(dr_ptr + off, mask=mask_m, other=0.0).to(tl.float64)
                rdr = r_s * dr_s
            else:
                rdr = tl.zeros([BM_DA], dtype=tl.float64)

            if READ_BEFORE_WRITE:
                acc = acc - w_s * dw_s
                da_s = acc.to(tl.float32) / a_s
                acc = acc + rdr
            else:
                acc = acc + rdr - w_s * dw_s
                da_s = acc.to(tl.float32) / a_s

            tl.store(da_ptr + off, da_s, mask=mask_m)

    # =========================================================================
    # Module 1B: Volta (SM70) Zero-Transpose Scaled-FP16 HMMA Chunkwise Kernels
    # (100% deterministic, 0 spills, 0 atomics, 0 tl.trans on HMMA operands)
    # =========================================================================

    @triton.jit
    def _volta_scaled_dot_fp16(a, b):
        """Per-tile max-abs scaled FP16 HMMA dot with FP32 accumulation (subnormal- and overflow-safe)."""
        sa = tl.max(tl.abs(a))
        sb = tl.max(tl.abs(b))
        # Guard against FP32 subnormals (FLT_MIN ~= 1.175e-38): 1.0 / subnormal overflows to +inf
        # and turns any 0.0 entry (including masked padding) into 0.0 * inf = NaN.
        # Real upstream Inf/NaN still propagates as NaN (Inf >= 1e-36 -> 1/Inf=0 -> Inf*0=NaN;
        # NaN * inv_s = NaN).
        min_scale: tl.constexpr = 1.0e-36
        max_scale: tl.constexpr = 3.4e38
        ok_a = sa >= min_scale
        ok_b = sb >= min_scale
        inv_sa = tl.where(ok_a, 1.0 / tl.where(ok_a, sa, 1.0), 0.0)
        inv_sb = tl.where(ok_b, 1.0 / tl.where(ok_b, sb, 1.0), 0.0)
        a16 = (a * inv_sa).to(tl.float16)
        b16 = (b * inv_sb).to(tl.float16)
        out = tl.dot(a16, b16, out_dtype=tl.float32)
        scale = sa * sb
        return tl.where(scale < max_scale, out * scale, (out * sa) * sb)

    @triton.jit
    def _volta_chunk_A_kernel(
        w_ptr,
        r_ptr,
        g_ptr,
        A_ptr,
        T_pad,
        H,
        M,
        NT,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM: tl.constexpr,
    ):
        """Volta HMMA intra-chunk lower-triangular A_c builder (direct transposed loads, 0 tl.trans)."""
        p = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_i = tl.arange(0, BS)
        offs_j = tl.arange(0, BS)
        offs_m = tl.arange(0, BM)
        mask_m = offs_m < M

        stride_mt = H * M
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        A_base = A_ptr + ((bh * NT + c) * BT) * BT

        c_start = c * BT
        p_start = p * BS

        r_p = tl.load(
            r_base + (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        if READ_BEFORE_WRITE:
            t_loc_read = p_start + offs_i - 1
            mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
            g_read_p = tl.load(
                g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                mask=mask_read,
                other=0.0,
            ).to(tl.float32)
        else:
            g_read_p = tl.load(
                g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)

        num_sub: tl.constexpr = BT // BS
        if p > 0:
            g_ref = tl.load(
                g_base + (c_start + p_start - 1) * M + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            r_p_off = r_p * tl.exp2(g_read_p - g_ref[None, :])
            for q in range(0, num_sub):
                if q < p:
                    q_start = q * BS
                    w_q_T = tl.load(
                        w_base
                        + (c_start + q_start + offs_j)[None, :] * stride_mt
                        + offs_m[:, None],
                        mask=mask_m[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    g_q_T = tl.load(
                        g_base + (c_start + q_start + offs_j)[None, :] * M + offs_m[:, None],
                        mask=mask_m[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    w_q_s_T = w_q_T * tl.exp2(g_ref[:, None] - g_q_T)
                    A_pq = _volta_scaled_dot_fp16(r_p_off, w_q_s_T)
                    tl.store(
                        A_base + (p_start + offs_i)[:, None] * BT + (q_start + offs_j)[None, :],
                        A_pq,
                    )

        zeros16 = tl.zeros([BS, BS], dtype=tl.float32)
        for q in range(0, num_sub):
            if q >= p:
                q_start = q * BS
                tl.store(
                    A_base + (p_start + offs_i)[:, None] * BT + (q_start + offs_j)[None, :],
                    zeros16,
                )

        j_limit: tl.constexpr = (BS - 1) if READ_BEFORE_WRITE else BS
        for j_loc in range(j_limit):
            w_j = tl.load(
                w_base + (c_start + p_start + j_loc) * stride_mt + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            g_j = tl.load(
                g_base + (c_start + p_start + j_loc) * M + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            if READ_BEFORE_WRITE:
                causal_i = offs_i > j_loc
            else:
                causal_i = offs_i >= j_loc
            diff_g = tl.where(causal_i[:, None], g_read_p - g_j[None, :], -1.0e9)
            a_col = tl.where(causal_i, tl.sum(r_p * w_j[None, :] * tl.exp2(diff_g), axis=1), 0.0)
            tl.store(
                A_base + (p_start + offs_i) * BT + (p_start + j_loc),
                a_col,
                mask=causal_i,
            )

    @triton.jit
    def _volta_chunk_fwd_o_kernel(
        r_ptr,
        v_ptr,
        g_ptr,
        h_ckpt_ptr,
        A_ptr,
        y_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Volta HMMA chunk output: y_c = (r_c * exp2(g_read)) @ H_c + A_c @ V_c (zero tl.trans)."""
        c = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, BD)
        mask_m = offs_m < M
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        c_start = c * BT

        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        y_base = y_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D
        A_base = A_ptr + ((bh * NT + c) * BT) * BT

        r_c = tl.load(
            r_base + (c_start + offs_t)[:, None] * stride_mt + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        if READ_BEFORE_WRITE:
            t_loc_read = offs_t - 1
            mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
            g_read = tl.load(
                g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                mask=mask_read,
                other=0.0,
            ).to(tl.float32)
        else:
            g_read = tl.load(
                g_base + (c_start + offs_t)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
        h_c = tl.load(
            h_base + offs_m[:, None] * D + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        o = _volta_scaled_dot_fp16(r_c * tl.exp2(g_read), h_c)

        A_c = tl.load(A_base + offs_t[:, None] * BT + offs_t[None, :]).to(tl.float32)
        v_c = tl.load(
            v_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        o = o + _volta_scaled_dot_fp16(A_c, v_c)

        tl.store(
            y_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
            o,
            mask=mask_d[None, :],
        )

    @triton.jit
    def _volta_chunk_bwd_dA_dv_kernel(
        w_ptr,
        v_ptr,
        g_ptr,
        dh_ckpt_ptr,
        dy_ptr,
        A_ptr,
        dA_ptr,
        dv_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y: tl.constexpr,
        BT: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Volta HMMA backward dA_c and dV_c (direct transposed loads, zero tl.trans)."""
        c = tl.program_id(0)
        bh = tl.program_id(1).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, BD)
        mask_m = offs_m < M
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        c_start = c * BT

        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        dv_base = dv_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        dh_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D
        A_base = A_ptr + ((bh * NT + c) * BT) * BT
        dA_base = dA_ptr + ((bh * NT + c) * BT) * BT

        w_c = tl.load(
            w_base + (c_start + offs_t)[:, None] * stride_mt + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        g_c = tl.load(
            g_base + (c_start + offs_t)[:, None] * M + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        g_end = tl.load(
            g_base + (c_start + BT - 1) * M + offs_m,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        dh_c = tl.load(
            dh_base + offs_m[:, None] * D + offs_d[None, :],
            mask=mask_m[:, None] & mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        dv_c = _volta_scaled_dot_fp16(w_c * tl.exp2(g_end[None, :] - g_c), dh_c)

        if HAS_GRAD_Y:
            dy_c = tl.load(
                dy_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            v_c_T = tl.load(
                v_base + (c_start + offs_t)[None, :] * stride_dt + offs_d[:, None],
                mask=mask_d[:, None],
                other=0.0,
            ).to(tl.float32)
            dA_c = _volta_scaled_dot_fp16(dy_c, v_c_T)
            tl.store(dA_base + offs_t[:, None] * BT + offs_t[None, :], dA_c)

            A_c_T = tl.load(A_base + offs_t[None, :] * BT + offs_t[:, None]).to(tl.float32)
            dv_c = dv_c + _volta_scaled_dot_fp16(A_c_T, dy_c)

        tl.store(
            dv_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
            dv_c,
            mask=mask_d[None, :],
        )

    @triton.jit
    def _volta_chunk_bwd_dr_kernel(
        w_ptr,
        g_ptr,
        h_ckpt_ptr,
        dy_ptr,
        dA_ptr,
        dr_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Volta HMMA backward dR_p (direct transposed loads, zero tl.trans, 0 spills)."""
        p = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_i = tl.arange(0, BS)
        offs_j = tl.arange(0, BS)
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, BD)
        mask_m = offs_m < M
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        c_start = c * BT
        p_start = p * BS

        dr_base = dr_ptr + (b * T_pad * H + h_idx) * M
        if not HAS_GRAD_Y:
            tl.store(
                dr_base + (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
                tl.zeros([BS, BM], dtype=tl.float32),
                mask=mask_m[None, :],
            )
            return

        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D
        dA_base = dA_ptr + ((bh * NT + c) * BT) * BT
        num_sub: tl.constexpr = BT // BS
        j_limit: tl.constexpr = (BS - 1) if READ_BEFORE_WRITE else BS

        dy_p = tl.load(
            dy_base + (c_start + p_start + offs_i)[:, None] * stride_dt + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        h_c_T = tl.load(
            h_base + offs_m[None, :] * D + offs_d[:, None],
            mask=mask_m[None, :] & mask_d[:, None],
            other=0.0,
        ).to(tl.float32)
        if READ_BEFORE_WRITE:
            t_loc_read = p_start + offs_i - 1
            mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
            g_read_p = tl.load(
                g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                mask=mask_read,
                other=0.0,
            ).to(tl.float32)
        else:
            g_read_p = tl.load(
                g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
        dr_p = _volta_scaled_dot_fp16(dy_p, h_c_T) * tl.exp2(g_read_p)

        if p > 0:
            g_ref = tl.load(
                g_base + (c_start + p_start - 1) * M + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            dr_off = tl.zeros([BS, BM], dtype=tl.float32)
            for q in range(0, num_sub):
                if q < p:
                    q_start = q * BS
                    dA_pq = tl.load(
                        dA_base + (p_start + offs_i)[:, None] * BT + (q_start + offs_j)[None, :]
                    ).to(tl.float32)
                    w_q = tl.load(
                        w_base
                        + (c_start + q_start + offs_j)[:, None] * stride_mt
                        + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    g_q = tl.load(
                        g_base + (c_start + q_start + offs_j)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    dr_off = dr_off + _volta_scaled_dot_fp16(
                        dA_pq, w_q * tl.exp2(g_ref[None, :] - g_q)
                    )
            dr_p = dr_p + dr_off * tl.exp2(g_read_p - g_ref[None, :])

        dr_diag = tl.zeros([BS, BM], dtype=tl.float32)
        for j_loc in range(j_limit):
            dA_col = tl.load(dA_base + (p_start + offs_i) * BT + (p_start + j_loc)).to(tl.float32)
            w_j = tl.load(
                w_base + (c_start + p_start + j_loc) * stride_mt + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            g_j = tl.load(
                g_base + (c_start + p_start + j_loc) * M + offs_m,
                mask=mask_m,
                other=0.0,
            ).to(tl.float32)
            if READ_BEFORE_WRITE:
                causal_i = offs_i > j_loc
            else:
                causal_i = offs_i >= j_loc
            diff_g = tl.where(causal_i[:, None], g_read_p - g_j[None, :], -1.0e9)
            dr_diag = dr_diag + tl.where(
                causal_i[:, None], dA_col[:, None] * w_j[None, :] * tl.exp2(diff_g), 0.0
            )
        dr_p = dr_p + dr_diag

        tl.store(
            dr_base + (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :],
            dr_p,
            mask=mask_m[None, :],
        )

    @triton.jit
    def _volta_chunk_bwd_dw_kernel(
        r_ptr,
        v_ptr,
        g_ptr,
        dh_ckpt_ptr,
        dA_ptr,
        dw_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM: tl.constexpr,
        BD: tl.constexpr,
    ):
        """Volta HMMA backward dW_q (direct transposed loads, zero tl.trans, 0 spills)."""
        q = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_i = tl.arange(0, BS)
        offs_j = tl.arange(0, BS)
        offs_m = tl.arange(0, BM)
        offs_d = tl.arange(0, BD)
        mask_m = offs_m < M
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        c_start = c * BT
        q_start = q * BS

        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        dw_base = dw_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        dh_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D
        dA_base = dA_ptr + ((bh * NT + c) * BT) * BT
        num_sub: tl.constexpr = BT // BS

        v_q = tl.load(
            v_base + (c_start + q_start + offs_j)[:, None] * stride_dt + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        dh_c_T = tl.load(
            dh_base + offs_m[None, :] * D + offs_d[:, None],
            mask=mask_m[None, :] & mask_d[:, None],
            other=0.0,
        ).to(tl.float32)
        g_q = tl.load(
            g_base + (c_start + q_start + offs_j)[:, None] * M + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)
        g_end = tl.load(
            g_base + (c_start + BT - 1) * M + offs_m,
            mask=mask_m,
            other=0.0,
        ).to(tl.float32)
        dw_q = _volta_scaled_dot_fp16(v_q, dh_c_T) * tl.exp2(g_end[None, :] - g_q)

        if HAS_GRAD_Y:
            for p in range(1, num_sub):
                if p > q:
                    p_start = p * BS
                    dA_pq_T = tl.load(
                        dA_base + (p_start + offs_i)[None, :] * BT + (q_start + offs_j)[:, None]
                    ).to(tl.float32)
                    r_p = tl.load(
                        r_base
                        + (c_start + p_start + offs_i)[:, None] * stride_mt
                        + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    if READ_BEFORE_WRITE:
                        t_loc_read = p_start + offs_i - 1
                        mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                        g_read_p = tl.load(
                            g_base
                            + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M
                            + offs_m[None, :],
                            mask=mask_read,
                            other=0.0,
                        ).to(tl.float32)
                    else:
                        g_read_p = tl.load(
                            g_base + (c_start + p_start + offs_i)[:, None] * M + offs_m[None, :],
                            mask=mask_m[None, :],
                            other=0.0,
                        ).to(tl.float32)
                    g_ref = tl.load(
                        g_base + (c_start + p_start - 1) * M + offs_m,
                        mask=mask_m,
                        other=0.0,
                    ).to(tl.float32)
                    dw_part = _volta_scaled_dot_fp16(
                        dA_pq_T, r_p * tl.exp2(g_read_p - g_ref[None, :])
                    )
                    dw_q = dw_q + dw_part * tl.exp2(g_ref[None, :] - g_q)

            dw_diag = tl.zeros([BS, BM], dtype=tl.float32)
            i_start_d: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
            for i_loc in range(i_start_d, BS):
                dA_row = tl.load(dA_base + (q_start + i_loc) * BT + (q_start + offs_j)).to(
                    tl.float32
                )
                r_i = tl.load(
                    r_base + (c_start + q_start + i_loc) * stride_mt + offs_m,
                    mask=mask_m,
                    other=0.0,
                ).to(tl.float32)
                if READ_BEFORE_WRITE:
                    t_read_i = q_start + i_loc - 1
                    g_read_i = tl.load(
                        g_base + (c_start + t_read_i) * M + offs_m,
                        mask=mask_m,
                        other=0.0,
                    ).to(tl.float32)
                    causal_j = offs_j < i_loc
                else:
                    g_read_i = tl.load(
                        g_base + (c_start + q_start + i_loc) * M + offs_m,
                        mask=mask_m,
                        other=0.0,
                    ).to(tl.float32)
                    causal_j = offs_j <= i_loc
                diff_g = tl.where(causal_j[:, None], g_read_i[None, :] - g_q, -1.0e9)
                dw_diag = dw_diag + tl.where(
                    causal_j[:, None], dA_row[:, None] * r_i[None, :] * tl.exp2(diff_g), 0.0
                )
            dw_q = dw_q + dw_diag

        tl.store(
            dw_base + (c_start + q_start + offs_j)[:, None] * stride_mt + offs_m[None, :],
            dw_q,
            mask=mask_m[None, :],
        )

    # =========================================================================
    # Module 2: Fused Conv / Gate / Norm / Value-Residual Triton Kernels
    # (100% deterministic: ZERO tl.atomic_add anywhere!)
    # =========================================================================

    @triton.jit
    def _dual_causal_conv1d_fwd_kernel(
        u_ptr,
        wc_ptr,
        wr_ptr,
        past_ptr,
        out_w_ptr,
        out_r_ptr,
        T,
        C,
        K: tl.constexpr,
        HAS_PAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = it * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T
        mask_tc = mask_t[:, None] & mask_c[None, :]

        u_base = u_ptr + (b * T) * C
        out_w_base = out_w_ptr + (b * T) * C
        out_r_base = out_r_ptr + (b * T) * C
        if HAS_PAST:
            past_base = past_ptr + (b * C) * (K - 1)

        acc_w = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        acc_r = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)

        for k in tl.static_range(K):
            wc_k = tl.load(wc_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            wr_k = tl.load(wr_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            src_t = offs_t - (K - 1 - k)
            in_u = (src_t >= 0) & mask_t
            u_val = tl.load(
                u_base + tl.maximum(src_t, 0)[:, None] * C + offs_c[None, :],
                mask=in_u[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PAST:
                in_past = (src_t < 0) & mask_t
                past_idx = (K - 1) + src_t
                p_val = tl.load(
                    past_base + offs_c[None, :] * (K - 1) + tl.maximum(past_idx, 0)[:, None],
                    mask=in_past[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_val = tl.where(in_u[:, None], u_val, p_val)
            else:
                x_val = u_val
            acc_w = acc_w + x_val * wc_k[None, :]
            acc_r = acc_r + x_val * wr_k[None, :]

        offs_tc = offs_t[:, None] * C + offs_c[None, :]
        tl.store(out_w_base + offs_tc, acc_w, mask=mask_tc)
        tl.store(out_r_base + offs_tc, acc_r, mask=mask_tc)

    @triton.jit
    def _dual_causal_conv1d_bwd_kernel(
        u_ptr,
        wc_ptr,
        wr_ptr,
        past_ptr,
        dout_w_ptr,
        dout_r_ptr,
        du_ptr,
        part_dwc_ptr,
        part_dwr_ptr,
        T,
        C,
        NT_conv,
        K: tl.constexpr,
        HAS_PAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = it * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T
        mask_tc = mask_t[:, None] & mask_c[None, :]

        u_base = u_ptr + (b * T) * C
        dw_base = dout_w_ptr + (b * T) * C
        dr_base = dout_r_ptr + (b * T) * C
        du_base = du_ptr + (b * T) * C
        if HAS_PAST:
            past_base = past_ptr + (b * C) * (K - 1)

        # 1. du[b, s, c] = sum_k (dout_w[b, s + (K-1-k), c] * wc[c, k] + dout_r[...] * wr[c, k])
        du = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(K):
            wc_k = tl.load(wc_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            wr_k = tl.load(wr_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            t_dst = offs_t + (K - 1 - k)
            in_dst = (t_dst < T) & mask_t
            dst_offs = tl.minimum(t_dst, T - 1)[:, None] * C + offs_c[None, :]
            dw_dst = tl.load(dw_base + dst_offs, mask=in_dst[:, None] & mask_c[None, :], other=0.0).to(
                tl.float32
            )
            dr_dst = tl.load(dr_base + dst_offs, mask=in_dst[:, None] & mask_c[None, :], other=0.0).to(
                tl.float32
            )
            du = du + dw_dst * wc_k[None, :] + dr_dst * wr_k[None, :]

        offs_tc = offs_t[:, None] * C + offs_c[None, :]
        tl.store(du_base + offs_tc, du, mask=mask_tc)

        # 2. Deterministic per-block partial sums for dwc and dwr (reduced via .sum(dim=0))
        dw_cur = tl.load(dw_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)
        dr_cur = tl.load(dr_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)
        block_id = b * NT_conv + it
        part_base = (block_id * C + offs_c) * K

        for k in tl.static_range(K):
            src_t = offs_t - (K - 1 - k)
            in_u = (src_t >= 0) & mask_t
            u_val = tl.load(
                u_base + tl.maximum(src_t, 0)[:, None] * C + offs_c[None, :],
                mask=in_u[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PAST:
                in_past = (src_t < 0) & mask_t
                past_idx = (K - 1) + src_t
                p_val = tl.load(
                    past_base + offs_c[None, :] * (K - 1) + tl.maximum(past_idx, 0)[:, None],
                    mask=in_past[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_val = tl.where(in_u[:, None], u_val, p_val)
            else:
                x_val = u_val
            part_wc = tl.sum(dw_cur * x_val, axis=0)
            part_wr = tl.sum(dr_cur * x_val, axis=0)
            tl.store(part_dwc_ptr + part_base + k, part_wc, mask=mask_c)
            tl.store(part_dwr_ptr + part_base + k, part_wr, mask=mask_c)

    @triton.jit
    def _centered_l2_beta_fwd_kernel(
        wg_ptr,
        beta_log_ptr,
        out_ptr,
        mean_ptr,
        r_ptr,
        beta_ptr,
        N_rows,
        M,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_r = offs_r < N_rows
        mask_m = offs_m < M
        mask_rm = mask_r[:, None] & mask_m[None, :]

        offs_rm = offs_r[:, None] * M + offs_m[None, :]
        x = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        b_log = tl.load(beta_log_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

        mean = tl.sum(x, axis=1) / M
        c = tl.where(mask_m[None, :], x - mean[:, None], 0.0)
        r = tl.sqrt(tl.sum(c * c, axis=1))
        denom = tl.maximum(r, EPS)
        beta = tl.sigmoid(b_log)
        scale = beta / denom
        y = c * scale[:, None]

        tl.store(out_ptr + offs_rm, y, mask=mask_rm)
        tl.store(mean_ptr + offs_r, mean, mask=mask_r)
        tl.store(r_ptr + offs_r, r, mask=mask_r)
        tl.store(beta_ptr + offs_r, beta, mask=mask_r)

    @triton.jit
    def _centered_l2_beta_bwd_kernel(
        wg_ptr,
        mean_ptr,
        r_ptr,
        beta_ptr,
        dy_ptr,
        dwg_ptr,
        dbeta_log_ptr,
        N_rows,
        M,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_r = offs_r < N_rows
        mask_m = offs_m < M
        mask_rm = mask_r[:, None] & mask_m[None, :]

        offs_rm = offs_r[:, None] * M + offs_m[None, :]
        x = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        mean = tl.load(mean_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        r = tl.load(r_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        beta = tl.load(beta_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

        c = tl.where(mask_m[None, :], x - mean[:, None], 0.0)
        denom = tl.maximum(r, EPS)
        inv_denom = 1.0 / denom
        dot_dy_c = tl.sum(dy * c, axis=1)

        d_beta = dot_dy_c * inv_denom
        d_beta_log = d_beta * beta * (1.0 - beta)
        tl.store(dbeta_log_ptr + offs_r, d_beta_log, mask=mask_r)

        active = r > EPS
        proj = tl.where(active, dot_dy_c * (inv_denom * inv_denom), 0.0)
        dc = (beta * inv_denom)[:, None] * (dy - c * proj[:, None])
        dc = tl.where(mask_m[None, :], dc, 0.0)
        dc_mean = tl.sum(dc, axis=1) / M
        dx = dc - dc_mean[:, None]
        tl.store(dwg_ptr + offs_rm, dx, mask=mask_rm)

    @triton.jit
    def _read_decay_prep_fwd_kernel(
        rg_ptr,
        td_ptr,
        prior_ptr,
        rw_out_ptr,
        td_out_ptr,
        mean_ptr,
        r_ptr,
        N_rows,
        H,
        M,
        HAS_PRIOR: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_r = offs_r < N_rows
        mask_m = offs_m < M
        mask_rm = mask_r[:, None] & mask_m[None, :]

        offs_rm = offs_r[:, None] * M + offs_m[None, :]
        rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        td = tl.load(td_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)

        mean = tl.sum(rg, axis=1) / M
        c = tl.where(mask_m[None, :], rg - mean[:, None], 0.0)
        r = tl.sqrt(tl.sum(c * c, axis=1))
        inv_denom = 1.0 / tl.maximum(r, EPS)
        rw = c * inv_denom[:, None]

        if HAS_PRIOR:
            h_idx = offs_r % H
            prior = tl.load(
                prior_ptr + h_idx[:, None] * M + offs_m[None, :], mask=mask_rm, other=0.0
            ).to(tl.float32)
            td = td + prior
        a = tl.sigmoid(td)

        tl.store(rw_out_ptr + offs_rm, rw, mask=mask_rm)
        tl.store(td_out_ptr + offs_rm, a, mask=mask_rm)
        tl.store(mean_ptr + offs_r, mean, mask=mask_r)
        tl.store(r_ptr + offs_r, r, mask=mask_r)

    @triton.jit
    def _read_decay_prep_bwd_kernel(
        rg_ptr,
        mean_ptr,
        r_ptr,
        a_ptr,
        drw_ptr,
        da_ptr,
        drg_ptr,
        dtd_ptr,
        part_dprior_ptr,
        BT_total,
        H,
        M,
        HAS_PRIOR: tl.constexpr,
        HAS_DRW: tl.constexpr,
        HAS_DA: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Deterministic fused backward for read_weights + time_decay + prior partial sum."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        bt_base = ibt * BLOCK_BT

        if HAS_PRIOR:
            acc_dprior = tl.zeros([BLOCK_M], dtype=tl.float32)

        for k in range(0, BLOCK_BT, STEP_ROWS):
            offs_bt = bt_base + k + tl.arange(0, STEP_ROWS)
            mask_bt = offs_bt < BT_total
            mask_rm = mask_bt[:, None] & mask_m[None, :]
            rows = offs_bt * H + h
            offs_rm = rows[:, None] * M + offs_m[None, :]

            if HAS_DRW:
                rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                drw = tl.load(drw_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                mean = tl.load(mean_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
                r = tl.load(r_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

                c = tl.where(mask_m[None, :], rg - mean[:, None], 0.0)
                inv_denom = 1.0 / tl.maximum(r, EPS)
                dot_dy_c = tl.sum(drw * c, axis=1)
                active = r > EPS
                proj = tl.where(active, dot_dy_c * (inv_denom * inv_denom), 0.0)
                dc = inv_denom[:, None] * (drw - c * proj[:, None])
                dc = tl.where(mask_m[None, :], dc, 0.0)
                dc_mean = tl.sum(dc, axis=1) / M
                drg = dc - dc_mean[:, None]
                tl.store(drg_ptr + offs_rm, drg, mask=mask_rm)
            else:
                tl.store(
                    drg_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )

            if HAS_DA:
                a = tl.load(a_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                da = tl.load(da_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                d_td = da * a * (1.0 - a)
                tl.store(dtd_ptr + offs_rm, d_td, mask=mask_rm)
                if HAS_PRIOR:
                    acc_dprior = acc_dprior + tl.sum(
                        tl.where(mask_rm, d_td, 0.0), axis=0
                    )
            else:
                tl.store(
                    dtd_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )

        if HAS_PRIOR:
            tl.store(part_dprior_ptr + (ibt * H + h) * M + offs_m, acc_dprior, mask=mask_m)

    @triton.jit
    def _read_decay_erase_prep_fwd_kernel(
        rg_ptr,
        td_ptr,
        prior_ptr,
        wg_ptr,
        el_ptr,
        rw_out_ptr,
        td_out_ptr,
        mean_ptr,
        r_ptr,
        N_rows,
        H,
        M,
        HAS_PRIOR: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_r = offs_r < N_rows
        mask_m = offs_m < M
        mask_rm = mask_r[:, None] & mask_m[None, :]

        offs_rm = offs_r[:, None] * M + offs_m[None, :]

        # 1. Centered L2-normalized read weights
        rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        r_mean = tl.sum(rg, axis=1) / M
        r_c = tl.where(mask_m[None, :], rg - r_mean[:, None], 0.0)
        r_norm = tl.sqrt(tl.sum(r_c * r_c, axis=1))
        r_inv = 1.0 / tl.maximum(r_norm, EPS)
        rw = r_c * r_inv[:, None]

        tl.store(rw_out_ptr + offs_rm, rw, mask=mask_rm)
        tl.store(mean_ptr + offs_r, r_mean, mask=mask_r)
        tl.store(r_ptr + offs_r, r_norm, mask=mask_r)

        # 2. Pure-diagonal slot-selective erasure from centered write direction & erase logit
        wg = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        w_mean = tl.sum(wg, axis=1) / M
        w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
        w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
        w_inv = 1.0 / tl.maximum(w_norm, EPS)
        w_dir = w_c * w_inv[:, None]

        el = tl.load(el_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        alpha = tl.minimum(tl.maximum(el, 0.0), 2.0)
        e_raw = (alpha * M)[:, None] * (w_dir * w_dir)
        e = tl.minimum(e_raw, 10.0)

        # 3. Base decay * exp(-e), clamped to [1e-5, 1.0]
        td = tl.load(td_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        if HAS_PRIOR:
            h_idx = offs_r % H
            prior = tl.load(
                prior_ptr + h_idx[:, None] * M + offs_m[None, :], mask=mask_rm, other=0.0
            ).to(tl.float32)
            td = td + prior
        td_base = tl.sigmoid(td)
        td_raw = td_base * tl.exp(-e)
        a = tl.minimum(tl.maximum(td_raw, 1e-5), 1.0)
        tl.store(td_out_ptr + offs_rm, a, mask=mask_rm)

    @triton.jit
    def _read_decay_erase_prep_bwd_kernel(
        rg_ptr,
        mean_ptr,
        r_ptr,
        a_ptr,
        wg_ptr,
        el_ptr,
        drw_ptr,
        da_ptr,
        drg_ptr,
        dtd_ptr,
        dwg_ptr,
        del_ptr,
        part_dprior_ptr,
        BT_total,
        H,
        M,
        HAS_PRIOR: tl.constexpr,
        HAS_DRW: tl.constexpr,
        HAS_DA: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Deterministic fused backward for read_weights + decay + slot-selective erase + prior."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        bt_base = ibt * BLOCK_BT

        if HAS_PRIOR:
            acc_dprior = tl.zeros([BLOCK_M], dtype=tl.float32)

        for k in range(0, BLOCK_BT, STEP_ROWS):
            offs_bt = bt_base + k + tl.arange(0, STEP_ROWS)
            mask_bt = offs_bt < BT_total
            mask_rm = mask_bt[:, None] & mask_m[None, :]
            rows = offs_bt * H + h
            offs_rm = rows[:, None] * M + offs_m[None, :]

            if HAS_DRW:
                rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                drw = tl.load(drw_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                mean = tl.load(mean_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
                r = tl.load(r_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

                c = tl.where(mask_m[None, :], rg - mean[:, None], 0.0)
                inv_denom = 1.0 / tl.maximum(r, EPS)
                dot_dy_c = tl.sum(drw * c, axis=1)
                active = r > EPS
                proj = tl.where(active, dot_dy_c * (inv_denom * inv_denom), 0.0)
                dc = inv_denom[:, None] * (drw - c * proj[:, None])
                dc = tl.where(mask_m[None, :], dc, 0.0)
                dc_mean = tl.sum(dc, axis=1) / M
                drg = dc - dc_mean[:, None]
                tl.store(drg_ptr + offs_rm, drg, mask=mask_rm)
            else:
                tl.store(
                    drg_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )

            if HAS_DA:
                wg = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                el = tl.load(el_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
                a = tl.load(a_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                da = tl.load(da_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)

                w_mean = tl.sum(wg, axis=1) / M
                w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
                w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
                w_inv = 1.0 / tl.maximum(w_norm, EPS)
                w_dir = w_c * w_inv[:, None]

                alpha = tl.minimum(tl.maximum(el, 0.0), 2.0)
                w_dir_sq = w_dir * w_dir
                e_raw = (alpha * M)[:, None] * w_dir_sq
                e = tl.minimum(e_raw, 10.0)

                # Zero gradient on clamped td_raw <= 1e-5
                a_active = (a > 1e-5) & mask_rm
                d_td_raw = tl.where(a_active, da, 0.0)

                # Base decay & prior gradient: d_td = d_td_raw * a * (1 - td_base)
                td_base = tl.minimum(a * tl.exp(e), 1.0)
                d_td = d_td_raw * a * (1.0 - td_base)
                tl.store(dtd_ptr + offs_rm, d_td, mask=mask_rm)
                if HAS_PRIOR:
                    acc_dprior = acc_dprior + tl.sum(
                        tl.where(mask_rm, d_td, 0.0), axis=0
                    )

                # Erase exponent gradient: zero when e_raw >= 10.0
                e_active = (e_raw < 10.0) & mask_rm
                d_e_raw = tl.where(e_active, -d_td_raw * a, 0.0)

                # Erase logit gradient: zero when el <= 0.0 or el >= 2.0
                el_active = (el > 0.0) & (el < 2.0)
                d_alpha = tl.sum(d_e_raw * w_dir_sq, axis=1) * M
                d_el = tl.where(el_active, d_alpha, 0.0)
                tl.store(del_ptr + rows, d_el, mask=mask_bt)

                # Write logits gradient through centered L2 normalization (both active & clamped branches)
                d_w_dir = d_e_raw * (2.0 * alpha * M)[:, None] * w_dir
                dot_dw_wc = tl.sum(d_w_dir * w_c, axis=1)
                w_active = w_norm > EPS
                w_proj = tl.where(w_active, dot_dw_wc * (w_inv * w_inv), 0.0)
                d_wc = w_inv[:, None] * (d_w_dir - w_c * w_proj[:, None])
                d_wc = tl.where(mask_m[None, :], d_wc, 0.0)
                d_wc_mean = tl.sum(d_wc, axis=1) / M
                d_wg = d_wc - d_wc_mean[:, None]
                tl.store(dwg_ptr + offs_rm, d_wg, mask=mask_rm)
            else:
                tl.store(
                    dtd_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )
                tl.store(
                    dwg_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )
                tl.store(
                    del_ptr + rows,
                    tl.zeros([STEP_ROWS], dtype=tl.float32),
                    mask=mask_bt,
                )

        if HAS_PRIOR:
            tl.store(part_dprior_ptr + (ibt * H + h) * M + offs_m, acc_dprior, mask=mask_m)

    @triton.jit
    def _value_residual_fwd_kernel(
        ctx_ptr,
        vf_ptr,
        vg_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        c = tl.load(ctx_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vf = tl.load(vf_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vg = tl.load(vg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(vg)
        out = c + (vf - c) * g
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _value_residual_bwd_kernel(
        ctx_ptr,
        vf_ptr,
        vg_ptr,
        dout_ptr,
        dctx_ptr,
        dvf_ptr,
        dvg_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        c = tl.load(ctx_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vf = tl.load(vf_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        vg = tl.load(vg_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(vg)
        tl.store(dctx_ptr + offs, dy * (1.0 - g), mask=mask)
        tl.store(dvf_ptr + offs, dy * g, mask=mask)
        tl.store(dvg_ptr + offs, dy * (vf - c) * g * (1.0 - g), mask=mask)

    @triton.jit
    def _soft_rmsnorm_outgate_fwd_kernel(
        states_ptr,
        w_ptr,
        og_ptr,
        out_ptr,
        rstd_ptr,
        N_rows,
        D,
        eps,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < N_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]

        offs_rd = offs_r[:, None] * D + offs_d[None, :]
        s = tl.load(states_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        og = tl.load(og_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)

        mean_sq = tl.sum(s * s, axis=1) / D
        rstd = tl.rsqrt(mean_sq + eps)
        normed = (s * rstd[:, None]) * w[None, :]
        out = normed * tl.sigmoid(og)

        tl.store(out_ptr + offs_rd, out, mask=mask_rd)
        tl.store(rstd_ptr + offs_r, rstd, mask=mask_r)

    @triton.jit
    def _soft_rmsnorm_outgate_bwd_kernel(
        states_ptr,
        w_ptr,
        og_ptr,
        rstd_ptr,
        dout_ptr,
        dstates_ptr,
        dog_ptr,
        part_dw_ptr,
        N_rows,
        D,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic fused backward for soft RMSNorm + output gate (NO atomic_add)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row_base = pid * ROWS_PER_BLOCK
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < N_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            s = tl.load(states_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            og = tl.load(og_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            dy = tl.load(dout_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

            x_hat = s * rstd[:, None]
            normed = x_hat * w[None, :]
            g = tl.sigmoid(og)

            d_og = dy * normed * g * (1.0 - g)
            d_normed = dy * g
            acc_dw = acc_dw + tl.sum(tl.where(mask_rd, d_normed * x_hat, 0.0), axis=0)

            d_x_hat = d_normed * w[None, :]
            c_row = tl.sum(d_x_hat * x_hat, axis=1) / D
            d_s = rstd[:, None] * (d_x_hat - x_hat * c_row[:, None])

            tl.store(dstates_ptr + offs_rd, d_s, mask=mask_rd)
            tl.store(dog_ptr + offs_rd, d_og, mask=mask_rd)

        tl.store(part_dw_ptr + pid * D + offs_d, acc_dw, mask=mask_d)

    # =========================================================================
    # Module 3: Iris-1C-v5 Fused Triton Kernels (Zero-Spill, Zero-atomic_add)
    # =========================================================================

    @triton.jit
    def _read_write_decay_h47_coupled_prep_fwd_kernel(
        rg_ptr,
        wg_ptr,
        td_ptr,
        prior_ptr,
        bl_ptr,
        el_ptr,
        rep_s_ptr,
        rb_ptr,
        wb_ptr,
        rw_out_ptr,
        w_out_ptr,
        td_out_ptr,
        r_mean_ptr,
        r_norm_ptr,
        BT_total,
        H,
        M,
        HALF_H: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        HAS_R_BIAS: tl.constexpr,
        HAS_W_BIAS: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Single-pass fused forward for centered L2 read/write + head-split erase + H4..7 coupled replenish."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_bt = ibt * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_bt = offs_bt < BT_total
        mask_m = offs_m < M
        mask_rm = mask_bt[:, None] & mask_m[None, :]

        rows = offs_bt * H + h
        offs_rm = rows[:, None] * M + offs_m[None, :]

        # 1. Centered L2-normalized read weights (+ optional r_bias)
        rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        if HAS_R_BIAS:
            rb = tl.load(rb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            rg = rg + rb[None, :]
        r_mean = tl.sum(tl.where(mask_m[None, :], rg, 0.0), axis=1) / M
        r_c = tl.where(mask_m[None, :], rg - r_mean[:, None], 0.0)
        r_norm = tl.sqrt(tl.sum(r_c * r_c, axis=1))
        r_inv = 1.0 / tl.maximum(r_norm, EPS)
        rw = r_c * r_inv[:, None]

        tl.store(rw_out_ptr + offs_rm, rw, mask=mask_rm)
        tl.store(r_mean_ptr + rows, r_mean, mask=mask_bt)
        tl.store(r_norm_ptr + rows, r_norm, mask=mask_bt)

        # 2. Centered L2-normalized write direction (+ optional w_bias)
        wg = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        if HAS_W_BIAS:
            wb = tl.load(wb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            wg = wg + wb[None, :]
        w_mean = tl.sum(tl.where(mask_m[None, :], wg, 0.0), axis=1) / M
        w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
        w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
        w_inv = 1.0 / tl.maximum(w_norm, EPS)
        w_dir = w_c * w_inv[:, None]
        w_dir_sq = w_dir * w_dir

        # 3. Head-split slot erasure & H4..7 erase-coupled write replenishment
        bl = tl.load(bl_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
        beta = tl.sigmoid(bl)
        el = tl.load(el_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

        is_long = h >= HALF_H
        if is_long:
            alpha = tl.minimum(tl.maximum(el, 0.0), 2.5)
            sp = tl.maximum(w_dir_sq * M - 1.5, 0.0)
            e = tl.minimum(alpha[:, None] * sp, 10.0)
            keep = tl.exp(-e)
            rep_s = tl.load(rep_s_ptr + (h - HALF_H)).to(tl.float32)
            rep = tl.sigmoid(rep_s) * (1.0 - keep)
            w_out = (beta[:, None] + rep) * w_dir
        else:
            alpha = tl.minimum(tl.maximum(el, 0.0), 2.0)
            e = tl.minimum((alpha * M)[:, None] * w_dir_sq, 10.0)
            keep = tl.exp(-e)
            w_out = beta[:, None] * w_dir

        tl.store(w_out_ptr + offs_rm, w_out, mask=mask_rm)

        # 4. Base decay * keep, clamped to [1e-5, 1.0]
        td = tl.load(td_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
        if HAS_PRIOR:
            prior = tl.load(prior_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            td = td + prior[None, :]
        td_base = tl.sigmoid(td)
        a = tl.minimum(tl.maximum(td_base * keep, 1e-5), 1.0)
        tl.store(td_out_ptr + offs_rm, a, mask=mask_rm)

    @triton.jit
    def _read_write_decay_h47_coupled_prep_bwd_kernel(
        rg_ptr,
        r_mean_ptr,
        r_norm_ptr,
        wg_ptr,
        a_ptr,
        bl_ptr,
        el_ptr,
        rep_s_ptr,
        rb_ptr,
        wb_ptr,
        drw_ptr,
        dw_ptr,
        da_ptr,
        drg_ptr,
        dwg_ptr,
        dtd_ptr,
        dbl_ptr,
        del_ptr,
        part_dprior_ptr,
        part_drep_ptr,
        part_drbias_ptr,
        part_dwbias_ptr,
        BT_total,
        H,
        M,
        HALF_H: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        HAS_R_BIAS: tl.constexpr,
        HAS_W_BIAS: tl.constexpr,
        HAS_DRW: tl.constexpr,
        HAS_DW: tl.constexpr,
        HAS_DA: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        """Deterministic zero-spill backward for fused read/write/decay/H4..7-coupled-erase prep."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        bt_base = ibt * BLOCK_BT
        is_long = h >= HALF_H

        if HAS_R_BIAS:
            rb = tl.load(rb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            acc_drbias = tl.zeros([BLOCK_M], dtype=tl.float32)
        if HAS_W_BIAS:
            wb = tl.load(wb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            acc_dwbias = tl.zeros([BLOCK_M], dtype=tl.float32)
        if HAS_PRIOR:
            acc_dprior = tl.zeros([BLOCK_M], dtype=tl.float32)

        rep_s = tl.load(
            rep_s_ptr + tl.maximum(h - HALF_H, 0), mask=is_long, other=0.0
        ).to(tl.float32)
        rep_sig = tl.sigmoid(rep_s)
        acc_drep_m = tl.zeros([BLOCK_M], dtype=tl.float32)

        for k in range(0, BLOCK_BT, STEP_ROWS):
            offs_bt = bt_base + k + tl.arange(0, STEP_ROWS)
            mask_bt = offs_bt < BT_total
            mask_rm = mask_bt[:, None] & mask_m[None, :]
            rows = offs_bt * H + h
            offs_rm = rows[:, None] * M + offs_m[None, :]

            # 1. Read logits (+ r_bias) gradient
            if HAS_DRW:
                rg = tl.load(rg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                if HAS_R_BIAS:
                    rg = rg + rb[None, :]
                drw = tl.load(drw_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                r_mean = tl.load(r_mean_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
                r_norm = tl.load(r_norm_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

                r_c = tl.where(mask_m[None, :], rg - r_mean[:, None], 0.0)
                r_inv = 1.0 / tl.maximum(r_norm, EPS)
                dot_drw_rc = tl.sum(drw * r_c, axis=1)
                r_proj = tl.where(r_norm > EPS, dot_drw_rc * (r_inv * r_inv), 0.0)
                d_rc = r_inv[:, None] * (drw - r_c * r_proj[:, None])
                d_rc = tl.where(mask_m[None, :], d_rc, 0.0)
                d_rc_mean = tl.sum(d_rc, axis=1) / M
                drg = d_rc - d_rc_mean[:, None]
                tl.store(drg_ptr + offs_rm, drg, mask=mask_rm)
                if HAS_R_BIAS:
                    acc_drbias = acc_drbias + tl.sum(tl.where(mask_rm, drg, 0.0), axis=0)
            else:
                tl.store(
                    drg_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )

            # 2. Coupled write/decay/erase/replenish gradients
            if HAS_DA or HAS_DW:
                wg = tl.load(wg_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                if HAS_W_BIAS:
                    wg = wg + wb[None, :]
                w_mean = tl.sum(tl.where(mask_m[None, :], wg, 0.0), axis=1) / M
                w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
                w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
                w_inv = 1.0 / tl.maximum(w_norm, EPS)
                w_dir = w_c * w_inv[:, None]
                w_dir_sq = w_dir * w_dir

                bl = tl.load(bl_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
                beta = tl.sigmoid(bl)
                el = tl.load(el_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

                if is_long:
                    alpha = tl.minimum(tl.maximum(el, 0.0), 2.5)
                    sp = tl.maximum(w_dir_sq * M - 1.5, 0.0)
                    e_raw = alpha[:, None] * sp
                else:
                    alpha = tl.minimum(tl.maximum(el, 0.0), 2.0)
                    e_raw = (alpha * M)[:, None] * w_dir_sq
                e = tl.minimum(e_raw, 10.0)
                keep = tl.exp(-e)

                d_e_slot = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)
                d_w_dir = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)

                if HAS_DA:
                    a = tl.load(a_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                    da = tl.load(da_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                    a_active = (a > 1e-5) & mask_rm
                    d_td_raw = tl.where(a_active, da, 0.0)
                    td_base = tl.minimum(a * tl.exp(e), 1.0)
                    d_td = d_td_raw * a * (1.0 - td_base)
                    tl.store(dtd_ptr + offs_rm, d_td, mask=mask_rm)
                    if HAS_PRIOR:
                        acc_dprior = acc_dprior + tl.sum(
                            tl.where(mask_rm, d_td, 0.0), axis=0
                        )
                    d_e_slot = d_e_slot - d_td_raw * a
                else:
                    tl.store(
                        dtd_ptr + offs_rm,
                        tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                        mask=mask_rm,
                    )

                if HAS_DW:
                    dw = tl.load(dw_ptr + offs_rm, mask=mask_rm, other=0.0).to(tl.float32)
                    dw_dot_wdir = dw * w_dir
                    d_beta = tl.sum(tl.where(mask_rm, dw_dot_wdir, 0.0), axis=1)
                    d_bl = d_beta * beta * (1.0 - beta)
                    tl.store(dbl_ptr + rows, d_bl, mask=mask_bt)
                    if is_long:
                        one_minus_keep = 1.0 - keep
                        rep = rep_sig * one_minus_keep
                        d_w_dir = d_w_dir + dw * (beta[:, None] + rep)
                        d_e_slot = d_e_slot + dw_dot_wdir * (rep_sig * keep)
                        acc_drep_m = acc_drep_m + tl.sum(
                            tl.where(mask_rm, dw_dot_wdir * one_minus_keep, 0.0), axis=0
                        )
                    else:
                        d_w_dir = d_w_dir + dw * beta[:, None]
                else:
                    tl.store(
                        dbl_ptr + rows,
                        tl.zeros([STEP_ROWS], dtype=tl.float32),
                        mask=mask_bt,
                    )

                e_active = (e_raw < 10.0) & mask_rm
                d_e_raw = tl.where(e_active, d_e_slot, 0.0)
                if is_long:
                    sp_active = (w_dir_sq * M > 1.5) & mask_rm
                    sp_bwd = tl.maximum(w_dir_sq * M - 1.5, 0.0)
                    d_alpha = tl.sum(d_e_raw * sp_bwd, axis=1)
                    d_el = tl.where((el > 0.0) & (el < 2.5), d_alpha, 0.0)
                    d_w_dir = d_w_dir + tl.where(
                        sp_active, d_e_raw * (2.0 * alpha * M)[:, None] * w_dir, 0.0
                    )
                else:
                    d_alpha = tl.sum(d_e_raw * w_dir_sq, axis=1) * M
                    d_el = tl.where((el > 0.0) & (el < 2.0), d_alpha, 0.0)
                    d_w_dir = d_w_dir + d_e_raw * (2.0 * alpha * M)[:, None] * w_dir
                tl.store(del_ptr + rows, d_el, mask=mask_bt)

                dot_dw_wc = tl.sum(d_w_dir * w_c, axis=1)
                w_proj = tl.where(w_norm > EPS, dot_dw_wc * (w_inv * w_inv), 0.0)
                d_wc = w_inv[:, None] * (d_w_dir - w_c * w_proj[:, None])
                d_wc = tl.where(mask_m[None, :], d_wc, 0.0)
                d_wc_mean = tl.sum(d_wc, axis=1) / M
                d_wg = d_wc - d_wc_mean[:, None]
                tl.store(dwg_ptr + offs_rm, d_wg, mask=mask_rm)
                if HAS_W_BIAS:
                    acc_dwbias = acc_dwbias + tl.sum(tl.where(mask_rm, d_wg, 0.0), axis=0)
            else:
                tl.store(
                    dtd_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )
                tl.store(
                    dbl_ptr + rows,
                    tl.zeros([STEP_ROWS], dtype=tl.float32),
                    mask=mask_bt,
                )
                tl.store(
                    del_ptr + rows,
                    tl.zeros([STEP_ROWS], dtype=tl.float32),
                    mask=mask_bt,
                )
                tl.store(
                    dwg_ptr + offs_rm,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )

        if HAS_PRIOR:
            tl.store(part_dprior_ptr + (ibt * H + h) * M + offs_m, acc_dprior, mask=mask_m)
        if HAS_R_BIAS:
            tl.store(part_drbias_ptr + (ibt * H + h) * M + offs_m, acc_drbias, mask=mask_m)
        if HAS_W_BIAS:
            tl.store(part_dwbias_ptr + (ibt * H + h) * M + offs_m, acc_dwbias, mask=mask_m)
        if is_long:
            d_rep_val = tl.sum(tl.where(mask_m, acc_drep_m, 0.0), axis=0) * rep_sig * (1.0 - rep_sig)
            tl.store(part_drep_ptr + ibt * HALF_H + (h - HALF_H), d_rep_val)

    @triton.jit
    def _soft_rmsnorm_with_energy_fwd_kernel(
        states_ptr,
        w_ptr,
        norm_out_ptr,
        e_out_ptr,
        rstd_ptr,
        rmse_ptr,
        N_rows,
        D,
        eps,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-read Soft-RMSNorm + log1p(rms) state energy kernel."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < N_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]

        offs_rd = offs_r[:, None] * D + offs_d[None, :]
        s = tl.load(states_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        mean_sq = tl.sum(s * s, axis=1) / D
        rstd = tl.rsqrt(mean_sq + eps)
        normed = (s * rstd[:, None]) * w[None, :]
        rms_e = tl.sqrt(mean_sq + 1e-6)
        e_hit = tl.log(1.0 + rms_e)

        tl.store(norm_out_ptr + offs_rd, normed, mask=mask_rd)
        tl.store(e_out_ptr + offs_r, e_hit, mask=mask_r)
        tl.store(rstd_ptr + offs_r, rstd, mask=mask_r)
        tl.store(rmse_ptr + offs_r, rms_e, mask=mask_r)

    @triton.jit
    def _soft_rmsnorm_with_energy_bwd_kernel(
        states_ptr,
        w_ptr,
        rstd_ptr,
        rmse_ptr,
        dnorm_ptr,
        de_ptr,
        dstates_ptr,
        part_dw_ptr,
        N_rows,
        D,
        HAS_DNORM: tl.constexpr,
        HAS_DE: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic fused backward for Soft-RMSNorm + log1p(rms) energy (NO atomic_add)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        row_base = pid * ROWS_PER_BLOCK
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < N_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            s = tl.load(states_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

            if HAS_DNORM:
                d_norm = tl.load(dnorm_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
                x_hat = s * rstd[:, None]
                acc_dw = acc_dw + tl.sum(tl.where(mask_rd, d_norm * x_hat, 0.0), axis=0)
                d_x_hat = d_norm * w[None, :]
                c_row = tl.sum(d_x_hat * x_hat, axis=1) / D
                d_s = rstd[:, None] * (d_x_hat - x_hat * c_row[:, None])
            else:
                d_s = tl.zeros([STEP_ROWS, BLOCK_D], dtype=tl.float32)

            if HAS_DE:
                d_e = tl.load(de_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
                rms_e = tl.load(rmse_ptr + offs_r, mask=mask_r, other=1.0).to(tl.float32)
                e_scale = d_e / (D * rms_e * (1.0 + rms_e))
                d_s = d_s + e_scale[:, None] * s

            tl.store(dstates_ptr + offs_rd, d_s, mask=mask_rd)

        tl.store(part_dw_ptr + pid * D + offs_d, acc_dw, mask=mask_d)

    @triton.jit
    def _sigmoid_mul_fwd_kernel(
        og_ptr,
        x_ptr,
        out_ptr,
        scale_ptr,
        n_elements,
        HAS_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        og = tl.load(og_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = tl.sigmoid(og) * x
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            out = out * s
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _sigmoid_mul_bwd_kernel(
        og_ptr,
        x_ptr,
        dout_ptr,
        dog_ptr,
        dx_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        og = tl.load(og_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(og)
        tl.store(dx_ptr + offs, dy * g, mask=mask)
        tl.store(dog_ptr + offs, dy * x * g * (1.0 - g), mask=mask)

    @triton.jit
    def _quad_causal_conv1d_fwd_kernel(
        u_ptr,
        wc4_ptr,
        wr4_ptr,
        wc2_ptr,
        wr2_ptr,
        past_ptr,
        wh_pair_ptr,
        rh_pair_ptr,
        B,
        T,
        C,
        K: tl.constexpr,
        HAS_PAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Single-read fused band-split causal conv1d (K4 + K2 write/read) -> (2, B, T, C)."""
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = it * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T
        mask_tc = mask_t[:, None] & mask_c[None, :]

        u_base = u_ptr + (b * T) * C
        btc_stride = (tl.cast(B, tl.int64) * T) * C
        out_off = (b * T) * C + offs_t[:, None] * C + offs_c[None, :]
        if HAS_PAST:
            past_base = past_ptr + (b * C) * (K - 1)

        acc_wc4 = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        acc_wr4 = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        acc_wc2 = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        acc_wr2 = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)

        for k in tl.static_range(K):
            src_t = offs_t - (K - 1 - k)
            in_u = (src_t >= 0) & mask_t
            u_val = tl.load(
                u_base + tl.maximum(src_t, 0)[:, None] * C + offs_c[None, :],
                mask=in_u[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PAST:
                in_past = (src_t < 0) & mask_t
                past_idx = (K - 1) + src_t
                p_val = tl.load(
                    past_base + offs_c[None, :] * (K - 1) + tl.maximum(past_idx, 0)[:, None],
                    mask=in_past[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_val = tl.where(in_u[:, None], u_val, p_val)
            else:
                x_val = u_val

            wc4_k = tl.load(wc4_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            wr4_k = tl.load(wr4_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            acc_wc4 = acc_wc4 + x_val * wc4_k[None, :]
            acc_wr4 = acc_wr4 + x_val * wr4_k[None, :]

            if k >= K - 2:
                k2 = k - (K - 2)
                wc2_k = tl.load(wc2_ptr + offs_c * 2 + k2, mask=mask_c, other=0.0).to(tl.float32)
                wr2_k = tl.load(wr2_ptr + offs_c * 2 + k2, mask=mask_c, other=0.0).to(tl.float32)
                acc_wc2 = acc_wc2 + x_val * wc2_k[None, :]
                acc_wr2 = acc_wr2 + x_val * wr2_k[None, :]

        tl.store(wh_pair_ptr + out_off, acc_wc4, mask=mask_tc)
        tl.store(wh_pair_ptr + btc_stride + out_off, acc_wc2, mask=mask_tc)
        tl.store(rh_pair_ptr + out_off, acc_wr4, mask=mask_tc)
        tl.store(rh_pair_ptr + btc_stride + out_off, acc_wr2, mask=mask_tc)

    @triton.jit
    def _quad_causal_conv1d_bwd_kernel(
        u_ptr,
        wc4_ptr,
        wr4_ptr,
        wc2_ptr,
        wr2_ptr,
        past_ptr,
        dwh_pair_ptr,
        drh_pair_ptr,
        du_ptr,
        part_dwc4_ptr,
        part_dwr4_ptr,
        part_dwc2_ptr,
        part_dwr2_ptr,
        B,
        T,
        C,
        NT_conv,
        K: tl.constexpr,
        HAS_PAST: tl.constexpr,
        BLOCK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Deterministic zero-spill backward for fused quad band-split causal conv1d."""
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        offs_t = it * BLOCK_T + tl.arange(0, BLOCK_T)
        mask_c = offs_c < C
        mask_t = offs_t < T
        mask_tc = mask_t[:, None] & mask_c[None, :]

        u_base = u_ptr + (b * T) * C
        du_base = du_ptr + (b * T) * C
        btc_stride = (tl.cast(B, tl.int64) * T) * C
        dwh4_base = dwh_pair_ptr + (b * T) * C
        dwh2_base = dwh_pair_ptr + btc_stride + (b * T) * C
        drh4_base = drh_pair_ptr + (b * T) * C
        drh2_base = drh_pair_ptr + btc_stride + (b * T) * C
        if HAS_PAST:
            past_base = past_ptr + (b * C) * (K - 1)

        # 1. Accumulate du across all 4 convolutions in ONE pass
        du = tl.zeros([BLOCK_T, BLOCK_C], dtype=tl.float32)
        for k in tl.static_range(K):
            t_dst = offs_t + (K - 1 - k)
            in_dst = (t_dst < T) & mask_t
            dst_offs = tl.minimum(t_dst, T - 1)[:, None] * C + offs_c[None, :]
            m_dst = in_dst[:, None] & mask_c[None, :]

            wc4_k = tl.load(wc4_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            wr4_k = tl.load(wr4_ptr + offs_c * K + k, mask=mask_c, other=0.0).to(tl.float32)
            dw4_dst = tl.load(dwh4_base + dst_offs, mask=m_dst, other=0.0).to(tl.float32)
            dr4_dst = tl.load(drh4_base + dst_offs, mask=m_dst, other=0.0).to(tl.float32)
            du = du + dw4_dst * wc4_k[None, :] + dr4_dst * wr4_k[None, :]

            if k >= K - 2:
                k2 = k - (K - 2)
                wc2_k = tl.load(wc2_ptr + offs_c * 2 + k2, mask=mask_c, other=0.0).to(tl.float32)
                wr2_k = tl.load(wr2_ptr + offs_c * 2 + k2, mask=mask_c, other=0.0).to(tl.float32)
                dw2_dst = tl.load(dwh2_base + dst_offs, mask=m_dst, other=0.0).to(tl.float32)
                dr2_dst = tl.load(drh2_base + dst_offs, mask=m_dst, other=0.0).to(tl.float32)
                du = du + dw2_dst * wc2_k[None, :] + dr2_dst * wr2_k[None, :]

        offs_tc = offs_t[:, None] * C + offs_c[None, :]
        tl.store(du_base + offs_tc, du, mask=mask_tc)

        # 2. Deterministic per-block partial sums for dwc4, dwr4, dwc2, dwr2
        dw4_cur = tl.load(dwh4_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)
        dr4_cur = tl.load(drh4_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)
        dw2_cur = tl.load(dwh2_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)
        dr2_cur = tl.load(drh2_base + offs_tc, mask=mask_tc, other=0.0).to(tl.float32)

        block_id = b * NT_conv + it
        part4_base = (block_id * C + offs_c) * K
        part2_base = (block_id * C + offs_c) * 2

        for k in tl.static_range(K):
            src_t = offs_t - (K - 1 - k)
            in_u = (src_t >= 0) & mask_t
            u_val = tl.load(
                u_base + tl.maximum(src_t, 0)[:, None] * C + offs_c[None, :],
                mask=in_u[:, None] & mask_c[None, :],
                other=0.0,
            ).to(tl.float32)
            if HAS_PAST:
                in_past = (src_t < 0) & mask_t
                past_idx = (K - 1) + src_t
                p_val = tl.load(
                    past_base + offs_c[None, :] * (K - 1) + tl.maximum(past_idx, 0)[:, None],
                    mask=in_past[:, None] & mask_c[None, :],
                    other=0.0,
                ).to(tl.float32)
                x_val = tl.where(in_u[:, None], u_val, p_val)
            else:
                x_val = u_val

            tl.store(part_dwc4_ptr + part4_base + k, tl.sum(dw4_cur * x_val, axis=0), mask=mask_c)
            tl.store(part_dwr4_ptr + part4_base + k, tl.sum(dr4_cur * x_val, axis=0), mask=mask_c)
            if k >= K - 2:
                k2 = k - (K - 2)
                tl.store(part_dwc2_ptr + part2_base + k2, tl.sum(dw2_cur * x_val, axis=0), mask=mask_c)
                tl.store(part_dwr2_ptr + part2_base + k2, tl.sum(dr2_cur * x_val, axis=0), mask=mask_c)

    @triton.jit
    def _short_dc_chunk_reduce_fwd_kernel(
        td_ptr,
        bl_ptr,
        wv_ptr,
        a_dc_ptr,
        chunk_p_ptr,
        chunk_s_ptr,
        T,
        H,
        M,
        D,
        NT,
        HALF_H: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 1 fwd: chunk-local decay mean a_dc + (P_c, S_c) summary in native (B,T,H,D) layout."""
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh // HALF_H
        h = bh % HALF_H

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        p_acc = 1.0
        s_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(chunk_len):
            t = t_start + k
            row_h = (b * T + t) * H + h
            td_t = tl.load(td_ptr + row_h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            a_t = tl.sum(td_t, axis=0) / M
            tl.store(a_dc_ptr + (b * T + t) * HALF_H + h, a_t)

            bl_t = tl.load(bl_ptr + row_h).to(tl.float32)
            b_t = tl.sigmoid(bl_t)
            v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)

            p_acc = p_acc * a_t
            s_acc = a_t * s_acc + b_t * v_t

        tl.store(chunk_p_ptr + bh * NT + c, p_acc)
        tl.store(chunk_s_ptr + (bh * NT + c) * D + offs_d, s_acc, mask=mask_d)

    @triton.jit
    def _short_dc_interchunk_fwd_kernel(
        chunk_p_ptr,
        chunk_s_ptr,
        init_ptr,
        h_ckpt_ptr,
        final_ptr,
        D,
        NT,
        HAS_INIT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 2 fwd: NT-step inter-chunk state scan producing h_ckpt & final_dc_state."""
        bh = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        if HAS_INIT:
            s = tl.load(init_ptr + bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            s = tl.zeros([BLOCK_D], dtype=tl.float32)

        for c in range(NT):
            tl.store(h_ckpt_ptr + (bh * NT + c) * D + offs_d, s, mask=mask_d)
            p_c = tl.load(chunk_p_ptr + bh * NT + c).to(tl.float32)
            s_c = tl.load(chunk_s_ptr + (bh * NT + c) * D + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            s = p_c * s + s_c

        tl.store(final_ptr + bh * D + offs_d, s, mask=mask_d)

    @triton.jit
    def _short_dc_apply_fwd_kernel(
        states_ptr,
        a_dc_ptr,
        bl_ptr,
        wv_ptr,
        gl_ptr,
        h_ckpt_ptr,
        out_ptr,
        T,
        H,
        D,
        NT,
        HALF_H: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 3 fwd: chunk-local replay from h_ckpt fused with states - tanh(gamma)*dc_read."""
        bh_all = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh_all // H
        h = bh_all % H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        if h < HALF_H:
            bh_s = b * HALF_H + h
            dc = tl.load(h_ckpt_ptr + (bh_s * NT + c) * D + offs_d, mask=mask_d, other=0.0).to(
                tl.float32
            )
            for k in range(chunk_len):
                t = t_start + k
                row_h = (b * T + t) * H + h
                row_s = (b * T + t) * HALF_H + h
                s_t = tl.load(states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
                bl_t = tl.load(bl_ptr + row_h).to(tl.float32)
                b_t = tl.sigmoid(bl_t)
                v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
                gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0

                if READ_BEFORE_WRITE:
                    out_t = s_t - gamma_t * dc
                    dc = a_t * dc + b_t * v_t
                else:
                    dc = a_t * dc + b_t * v_t
                    out_t = s_t - gamma_t * dc

                tl.store(out_ptr + row_h * D + offs_d, out_t, mask=mask_d)
        else:
            for k in range(chunk_len):
                t = t_start + k
                row_h = (b * T + t) * H + h
                s_t = tl.load(states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
                tl.store(out_ptr + row_h * D + offs_d, s_t, mask=mask_d)

    @triton.jit
    def _short_dc_chunk_reduce_bwd_kernel(
        a_dc_ptr,
        gl_ptr,
        dy_ptr,
        d_state_chunk_ptr,
        T,
        H,
        D,
        NT,
        HALF_H: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 1 bwd: chunk-local reverse gradient contribution d_state_chunk[b, h, c]."""
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh // HALF_H
        h = bh % HALF_H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        ds = tl.zeros([BLOCK_D], dtype=tl.float32)
        for rev_k in range(chunk_len):
            t = t_end - 1 - rev_k
            row_h = (b * T + t) * H + h
            row_s = (b * T + t) * HALF_H + h
            a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
            gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
            gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0
            dy_t = tl.load(dy_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            if READ_BEFORE_WRITE:
                ds = a_t * ds - gamma_t * dy_t
            else:
                ds = a_t * (ds - gamma_t * dy_t)

        tl.store(d_state_chunk_ptr + (bh * NT + c) * D + offs_d, ds, mask=mask_d)

    @triton.jit
    def _short_dc_interchunk_bwd_kernel(
        chunk_p_ptr,
        d_state_chunk_ptr,
        grad_final_ptr,
        dh_end_ptr,
        grad_init_ptr,
        D,
        NT,
        HAS_INIT: tl.constexpr,
        HAS_GRAD_FINAL: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 2 bwd: NT-step reverse inter-chunk dH scan."""
        bh = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        if HAS_GRAD_FINAL:
            dh = tl.load(grad_final_ptr + bh * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        else:
            dh = tl.zeros([BLOCK_D], dtype=tl.float32)

        for rev_c in range(NT):
            c = NT - 1 - rev_c
            tl.store(dh_end_ptr + (bh * NT + c) * D + offs_d, dh, mask=mask_d)
            p_c = tl.load(chunk_p_ptr + bh * NT + c).to(tl.float32)
            ds_c = tl.load(
                d_state_chunk_ptr + (bh * NT + c) * D + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            dh = p_c * dh + ds_c

        if HAS_INIT:
            tl.store(grad_init_ptr + bh * D + offs_d, dh, mask=mask_d)

    @triton.jit
    def _short_dc_bwd_grad_kernel(
        a_dc_ptr,
        bl_ptr,
        wv_ptr,
        gl_ptr,
        h_ckpt_ptr,
        dh_end_ptr,
        chunk_buf_ptr,
        dy_ptr,
        d_td_ptr,
        d_bl_ptr,
        d_wv_ptr,
        d_gl_ptr,
        T,
        H,
        M,
        D,
        NT,
        HALF_H: tl.constexpr,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Phase 3 bwd: chunk replay + reverse gradient sweep for (d_td, d_bl, d_wv, d_gl)."""
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh // HALF_H
        h = bh % HALF_H

        offs_m = tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < M
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        buf_base = chunk_buf_ptr + ((bh * NT + c) * BT) * D

        # 1. Forward replay chunk from h_ckpt storing s_{t-1} in private transient chunk_buf
        s = tl.load(h_ckpt_ptr + (bh * NT + c) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        for k in range(chunk_len):
            t = t_start + k
            tl.store(buf_base + k * D + offs_d, s, mask=mask_d)
            row_h = (b * T + t) * H + h
            row_s = (b * T + t) * HALF_H + h
            a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
            b_t = tl.sigmoid(tl.load(bl_ptr + row_h).to(tl.float32))
            v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            s = a_t * s + b_t * v_t

        tl.debug_barrier()

        # 2. Reverse sweep chunk computing exact gradients without dividing by a_t
        ds = tl.load(dh_end_ptr + (bh * NT + c) * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        inv_m = 1.0 / M
        for rev_k in range(chunk_len):
            k = chunk_len - 1 - rev_k
            t = t_start + k
            row_h = (b * T + t) * H + h
            row_s = (b * T + t) * HALF_H + h

            s_prev = tl.load(buf_base + k * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
            b_t = tl.sigmoid(tl.load(bl_ptr + row_h).to(tl.float32))
            v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
            gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0
            if HAS_GRAD_Y:
                dy_t = tl.load(dy_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            else:
                dy_t = tl.zeros([BLOCK_D], dtype=tl.float32)

            if READ_BEFORE_WRITE:
                d_a_t = tl.sum(ds * s_prev, axis=0)
                d_b_t = tl.sum(ds * v_t, axis=0)
                d_v_t = ds * b_t
                d_gamma_t = -tl.sum(dy_t * s_prev, axis=0)
                ds = a_t * ds - gamma_t * dy_t
            else:
                s_curr = a_t * s_prev + b_t * v_t
                d_gamma_t = -tl.sum(dy_t * s_curr, axis=0)
                ds = ds - gamma_t * dy_t
                d_a_t = tl.sum(ds * s_prev, axis=0)
                d_b_t = tl.sum(ds * v_t, axis=0)
                d_v_t = ds * b_t
                ds = a_t * ds

            d_gl_t = d_gamma_t * (1.0 - gamma_t * gamma_t)
            d_bl_t = d_b_t * b_t * (1.0 - b_t)
            tl.store(d_gl_ptr + row_s, d_gl_t)
            tl.store(d_bl_ptr + row_h, d_bl_t)
            tl.store(d_wv_ptr + row_h * D + offs_d, d_v_t, mask=mask_d)
            tl.store(
                d_td_ptr + row_h * M + offs_m,
                tl.zeros([BLOCK_M], dtype=tl.float32) + d_a_t * inv_m,
                mask=mask_m,
            )

    @triton.jit
    def _grouped_head_proj_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        BT_total,
        H,
        D,
        K,
        DOT_MODE: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Native-layout per-head projection einsum('bthd,hdk->bthk') -> (B, T, H*K)."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_bt = ibt * BLOCK_BT + tl.arange(0, BLOCK_BT)
        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        mask_bt = offs_bt < BT_total
        mask_d = offs_d < D
        mask_k = offs_k < K

        w_tile = tl.load(
            w_ptr + (h * D + offs_d[:, None]) * K + offs_k[None, :],
            mask=mask_d[:, None] & mask_k[None, :],
            other=0.0,
        )
        x_tile = tl.load(
            x_ptr + (offs_bt[:, None] * H + h) * D + offs_d[None, :],
            mask=mask_bt[:, None] & mask_d[None, :],
            other=0.0,
        )

        if DOT_MODE == 1:
            acc = tl.dot(x_tile.to(tl.bfloat16), w_tile.to(tl.bfloat16), out_dtype=tl.float32)
        elif DOT_MODE == 2:
            acc = tl.dot(x_tile.to(tl.float16), w_tile.to(tl.float16), out_dtype=tl.float32)
        else:
            acc = tl.dot(x_tile.to(tl.float32), w_tile.to(tl.float32), input_precision="ieee")

        tl.store(
            out_ptr + offs_bt[:, None] * (H * K) + h * K + offs_k[None, :],
            acc,
            mask=mask_bt[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _grouped_head_proj_bwd_kernel(
        x_ptr,
        w_ptr,
        dy_ptr,
        dx_ptr,
        part_dw_ptr,
        BT_total,
        H,
        D,
        K,
        DOT_MODE: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Deterministic zero-spill backward for native-layout per-head grouped projection."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        mask_d = offs_d < D
        mask_k = offs_k < K
        bt_base = ibt * BLOCK_BT

        w_tile = tl.load(
            w_ptr + (h * D + offs_d[:, None]) * K + offs_k[None, :],
            mask=mask_d[:, None] & mask_k[None, :],
            other=0.0,
        )
        if DOT_MODE == 1:
            w_t = tl.trans(w_tile.to(tl.bfloat16))
        elif DOT_MODE == 2:
            w_t = tl.trans(w_tile.to(tl.float16))
        else:
            w_t = tl.trans(w_tile.to(tl.float32))

        acc_dw = tl.zeros([BLOCK_D, BLOCK_K], dtype=tl.float32)
        for step in range(0, BLOCK_BT, STEP_BT):
            offs_bt = bt_base + step + tl.arange(0, STEP_BT)
            mask_bt = offs_bt < BT_total

            x_offs = (offs_bt[:, None] * H + h) * D + offs_d[None, :]
            y_offs = offs_bt[:, None] * (H * K) + h * K + offs_k[None, :]
            x_tile = tl.load(x_ptr + x_offs, mask=mask_bt[:, None] & mask_d[None, :], other=0.0)
            dy_tile = tl.load(dy_ptr + y_offs, mask=mask_bt[:, None] & mask_k[None, :], other=0.0)

            if DOT_MODE == 1:
                dy_q = dy_tile.to(tl.bfloat16)
                x_q = x_tile.to(tl.bfloat16)
                dx_tile = tl.dot(dy_q, w_t, out_dtype=tl.float32)
                acc_dw = acc_dw + tl.dot(tl.trans(x_q), dy_q, out_dtype=tl.float32)
            elif DOT_MODE == 2:
                dy_q = dy_tile.to(tl.float16)
                x_q = x_tile.to(tl.float16)
                dx_tile = tl.dot(dy_q, w_t, out_dtype=tl.float32)
                acc_dw = acc_dw + tl.dot(tl.trans(x_q), dy_q, out_dtype=tl.float32)
            else:
                dy_q = dy_tile.to(tl.float32)
                x_q = x_tile.to(tl.float32)
                dx_tile = tl.dot(dy_q, w_t, input_precision="ieee")
                acc_dw = acc_dw + tl.dot(tl.trans(x_q), dy_q, input_precision="ieee")

            tl.store(dx_ptr + x_offs, dx_tile, mask=mask_bt[:, None] & mask_d[None, :])

        tl.store(
            part_dw_ptr + (((ibt * H + h) * D + offs_d[:, None]) * K + offs_k[None, :]),
            acc_dw,
            mask=mask_d[:, None] & mask_k[None, :],
        )

    @triton.jit
    def _grouped_head_proj_bwd_dx_kernel(
        w_ptr,
        dy_ptr,
        dx_ptr,
        BT_total,
        H,
        D,
        K,
        DOT_MODE: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Low-register zero-spill dx kernel for native-layout per-head grouped projection."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_bt = ibt * BLOCK_BT + tl.arange(0, BLOCK_BT)
        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        mask_bt = offs_bt < BT_total
        mask_d = offs_d < D
        mask_k = offs_k < K

        # Load w_tile directly transposed as (BLOCK_K, BLOCK_D) so Volta HMMA avoids tl.trans!
        w_t_raw = tl.load(
            w_ptr + (h * D + offs_d[None, :]) * K + offs_k[:, None],
            mask=mask_d[None, :] & mask_k[:, None],
            other=0.0,
        )
        dy_tile = tl.load(
            dy_ptr + offs_bt[:, None] * (H * K) + h * K + offs_k[None, :],
            mask=mask_bt[:, None] & mask_k[None, :],
            other=0.0,
        )

        if DOT_MODE == 1:
            dx_tile = tl.dot(
                dy_tile.to(tl.bfloat16), w_t_raw.to(tl.bfloat16), out_dtype=tl.float32
            )
        elif DOT_MODE == 2:
            dx_tile = tl.dot(
                dy_tile.to(tl.float16), w_t_raw.to(tl.float16), out_dtype=tl.float32
            )
        else:
            dx_tile = tl.dot(
                dy_tile.to(tl.float32), w_t_raw.to(tl.float32), input_precision="ieee"
            )

        tl.store(
            dx_ptr + (offs_bt[:, None] * H + h) * D + offs_d[None, :],
            dx_tile,
            mask=mask_bt[:, None] & mask_d[None, :],
        )

    @triton.jit
    def _grouped_head_proj_bwd_dw_kernel(
        x_ptr,
        dy_ptr,
        part_dw_ptr,
        BT_total,
        H,
        D,
        K,
        DOT_MODE: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Low-register deterministic zero-spill dw partial-sum kernel (NO atomic_add)."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_d = tl.arange(0, BLOCK_D)
        offs_k = tl.arange(0, BLOCK_K)
        mask_d = offs_d < D
        mask_k = offs_k < K
        bt_base = ibt * BLOCK_BT

        acc_dw = tl.zeros([BLOCK_D, BLOCK_K], dtype=tl.float32)
        for step in range(0, BLOCK_BT, STEP_BT):
            offs_bt = bt_base + step + tl.arange(0, STEP_BT)
            mask_bt = offs_bt < BT_total
            # Load x_tile directly transposed as (BLOCK_D, STEP_BT) so Volta HMMA avoids tl.trans!
            x_t = tl.load(
                x_ptr + (offs_bt[None, :] * H + h) * D + offs_d[:, None],
                mask=mask_bt[None, :] & mask_d[:, None],
                other=0.0,
            )
            dy_tile = tl.load(
                dy_ptr + offs_bt[:, None] * (H * K) + h * K + offs_k[None, :],
                mask=mask_bt[:, None] & mask_k[None, :],
                other=0.0,
            )
            if DOT_MODE == 1:
                acc_dw = acc_dw + tl.dot(
                    x_t.to(tl.bfloat16), dy_tile.to(tl.bfloat16), out_dtype=tl.float32
                )
            elif DOT_MODE == 2:
                acc_dw = acc_dw + tl.dot(
                    x_t.to(tl.float16), dy_tile.to(tl.float16), out_dtype=tl.float32
                )
            else:
                acc_dw = acc_dw + tl.dot(
                    x_t.to(tl.float32), dy_tile.to(tl.float32), input_precision="ieee"
                )

        tl.store(
            part_dw_ptr + (((ibt * H + h) * D + offs_d[:, None]) * K + offs_k[None, :]),
            acc_dw,
            mask=mask_d[:, None] & mask_k[None, :],
        )

    # =========================================================================
    # Module 3B: Iris-1C-v5 Phase-2 SM80 Fused Kernels (Zero-Spill, Zero-atomic)
    # =========================================================================

    @triton.jit
    def _quad_causal_conv1d_k4_fwd_kernel(
        u_ptr,
        wc4_ptr,
        wr4_ptr,
        wc2_ptr,
        wr2_ptr,
        past_ptr,
        wh_pair_ptr,
        rh_pair_ptr,
        B,
        T,
        C,
        HAS_PAST: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Sliding-window single-read K=4 + K=2 quad causal conv1d fwd (<=56 regs, 0 spills)."""
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        # CHUNK_T >= 4 guarantees t_start == 0 or t_start >= 4 >= 3.
        t_start = it * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        chunk_len = t_end - t_start

        wc4_0 = tl.load(wc4_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wc4_1 = tl.load(wc4_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wc4_2 = tl.load(wc4_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        wc4_3 = tl.load(wc4_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        wr4_0 = tl.load(wr4_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wr4_1 = tl.load(wr4_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wr4_2 = tl.load(wr4_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        wr4_3 = tl.load(wr4_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        wc2_0 = tl.load(wc2_ptr + offs_c * 2 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wc2_1 = tl.load(wc2_ptr + offs_c * 2 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wr2_0 = tl.load(wr2_ptr + offs_c * 2 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wr2_1 = tl.load(wr2_ptr + offs_c * 2 + 1, mask=mask_c, other=0.0).to(tl.float32)

        u_base = u_ptr + (b * T) * C + offs_c
        btc_stride = (tl.cast(B, tl.int64) * T) * C
        wh0_base = wh_pair_ptr + (b * T) * C + offs_c
        wh1_base = wh0_base + btc_stride
        rh0_base = rh_pair_ptr + (b * T) * C + offs_c
        rh1_base = rh0_base + btc_stride

        if HAS_PAST:
            past_base = past_ptr + (b * C + offs_c) * 3
        if t_start >= 3:
            x0 = tl.load(u_base + (t_start - 3) * C, mask=mask_c, other=0.0).to(tl.float32)
            x1 = tl.load(u_base + (t_start - 2) * C, mask=mask_c, other=0.0).to(tl.float32)
            x2 = tl.load(u_base + (t_start - 1) * C, mask=mask_c, other=0.0).to(tl.float32)
        else:
            if HAS_PAST:
                x0 = tl.load(past_base + 0, mask=mask_c, other=0.0).to(tl.float32)
                x1 = tl.load(past_base + 1, mask=mask_c, other=0.0).to(tl.float32)
                x2 = tl.load(past_base + 2, mask=mask_c, other=0.0).to(tl.float32)
            else:
                x0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x2 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for k in range(chunk_len):
            t = t_start + k
            off = t * C
            x3 = tl.load(u_base + off, mask=mask_c, other=0.0).to(tl.float32)
            tl.store(
                wh0_base + off,
                x0 * wc4_0 + x1 * wc4_1 + x2 * wc4_2 + x3 * wc4_3,
                mask=mask_c,
            )
            tl.store(wh1_base + off, x2 * wc2_0 + x3 * wc2_1, mask=mask_c)
            tl.store(
                rh0_base + off,
                x0 * wr4_0 + x1 * wr4_1 + x2 * wr4_2 + x3 * wr4_3,
                mask=mask_c,
            )
            tl.store(rh1_base + off, x2 * wr2_0 + x3 * wr2_1, mask=mask_c)
            x0 = x1
            x1 = x2
            x2 = x3

    @triton.jit
    def _quad_causal_conv1d_k4_bwd_kernel(
        u_ptr,
        wc4_ptr,
        wr4_ptr,
        wc2_ptr,
        wr2_ptr,
        past_ptr,
        dwh_pair_ptr,
        drh_pair_ptr,
        du_ptr,
        part_dw_ptr,
        B,
        T,
        C,
        NT_conv,
        HAS_PAST: tl.constexpr,
        CHUNK_T: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Sliding-window single-read K=4 + K=2 quad causal conv1d bwd (<=96 regs, 0 spills, 0 atomics)."""
        ic = tl.program_id(0).to(tl.int64)
        it = tl.program_id(1).to(tl.int64)
        b = tl.program_id(2).to(tl.int64)

        offs_c = ic * BLOCK_C + tl.arange(0, BLOCK_C)
        mask_c = offs_c < C

        t_start = it * CHUNK_T
        t_end = tl.minimum(t_start + CHUNK_T, T)
        chunk_len = t_end - t_start

        wc4_0 = tl.load(wc4_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wc4_1 = tl.load(wc4_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wc4_2 = tl.load(wc4_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        wc4_3 = tl.load(wc4_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        wr4_0 = tl.load(wr4_ptr + offs_c * 4 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wr4_1 = tl.load(wr4_ptr + offs_c * 4 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wr4_2 = tl.load(wr4_ptr + offs_c * 4 + 2, mask=mask_c, other=0.0).to(tl.float32)
        wr4_3 = tl.load(wr4_ptr + offs_c * 4 + 3, mask=mask_c, other=0.0).to(tl.float32)

        wc2_0 = tl.load(wc2_ptr + offs_c * 2 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wc2_1 = tl.load(wc2_ptr + offs_c * 2 + 1, mask=mask_c, other=0.0).to(tl.float32)
        wr2_0 = tl.load(wr2_ptr + offs_c * 2 + 0, mask=mask_c, other=0.0).to(tl.float32)
        wr2_1 = tl.load(wr2_ptr + offs_c * 2 + 1, mask=mask_c, other=0.0).to(tl.float32)

        u_base = u_ptr + (b * T) * C + offs_c
        du_base = du_ptr + (b * T) * C + offs_c
        btc_stride = (tl.cast(B, tl.int64) * T) * C
        dwh4_base = dwh_pair_ptr + (b * T) * C + offs_c
        dwh2_base = dwh4_base + btc_stride
        drh4_base = drh_pair_ptr + (b * T) * C + offs_c
        drh2_base = drh4_base + btc_stride

        if HAS_PAST:
            past_base = past_ptr + (b * C + offs_c) * 3
        if t_start >= 3:
            x0 = tl.load(u_base + (t_start - 3) * C, mask=mask_c, other=0.0).to(tl.float32)
            x1 = tl.load(u_base + (t_start - 2) * C, mask=mask_c, other=0.0).to(tl.float32)
            x2 = tl.load(u_base + (t_start - 1) * C, mask=mask_c, other=0.0).to(tl.float32)
        else:
            if HAS_PAST:
                x0 = tl.load(past_base + 0, mask=mask_c, other=0.0).to(tl.float32)
                x1 = tl.load(past_base + 1, mask=mask_c, other=0.0).to(tl.float32)
                x2 = tl.load(past_base + 2, mask=mask_c, other=0.0).to(tl.float32)
            else:
                x0 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x1 = tl.zeros([BLOCK_C], dtype=tl.float32)
                x2 = tl.zeros([BLOCK_C], dtype=tl.float32)

        g_wc4_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wc4_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wc4_2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wc4_3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr4_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr4_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr4_2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr4_3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wc2_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wc2_1 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr2_0 = tl.zeros([BLOCK_C], dtype=tl.float32)
        g_wr2_1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        du_m3 = tl.zeros([BLOCK_C], dtype=tl.float32)
        du_m2 = tl.zeros([BLOCK_C], dtype=tl.float32)
        du_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        for k in range(chunk_len):
            t = t_start + k
            off = t * C
            x3 = tl.load(u_base + off, mask=mask_c, other=0.0).to(tl.float32)
            dw4 = tl.load(dwh4_base + off, mask=mask_c, other=0.0).to(tl.float32)
            dr4 = tl.load(drh4_base + off, mask=mask_c, other=0.0).to(tl.float32)
            dw2 = tl.load(dwh2_base + off, mask=mask_c, other=0.0).to(tl.float32)
            dr2 = tl.load(drh2_base + off, mask=mask_c, other=0.0).to(tl.float32)

            g_wc4_0 += dw4 * x0
            g_wc4_1 += dw4 * x1
            g_wc4_2 += dw4 * x2
            g_wc4_3 += dw4 * x3
            g_wr4_0 += dr4 * x0
            g_wr4_1 += dr4 * x1
            g_wr4_2 += dr4 * x2
            g_wr4_3 += dr4 * x3
            g_wc2_0 += dw2 * x2
            g_wc2_1 += dw2 * x3
            g_wr2_0 += dr2 * x2
            g_wr2_1 += dr2 * x3
            x0 = x1
            x1 = x2
            x2 = x3

            du_m3 += dw4 * wc4_0 + dr4 * wr4_0
            du_m2 += dw4 * wc4_1 + dr4 * wr4_1
            du_m1 += dw4 * wc4_2 + dr4 * wr4_2 + dw2 * wc2_0 + dr2 * wr2_0
            du_cur = dw4 * wc4_3 + dr4 * wr4_3 + dw2 * wc2_1 + dr2 * wr2_1
            if k >= 3:
                tl.store(du_base + (t - 3) * C, du_m3, mask=mask_c)
            du_m3 = du_m2
            du_m2 = du_m1
            du_m1 = du_cur

        # Flush final min(3, chunk_len) du entries with up to 3 lookahead tokens
        for ext in tl.static_range(3):
            t_ext = t_end + ext
            in_ext = t_ext < T
            off_ext = tl.minimum(t_ext, T - 1) * C
            m_ext = mask_c & in_ext
            dw4 = tl.load(dwh4_base + off_ext, mask=m_ext, other=0.0).to(tl.float32)
            dr4 = tl.load(drh4_base + off_ext, mask=m_ext, other=0.0).to(tl.float32)
            dw2 = tl.load(dwh2_base + off_ext, mask=m_ext, other=0.0).to(tl.float32)
            dr2 = tl.load(drh2_base + off_ext, mask=m_ext, other=0.0).to(tl.float32)

            du_m3 += dw4 * wc4_0 + dr4 * wr4_0
            du_m2 += dw4 * wc4_1 + dr4 * wr4_1
            du_m1 += dw4 * wc4_2 + dr4 * wr4_2 + dw2 * wc2_0 + dr2 * wr2_0
            k_out = chunk_len + ext - 3
            if k_out >= 0:
                tl.store(du_base + (t_start + k_out) * C, du_m3, mask=mask_c)
            du_m3 = du_m2
            du_m2 = du_m1
            du_m1 = tl.zeros([BLOCK_C], dtype=tl.float32)

        block_id = b * NT_conv + it
        p_base = (block_id * 12) * C + offs_c
        tl.store(part_dw_ptr + p_base + 0 * C, g_wc4_0, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 1 * C, g_wc4_1, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 2 * C, g_wc4_2, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 3 * C, g_wc4_3, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 4 * C, g_wr4_0, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 5 * C, g_wr4_1, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 6 * C, g_wr4_2, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 7 * C, g_wr4_3, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 8 * C, g_wc2_0, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 9 * C, g_wc2_1, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 10 * C, g_wr2_0, mask=mask_c)
        tl.store(part_dw_ptr + p_base + 11 * C, g_wr2_1, mask=mask_c)

    @triton.jit
    def _packed_tanh_fwd_kernel(
        packed_ptr,
        add_ptr,
        out_ptr,
        N_rows,
        BT_half,
        stride_add,
        STRIDE_IN: tl.constexpr,
        OFF_COL: tl.constexpr,
        R: tl.constexpr,
        HAS_ADD: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Extract cols [OFF_COL : OFF_COL + R] from packed GEMM output, optional +add, and apply FP32 tanh."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_R)
        mask_r = offs_r < N_rows
        mask_c = offs_c < R
        mask_rc = mask_r[:, None] & mask_c[None, :]
        x = tl.load(
            packed_ptr + offs_r[:, None] * STRIDE_IN + OFF_COL + offs_c[None, :],
            mask=mask_rc,
            other=0.0,
        ).to(tl.float32)
        if HAS_ADD:
            row_bt = tl.where(offs_r >= BT_half, offs_r - BT_half, offs_r)
            add_v = tl.load(
                add_ptr + row_bt[:, None] * stride_add + offs_c[None, :],
                mask=mask_rc,
                other=0.0,
            ).to(tl.float32)
            x = x + add_v
        y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        tl.store(out_ptr + offs_r[:, None] * R + offs_c[None, :], y, mask=mask_rc)

    @triton.jit
    def _packed_tanh_bwd_kernel(
        tanh_y_ptr,
        dy_ptr,
        dpacked_ptr,
        N_rows,
        STRIDE_OUT: tl.constexpr,
        OFF_COL: tl.constexpr,
        R: tl.constexpr,
        HAS_DY: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Write dy * (1 - tanh_y^2) directly into cols [OFF_COL : OFF_COL + R] of d_packed."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_R)
        mask_r = offs_r < N_rows
        mask_c = offs_c < R
        mask_rc = mask_r[:, None] & mask_c[None, :]
        if HAS_DY:
            y = tl.load(
                tanh_y_ptr + offs_r[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dy = tl.load(
                dy_ptr + offs_r[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dx = dy * (1.0 - y * y)
        else:
            dx = tl.zeros([ROWS_PER_CTA, BLOCK_R], dtype=tl.float32)
        tl.store(
            dpacked_ptr + offs_r[:, None] * STRIDE_OUT + OFF_COL + offs_c[None, :],
            dx,
            mask=mask_rc,
        )

    @triton.jit
    def _packed_tanh_bwd_add_kernel(
        tanh_y_ptr,
        dy_ptr,
        dpacked_ptr,
        dadd_ptr,
        BT_half,
        STRIDE_OUT: tl.constexpr,
        OFF_COL: tl.constexpr,
        R: tl.constexpr,
        HAS_DY: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Fused two-band packed tanh backward + deterministic band-sum gradient for decay_pre_add."""
        pid = tl.program_id(0).to(tl.int64)
        offs_bt = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_R)
        mask_bt = offs_bt < BT_half
        mask_c = offs_c < R
        mask_rc = mask_bt[:, None] & mask_c[None, :]
        offs_r0 = offs_bt
        offs_r1 = BT_half + offs_bt
        if HAS_DY:
            y0 = tl.load(
                tanh_y_ptr + offs_r0[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dy0 = tl.load(
                dy_ptr + offs_r0[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dx0 = dy0 * (1.0 - y0 * y0)
            y1 = tl.load(
                tanh_y_ptr + offs_r1[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dy1 = tl.load(
                dy_ptr + offs_r1[:, None] * R + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
            dx1 = dy1 * (1.0 - y1 * y1)
            dadd = dx0 + dx1
        else:
            dx0 = tl.zeros([ROWS_PER_CTA, BLOCK_R], dtype=tl.float32)
            dx1 = dx0
            dadd = dx0
        tl.store(
            dpacked_ptr + offs_r0[:, None] * STRIDE_OUT + OFF_COL + offs_c[None, :],
            dx0,
            mask=mask_rc,
        )
        tl.store(
            dpacked_ptr + offs_r1[:, None] * STRIDE_OUT + OFF_COL + offs_c[None, :],
            dx1,
            mask=mask_rc,
        )
        tl.store(dadd_ptr + offs_bt[:, None] * R + offs_c[None, :], dadd, mask=mask_rc)

    @triton.jit
    def _extract_bias_fwd_kernel(
        src_ptr,
        bias_ptr,
        out_ptr,
        N_rows,
        STRIDE_SRC: tl.constexpr,
        OFF_COL: tl.constexpr,
        K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        """Extract cols [OFF_COL : OFF_COL + K] from src and add optional bias."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_k = tl.arange(0, BLOCK_K)
        mask_r = offs_r < N_rows
        mask_k = offs_k < K
        mask_rk = mask_r[:, None] & mask_k[None, :]
        x = tl.load(
            src_ptr + offs_r[:, None] * STRIDE_SRC + OFF_COL + offs_k[None, :],
            mask=mask_rk,
            other=0.0,
        ).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(bias_ptr + offs_k, mask=mask_k, other=0.0).to(tl.float32)
            x = x + b[None, :]
        tl.store(out_ptr + offs_r[:, None] * K + offs_k[None, :], x, mask=mask_rk)

    @triton.jit
    def _scatter_gamma_bwd_kernel(
        dgamma_ptr,
        drg0_ptr,
        N_rows,
        STRIDE_DST: tl.constexpr,
        OFF_COL: tl.constexpr,
        K: tl.constexpr,
        PAD_TOTAL: tl.constexpr,
        HAS_DGAMMA: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_P: tl.constexpr,
    ):
        """Write d_gamma into cols [OFF_COL : OFF_COL + K] and zero pad cols [OFF_COL + K : OFF_COL + PAD_TOTAL]."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_p = tl.arange(0, BLOCK_P)
        mask_r = offs_r < N_rows
        mask_p = offs_p < PAD_TOTAL
        mask_k = offs_p < K
        mask_rp = mask_r[:, None] & mask_p[None, :]
        if HAS_DGAMMA:
            val = tl.load(
                dgamma_ptr + offs_r[:, None] * K + offs_p[None, :],
                mask=mask_r[:, None] & mask_k[None, :],
                other=0.0,
            )
        else:
            val = tl.zeros([ROWS_PER_CTA, BLOCK_P], dtype=tl.float32)
        tl.store(
            drg0_ptr + offs_r[:, None] * STRIDE_DST + OFF_COL + offs_p[None, :],
            val,
            mask=mask_rp,
        )

    @triton.jit
    def _read_write_decay_prep_band_fwd_kernel(
        rg0_ptr,
        rg1_ptr,
        wp_ptr,
        be_u_ptr,
        td_ptr,
        prior_ptr,
        floor_ptr,
        b_beta_ptr,
        b_erase_ptr,
        rep_s_ptr,
        rb_ptr,
        wb_ptr,
        rw_out_ptr,
        w_out_ptr,
        td_out_ptr,
        r_mean_ptr,
        r_norm_ptr,
        a_dc_ptr,
        b_dc_ptr,
        BT_total,
        H: tl.constexpr,
        M: tl.constexpr,
        STRIDE_RG0: tl.constexpr,
        STRIDE_WP: tl.constexpr,
        OFF_BETA: tl.constexpr,
        OFF_ERASE: tl.constexpr,
        HALF_H: tl.constexpr,
        COUPLED_H47: tl.constexpr,
        HAS_BE_U: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        HAS_B_BETA: tl.constexpr,
        HAS_B_ERASE: tl.constexpr,
        HAS_R_BIAS: tl.constexpr,
        HAS_W_BIAS: tl.constexpr,
        RETURN_SHORT_DC: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HAS_BE_KEY: tl.constexpr = False,
        USE_SOFTERASE: tl.constexpr = False,
        ZERO_ERASE: tl.constexpr = False,
        USE_H47_STEEP_SHIFTED: tl.constexpr = False,
        USE_LEAKY_SILU_SLOT: tl.constexpr = False,
        USE_H47_LEAKY_SILU_SLOT: tl.constexpr = False,
        USE_H47_ANTIJENSEN_DECAY: tl.constexpr = False,
    ):
        """Zero-transpose native band-split read/write/decay/erase prep fwd (Plan A, Plan B, v6, v7, v8 & v9)."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)

        offs_bt = ibt * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_m = tl.arange(0, BLOCK_M)
        mask_bt = offs_bt < BT_total
        mask_m = offs_m < M
        mask_rm = mask_bt[:, None] & mask_m[None, :]

        is_hi = h >= HALF_H
        g = tl.where(is_hi, 1, 0).to(tl.int64)
        h_loc = tl.where(is_hi, h - HALF_H, h)
        half_gate: tl.constexpr = HALF_H * M
        inv_m: tl.constexpr = 1.0 / M
        be_stride: tl.constexpr = H if ZERO_ERASE else 2 * H

        rows = offs_bt * H + h
        out_offs = rows[:, None] * M + offs_m[None, :]

        # 1. Centered L2-normalized read weights from native band layout
        rg_stride = tl.where(is_hi, half_gate, STRIDE_RG0).to(tl.int64)
        rg_offs = offs_bt[:, None] * rg_stride + h_loc * M + offs_m[None, :]
        rg = tl.load(
            tl.where(is_hi, rg1_ptr + rg_offs, rg0_ptr + rg_offs),
            mask=mask_rm,
            other=0.0,
        ).to(tl.float32)
        if HAS_R_BIAS:
            rb = tl.load(rb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            rg = rg + rb[None, :]
        if USE_LEAKY_SILU_SLOT:
            rg = 0.5 * rg * (1.0 + tl.sigmoid(rg))
        elif USE_H47_LEAKY_SILU_SLOT:
            if is_hi:
                rg = 0.5 * rg * (1.0 + tl.sigmoid(rg))
        r_mean = tl.sum(tl.where(mask_m[None, :], rg, 0.0), axis=1) * inv_m
        r_c = tl.where(mask_m[None, :], rg - r_mean[:, None], 0.0)
        r_norm = tl.sqrt(tl.sum(r_c * r_c, axis=1))
        r_inv = 1.0 / tl.maximum(r_norm, EPS)
        rw = r_c * r_inv[:, None]

        tl.store(rw_out_ptr + out_offs, rw, mask=mask_rm)
        tl.store(r_mean_ptr + rows, r_mean, mask=mask_bt)
        tl.store(r_norm_ptr + rows, r_norm, mask=mask_bt)

        # 2. Centered L2-normalized write direction + head-split erase (+ H4..7 replenish if Plan A)
        wp_base = wp_ptr + (g * BT_total) * STRIDE_WP
        wg = tl.load(
            wp_base + offs_bt[:, None] * STRIDE_WP + h_loc * M + offs_m[None, :],
            mask=mask_rm,
            other=0.0,
        ).to(tl.float32)
        if HAS_W_BIAS:
            wb = tl.load(wb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            wg = wg + wb[None, :]
        if USE_LEAKY_SILU_SLOT:
            wg = 0.5 * wg * (1.0 + tl.sigmoid(wg))
        elif USE_H47_LEAKY_SILU_SLOT:
            if is_hi:
                wg = 0.5 * wg * (1.0 + tl.sigmoid(wg))
        w_mean = tl.sum(tl.where(mask_m[None, :], wg, 0.0), axis=1) * inv_m
        w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
        w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
        w_inv = 1.0 / tl.maximum(w_norm, EPS)
        w_dir = w_c * w_inv[:, None]
        w_dir_sq = w_dir * w_dir

        if HAS_BE_U:
            bl = tl.load(
                be_u_ptr + offs_bt * be_stride + h, mask=mask_bt, other=0.0
            ).to(tl.float32)
            if HAS_BE_KEY:
                bl = bl + tl.load(
                    wp_base + offs_bt * STRIDE_WP + OFF_BETA + h_loc, mask=mask_bt, other=0.0
                ).to(tl.float32)
        else:
            bl = tl.load(
                wp_base + offs_bt * STRIDE_WP + OFF_BETA + h_loc, mask=mask_bt, other=0.0
            ).to(tl.float32)
        if HAS_B_BETA:
            bl = bl + tl.load(b_beta_ptr + h).to(tl.float32)
        beta = tl.sigmoid(bl)

        if ZERO_ERASE:
            keep = 1.0
            w_out = beta[:, None] * w_dir
        else:
            if HAS_BE_U:
                el = tl.load(
                    be_u_ptr + offs_bt * be_stride + H + h, mask=mask_bt, other=0.0
                ).to(tl.float32)
                if HAS_BE_KEY:
                    el = el + tl.load(
                        wp_base + offs_bt * STRIDE_WP + OFF_ERASE + h_loc, mask=mask_bt, other=0.0
                    ).to(tl.float32)
            else:
                el = tl.load(
                    wp_base + offs_bt * STRIDE_WP + OFF_ERASE + h_loc, mask=mask_bt, other=0.0
                ).to(tl.float32)
            if HAS_B_ERASE:
                el = el + tl.load(b_erase_ptr + h).to(tl.float32)

            if USE_SOFTERASE:
                if COUPLED_H47 and USE_H47_STEEP_SHIFTED:
                    if is_hi:
                        z_e = 8.0 * (el - 0.5)
                        alpha_base = 0.125 * (
                            tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                        )
                    else:
                        z_e = 4.0 * el
                        alpha_base = 0.25 * (
                            tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                        )
                else:
                    z_e = 4.0 * el
                    alpha_base = 0.25 * (
                        tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                    )
            else:
                alpha_base = tl.maximum(el, 0.0)

            if COUPLED_H47:
                if is_hi:
                    alpha = tl.minimum(alpha_base, 2.5)
                    sp = tl.maximum(w_dir_sq * M - 1.5, 0.0)
                    e = tl.minimum(alpha[:, None] * sp, 10.0)
                    keep = tl.exp(-e)
                    rep_s = tl.load(rep_s_ptr + h_loc).to(tl.float32)
                    rep = tl.sigmoid(rep_s) * (1.0 - keep)
                    w_out = (beta[:, None] + rep) * w_dir
                else:
                    alpha = tl.minimum(alpha_base, 2.0)
                    e = tl.minimum((alpha * M)[:, None] * w_dir_sq, 10.0)
                    keep = tl.exp(-e)
                    w_out = beta[:, None] * w_dir
            else:
                alpha = tl.minimum(alpha_base, 2.0)
                e = tl.minimum((alpha * M)[:, None] * w_dir_sq, 10.0)
                keep = tl.exp(-e)
                w_out = beta[:, None] * w_dir

        tl.store(w_out_ptr + out_offs, w_out, mask=mask_rm)

        # 3. Base decay * keep clamped to [1e-5, 1.0]
        td_base = td_ptr + (g * BT_total) * half_gate
        td = tl.load(
            td_base + offs_bt[:, None] * half_gate + h_loc * M + offs_m[None, :],
            mask=mask_rm,
            other=0.0,
        ).to(tl.float32)
        if USE_H47_ANTIJENSEN_DECAY:
            if is_hi:
                prior = tl.load(prior_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                floor = tl.load(floor_ptr + h_loc * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                prior_eff = tl.maximum(prior, floor)
                forget_prior = tl.sigmoid(-prior_eff)
                td_base_val = 1.0 - forget_prior[None, :] * (2.0 * tl.sigmoid(-td))
                a = tl.minimum(tl.maximum(td_base_val * keep, 1e-5), 1.0)
            else:
                if HAS_PRIOR:
                    prior = tl.load(prior_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                    td = td + prior[None, :]
                a = tl.minimum(tl.maximum(tl.sigmoid(td) * keep, 1e-5), 1.0)
        else:
            if HAS_PRIOR:
                prior = tl.load(prior_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
                td = td + prior[None, :]
            a = tl.minimum(tl.maximum(tl.sigmoid(td) * keep, 1e-5), 1.0)
        tl.store(td_out_ptr + out_offs, a, mask=mask_rm)

        if RETURN_SHORT_DC:
            if not is_hi:
                a_dc = tl.sum(tl.where(mask_m[None, :], a, 0.0), axis=1) * inv_m
                tl.store(a_dc_ptr + offs_bt * HALF_H + h, a_dc, mask=mask_bt)
                tl.store(b_dc_ptr + offs_bt * HALF_H + h, beta, mask=mask_bt)

    @triton.jit
    def _read_prep_band_bwd_kernel(
        rg0_ptr,
        rg1_ptr,
        r_mean_ptr,
        r_norm_ptr,
        rb_ptr,
        drw_ptr,
        drg0_ptr,
        drg1_ptr,
        part_drbias_ptr,
        BT_total,
        H: tl.constexpr,
        M: tl.constexpr,
        STRIDE_RG0: tl.constexpr,
        HALF_H: tl.constexpr,
        HAS_R_BIAS: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        USE_LEAKY_SILU_SLOT: tl.constexpr = False,
        USE_H47_LEAKY_SILU_SLOT: tl.constexpr = False,
    ):
        """Low-register zero-transpose read-gate backward kernel (64 regs, 0 spills, 0 atomics)."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        bt_base = ibt * BLOCK_BT
        is_hi = h >= HALF_H
        h_loc = tl.where(is_hi, h - HALF_H, h)
        half_gate: tl.constexpr = HALF_H * M
        inv_m: tl.constexpr = 1.0 / M

        if HAS_R_BIAS:
            rb = tl.load(rb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            acc_drbias = tl.zeros([BLOCK_M], dtype=tl.float32)

        for k in range(0, BLOCK_BT, STEP_ROWS):
            offs_bt = bt_base + k + tl.arange(0, STEP_ROWS)
            mask_bt = offs_bt < BT_total
            mask_rm = mask_bt[:, None] & mask_m[None, :]
            rows = offs_bt * H + h
            out_offs = rows[:, None] * M + offs_m[None, :]
            rg_stride = tl.where(is_hi, half_gate, STRIDE_RG0).to(tl.int64)
            rg_offs = offs_bt[:, None] * rg_stride + h_loc * M + offs_m[None, :]
            rg = tl.load(
                tl.where(is_hi, rg1_ptr + rg_offs, rg0_ptr + rg_offs),
                mask=mask_rm,
                other=0.0,
            ).to(tl.float32)
            if HAS_R_BIAS:
                rg = rg + rb[None, :]
            if USE_LEAKY_SILU_SLOT or USE_H47_LEAKY_SILU_SLOT:
                rg_raw = rg
                sig_r = tl.sigmoid(rg_raw)
                rg_leaky = 0.5 * rg_raw * (1.0 + sig_r)
                if USE_LEAKY_SILU_SLOT:
                    rg = rg_leaky
                else:
                    rg = tl.where(is_hi, rg_leaky, rg_raw)
            drw = tl.load(drw_ptr + out_offs, mask=mask_rm, other=0.0).to(tl.float32)
            r_mean = tl.load(r_mean_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)
            r_norm = tl.load(r_norm_ptr + rows, mask=mask_bt, other=0.0).to(tl.float32)

            r_c = tl.where(mask_m[None, :], rg - r_mean[:, None], 0.0)
            r_inv = 1.0 / tl.maximum(r_norm, EPS)
            dot_drw_rc = tl.sum(drw * r_c, axis=1)
            r_proj = tl.where(r_norm > EPS, dot_drw_rc * (r_inv * r_inv), 0.0)
            d_rc = tl.where(mask_m[None, :], r_inv[:, None] * (drw - r_c * r_proj[:, None]), 0.0)
            drg = d_rc - (tl.sum(d_rc, axis=1) * inv_m)[:, None]
            if USE_LEAKY_SILU_SLOT or USE_H47_LEAKY_SILU_SLOT:
                deriv_r = 0.5 + 0.5 * sig_r * (1.0 + rg_raw * (1.0 - sig_r))
                if USE_LEAKY_SILU_SLOT:
                    drg = drg * deriv_r
                else:
                    drg = tl.where(is_hi, drg * deriv_r, drg)
            tl.store(
                tl.where(is_hi, drg1_ptr + rg_offs, drg0_ptr + rg_offs),
                drg,
                mask=mask_rm,
            )
            if HAS_R_BIAS:
                acc_drbias += tl.sum(tl.where(mask_rm, drg, 0.0), axis=0)

        if HAS_R_BIAS:
            tl.store(part_drbias_ptr + (ibt * H + h) * M + offs_m, acc_drbias, mask=mask_m)

    @triton.jit
    def _write_decay_prep_band_bwd_kernel(
        wp_ptr,
        be_u_ptr,
        a_ptr,
        td_in_ptr,
        prior_ptr,
        floor_ptr,
        b_beta_ptr,
        b_erase_ptr,
        rep_s_ptr,
        wb_ptr,
        dw_ptr,
        da_ptr,
        da_dc_ptr,
        db_dc_ptr,
        dwp_ptr,
        dbe_u_ptr,
        dtd_ptr,
        part_dprior_ptr,
        part_drep_ptr,
        part_dwbias_ptr,
        part_db_beta_ptr,
        part_db_erase_ptr,
        BT_total,
        H: tl.constexpr,
        M: tl.constexpr,
        STRIDE_WP: tl.constexpr,
        OFF_BETA: tl.constexpr,
        OFF_ERASE: tl.constexpr,
        HALF_H: tl.constexpr,
        COUPLED_H47: tl.constexpr,
        HAS_BE_U: tl.constexpr,
        HAS_PRIOR: tl.constexpr,
        HAS_B_BETA: tl.constexpr,
        HAS_B_ERASE: tl.constexpr,
        HAS_W_BIAS: tl.constexpr,
        HAS_DW: tl.constexpr,
        HAS_DA: tl.constexpr,
        HAS_DA_DC: tl.constexpr,
        HAS_DB_DC: tl.constexpr,
        EPS: tl.constexpr,
        BLOCK_BT: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_M: tl.constexpr,
        HAS_BE_KEY: tl.constexpr = False,
        USE_SOFTERASE: tl.constexpr = False,
        ZERO_ERASE: tl.constexpr = False,
        USE_H47_STEEP_SHIFTED: tl.constexpr = False,
        USE_LEAKY_SILU_SLOT: tl.constexpr = False,
        USE_H47_LEAKY_SILU_SLOT: tl.constexpr = False,
        USE_H47_ANTIJENSEN_DECAY: tl.constexpr = False,
    ):
        """Zero-transpose native band-split write/decay/erase backward (Plan A, Plan B, v6, v7, v8 & v9, 0 spills)."""
        h = tl.program_id(0).to(tl.int64)
        ibt = tl.program_id(1).to(tl.int64)
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M
        bt_base = ibt * BLOCK_BT
        is_hi = h >= HALF_H
        g = tl.where(is_hi, 1, 0).to(tl.int64)
        h_loc = tl.where(is_hi, h - HALF_H, h)
        half_gate: tl.constexpr = HALF_H * M
        inv_m: tl.constexpr = 1.0 / M
        be_stride: tl.constexpr = H if ZERO_ERASE else 2 * H

        wp_base = wp_ptr + (g * BT_total) * STRIDE_WP
        dwp_base = dwp_ptr + (g * BT_total) * STRIDE_WP
        dtd_base = dtd_ptr + (g * BT_total) * half_gate
        if USE_H47_ANTIJENSEN_DECAY:
            td_in_base = td_in_ptr + (g * BT_total) * half_gate
            prior_h = tl.load(prior_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            floor_h = tl.load(floor_ptr + h_loc * M + offs_m, mask=mask_m & is_hi, other=0.0).to(
                tl.float32
            )
            prior_eff_h = tl.maximum(prior_h, floor_h)
            forget_prior_h = tl.sigmoid(-prior_eff_h)
            prior_grad_mask_h = tl.where(
                prior_h > floor_h, 1.0, tl.where(prior_h == floor_h, 0.5, 0.0)
            )

        if HAS_W_BIAS:
            wb = tl.load(wb_ptr + h * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            acc_dwbias = tl.zeros([BLOCK_M], dtype=tl.float32)
        if HAS_PRIOR:
            acc_dprior = tl.zeros([BLOCK_M], dtype=tl.float32)
        b_beta_h = tl.load(b_beta_ptr + h).to(tl.float32) if HAS_B_BETA else 0.0
        b_erase_h = tl.load(b_erase_ptr + h).to(tl.float32) if (HAS_B_ERASE and (not ZERO_ERASE)) else 0.0
        acc_db_beta = 0.0
        acc_db_erase = 0.0

        if COUPLED_H47 and (not ZERO_ERASE):
            rep_s = tl.load(rep_s_ptr + h_loc, mask=is_hi, other=0.0).to(tl.float32)
            rep_sig = tl.sigmoid(rep_s)
            acc_drep_m = tl.zeros([BLOCK_M], dtype=tl.float32)

        for k in range(0, BLOCK_BT, STEP_ROWS):
            offs_bt = bt_base + k + tl.arange(0, STEP_ROWS)
            mask_bt = offs_bt < BT_total
            mask_rm = mask_bt[:, None] & mask_m[None, :]
            rows = offs_bt * H + h
            out_offs = rows[:, None] * M + offs_m[None, :]
            wp_wg_offs = offs_bt[:, None] * STRIDE_WP + h_loc * M + offs_m[None, :]
            td_offs = offs_bt[:, None] * half_gate + h_loc * M + offs_m[None, :]

            wg = tl.load(wp_base + wp_wg_offs, mask=mask_rm, other=0.0).to(tl.float32)
            if HAS_W_BIAS:
                wg = wg + wb[None, :]
            if USE_LEAKY_SILU_SLOT:
                wg = 0.5 * wg * (1.0 + tl.sigmoid(wg))
            elif USE_H47_LEAKY_SILU_SLOT:
                if is_hi:
                    wg = 0.5 * wg * (1.0 + tl.sigmoid(wg))
            w_mean = tl.sum(tl.where(mask_m[None, :], wg, 0.0), axis=1) * inv_m
            w_c = tl.where(mask_m[None, :], wg - w_mean[:, None], 0.0)
            w_norm = tl.sqrt(tl.sum(w_c * w_c, axis=1))
            w_inv = 1.0 / tl.maximum(w_norm, EPS)
            w_dir = w_c * w_inv[:, None]
            w_dir_sq = w_dir * w_dir

            be_bl_offs = offs_bt * be_stride + h
            wp_bl_offs = offs_bt * STRIDE_WP + OFF_BETA + h_loc
            if HAS_BE_U:
                bl = tl.load(be_u_ptr + be_bl_offs, mask=mask_bt, other=0.0).to(tl.float32) + b_beta_h
                if HAS_BE_KEY:
                    bl = bl + tl.load(wp_base + wp_bl_offs, mask=mask_bt, other=0.0).to(tl.float32)
            else:
                bl = tl.load(wp_base + wp_bl_offs, mask=mask_bt, other=0.0).to(tl.float32) + b_beta_h
            beta = tl.sigmoid(bl)

            if not ZERO_ERASE:
                be_el_offs = offs_bt * be_stride + H + h
                wp_el_offs = offs_bt * STRIDE_WP + OFF_ERASE + h_loc
                if HAS_BE_U:
                    el = tl.load(be_u_ptr + be_el_offs, mask=mask_bt, other=0.0).to(tl.float32) + b_erase_h
                    if HAS_BE_KEY:
                        el = el + tl.load(wp_base + wp_el_offs, mask=mask_bt, other=0.0).to(tl.float32)
                else:
                    el = tl.load(wp_base + wp_el_offs, mask=mask_bt, other=0.0).to(tl.float32) + b_erase_h

                if USE_SOFTERASE:
                    if COUPLED_H47 and USE_H47_STEEP_SHIFTED:
                        if is_hi:
                            z_e = 8.0 * (el - 0.5)
                            alpha_base = 0.125 * (
                                tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                            )
                        else:
                            z_e = 4.0 * el
                            alpha_base = 0.25 * (
                                tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                            )
                    else:
                        z_e = 4.0 * el
                        alpha_base = 0.25 * (
                            tl.maximum(z_e, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(z_e)))
                        )
                else:
                    alpha_base = tl.maximum(el, 0.0)

                if COUPLED_H47:
                    if is_hi:
                        alpha = tl.minimum(alpha_base, 2.5)
                        e_raw = alpha[:, None] * tl.maximum(w_dir_sq * M - 1.5, 0.0)
                    else:
                        alpha = tl.minimum(alpha_base, 2.0)
                        e_raw = (alpha * M)[:, None] * w_dir_sq
                else:
                    alpha = tl.minimum(alpha_base, 2.0)
                    e_raw = (alpha * M)[:, None] * w_dir_sq
                e = tl.minimum(e_raw, 10.0)
                keep = tl.exp(-e)

            if HAS_DA or (HAS_DA_DC and (not is_hi)):
                a = tl.load(a_ptr + out_offs, mask=mask_rm, other=0.0).to(tl.float32)
                if HAS_DA:
                    da = tl.load(da_ptr + out_offs, mask=mask_rm, other=0.0).to(tl.float32)
                else:
                    da = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)
                if HAS_DA_DC:
                    if not is_hi:
                        da = da + (
                            tl.load(
                                da_dc_ptr + offs_bt * HALF_H + h, mask=mask_bt, other=0.0
                            ).to(tl.float32)
                            * inv_m
                        )[:, None]
                if USE_H47_ANTIJENSEN_DECAY:
                    if is_hi:
                        d_hi_in = tl.load(td_in_base + td_offs, mask=mask_rm, other=0.0).to(tl.float32)
                        s_neg = tl.sigmoid(-d_hi_in)
                        f_hi = forget_prior_h[None, :] * (2.0 * s_neg)
                        td_base_hi = 1.0 - f_hi
                        keep_val = 1.0 if ZERO_ERASE else keep
                        a_unclamped = td_base_hi * keep_val
                        d_td_raw = tl.where(
                            (a_unclamped >= 1e-5) & (a_unclamped <= 1.0) & mask_rm, da, 0.0
                        )
                        d_td_base = d_td_raw * keep_val
                        d_td = d_td_base * f_hi * (1.0 - s_neg)
                        tl.store(dtd_base + td_offs, d_td, mask=mask_rm)
                        if HAS_PRIOR:
                            d_p = (
                                d_td_base
                                * f_hi
                                * (1.0 - forget_prior_h[None, :])
                                * prior_grad_mask_h[None, :]
                            )
                            acc_dprior += tl.sum(tl.where(mask_rm, d_p, 0.0), axis=0)
                        if not ZERO_ERASE:
                            d_e_slot = -d_td_raw * a_unclamped
                    else:
                        d_td_raw = tl.where((a > 1e-5) & mask_rm, da, 0.0)
                        if ZERO_ERASE:
                            td_base = tl.minimum(a, 1.0)
                        else:
                            td_base = tl.minimum(a * tl.exp(e), 1.0)
                        d_td = d_td_raw * a * (1.0 - td_base)
                        tl.store(dtd_base + td_offs, d_td, mask=mask_rm)
                        if HAS_PRIOR:
                            acc_dprior += tl.sum(tl.where(mask_rm, d_td, 0.0), axis=0)
                        if not ZERO_ERASE:
                            d_e_slot = -d_td_raw * a
                else:
                    d_td_raw = tl.where((a > 1e-5) & mask_rm, da, 0.0)
                    if ZERO_ERASE:
                        td_base = tl.minimum(a, 1.0)
                    else:
                        td_base = tl.minimum(a * tl.exp(e), 1.0)
                    d_td = d_td_raw * a * (1.0 - td_base)
                    tl.store(dtd_base + td_offs, d_td, mask=mask_rm)
                    if HAS_PRIOR:
                        acc_dprior += tl.sum(tl.where(mask_rm, d_td, 0.0), axis=0)
                    if not ZERO_ERASE:
                        d_e_slot = -d_td_raw * a
            else:
                tl.store(
                    dtd_base + td_offs,
                    tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32),
                    mask=mask_rm,
                )
                if not ZERO_ERASE:
                    d_e_slot = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)

            if HAS_DW or (HAS_DB_DC and (not is_hi)):
                if HAS_DW:
                    dw = tl.load(dw_ptr + out_offs, mask=mask_rm, other=0.0).to(tl.float32)
                    dw_dot_wdir = dw * w_dir
                    d_beta = tl.sum(tl.where(mask_rm, dw_dot_wdir, 0.0), axis=1)
                    if COUPLED_H47 and (not ZERO_ERASE):
                        if is_hi:
                            omk = 1.0 - keep
                            d_w_dir = dw * (beta[:, None] + rep_sig * omk)
                            d_e_slot = d_e_slot + dw_dot_wdir * (rep_sig * keep)
                            acc_drep_m += tl.sum(
                                tl.where(mask_rm, dw_dot_wdir * omk, 0.0), axis=0
                            )
                        else:
                            d_w_dir = dw * beta[:, None]
                    else:
                        d_w_dir = dw * beta[:, None]
                else:
                    d_beta = tl.zeros([STEP_ROWS], dtype=tl.float32)
                    d_w_dir = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)
                if HAS_DB_DC:
                    if not is_hi:
                        d_beta = d_beta + tl.load(
                            db_dc_ptr + offs_bt * HALF_H + h, mask=mask_bt, other=0.0
                        ).to(tl.float32)
                d_bl = d_beta * beta * (1.0 - beta)
                if HAS_BE_U:
                    tl.store(dbe_u_ptr + be_bl_offs, d_bl, mask=mask_bt)
                if HAS_BE_KEY or (not HAS_BE_U):
                    tl.store(dwp_base + wp_bl_offs, d_bl, mask=mask_bt)
                if HAS_B_BETA:
                    acc_db_beta += tl.sum(tl.where(mask_bt, d_bl, 0.0), axis=0)
            else:
                z_bl = tl.zeros([STEP_ROWS], dtype=tl.float32)
                if HAS_BE_U:
                    tl.store(dbe_u_ptr + be_bl_offs, z_bl, mask=mask_bt)
                if HAS_BE_KEY or (not HAS_BE_U):
                    tl.store(dwp_base + wp_bl_offs, z_bl, mask=mask_bt)
                d_w_dir = tl.zeros([STEP_ROWS, BLOCK_M], dtype=tl.float32)

            if not ZERO_ERASE:
                d_e_raw = tl.where((e_raw < 10.0) & mask_rm, d_e_slot, 0.0)
                if COUPLED_H47:
                    if is_hi:
                        sp_active = (w_dir_sq * M > 1.5) & mask_rm
                        d_alpha = tl.sum(d_e_raw * tl.maximum(w_dir_sq * M - 1.5, 0.0), axis=1)
                        if USE_SOFTERASE:
                            sig_el = (
                                tl.sigmoid(8.0 * (el - 0.5))
                                if USE_H47_STEEP_SHIFTED
                                else tl.sigmoid(4.0 * el)
                            )
                            d_el = tl.where(alpha_base < 2.5, d_alpha * sig_el, 0.0)
                        else:
                            d_el = tl.where((el > 0.0) & (el < 2.5), d_alpha, 0.0)
                        d_w_dir = d_w_dir + tl.where(
                            sp_active, d_e_raw * (2.0 * alpha * M)[:, None] * w_dir, 0.0
                        )
                    else:
                        d_alpha = tl.sum(d_e_raw * w_dir_sq, axis=1) * M
                        if USE_SOFTERASE:
                            d_el = tl.where(alpha_base < 2.0, d_alpha * tl.sigmoid(4.0 * el), 0.0)
                        else:
                            d_el = tl.where((el > 0.0) & (el < 2.0), d_alpha, 0.0)
                        d_w_dir = d_w_dir + d_e_raw * (2.0 * alpha * M)[:, None] * w_dir
                else:
                    d_alpha = tl.sum(d_e_raw * w_dir_sq, axis=1) * M
                    if USE_SOFTERASE:
                        d_el = tl.where(alpha_base < 2.0, d_alpha * tl.sigmoid(4.0 * el), 0.0)
                    else:
                        d_el = tl.where((el > 0.0) & (el < 2.0), d_alpha, 0.0)
                    d_w_dir = d_w_dir + d_e_raw * (2.0 * alpha * M)[:, None] * w_dir

                if HAS_BE_U:
                    tl.store(dbe_u_ptr + be_el_offs, d_el, mask=mask_bt)
                if HAS_BE_KEY or (not HAS_BE_U):
                    tl.store(dwp_base + wp_el_offs, d_el, mask=mask_bt)
                if HAS_B_ERASE:
                    acc_db_erase += tl.sum(tl.where(mask_bt, d_el, 0.0), axis=0)

            dot_dw_wc = tl.sum(d_w_dir * w_c, axis=1)
            w_proj = tl.where(w_norm > EPS, dot_dw_wc * (w_inv * w_inv), 0.0)
            d_wc = tl.where(
                mask_m[None, :], w_inv[:, None] * (d_w_dir - w_c * w_proj[:, None]), 0.0
            )
            d_wg = d_wc - (tl.sum(d_wc, axis=1) * inv_m)[:, None]
            if USE_LEAKY_SILU_SLOT:
                wg_raw = tl.load(wp_base + wp_wg_offs, mask=mask_rm, other=0.0).to(tl.float32)
                if HAS_W_BIAS:
                    wg_raw = wg_raw + wb[None, :]
                sig_w = tl.sigmoid(wg_raw)
                d_wg = d_wg * (0.5 + 0.5 * sig_w * (1.0 + wg_raw * (1.0 - sig_w)))
            elif USE_H47_LEAKY_SILU_SLOT:
                if is_hi:
                    wg_raw = tl.load(wp_base + wp_wg_offs, mask=mask_rm, other=0.0).to(tl.float32)
                    if HAS_W_BIAS:
                        wg_raw = wg_raw + wb[None, :]
                    sig_w = tl.sigmoid(wg_raw)
                    d_wg = d_wg * (0.5 + 0.5 * sig_w * (1.0 + wg_raw * (1.0 - sig_w)))
            tl.store(dwp_base + wp_wg_offs, d_wg, mask=mask_rm)
            if HAS_W_BIAS:
                acc_dwbias += tl.sum(tl.where(mask_rm, d_wg, 0.0), axis=0)

        if HAS_PRIOR:
            tl.store(part_dprior_ptr + (ibt * H + h) * M + offs_m, acc_dprior, mask=mask_m)
        if HAS_W_BIAS:
            tl.store(part_dwbias_ptr + (ibt * H + h) * M + offs_m, acc_dwbias, mask=mask_m)
        if HAS_B_BETA:
            tl.store(part_db_beta_ptr + ibt * H + h, acc_db_beta)
        if HAS_B_ERASE and (not ZERO_ERASE):
            tl.store(part_db_erase_ptr + ibt * H + h, acc_db_erase)
        if COUPLED_H47 and (not ZERO_ERASE):
            if is_hi:
                d_rep_val = (
                    tl.sum(tl.where(mask_m, acc_drep_m, 0.0), axis=0)
                    * rep_sig
                    * (1.0 - rep_sig)
                )
                tl.store(part_drep_ptr + ibt * HALF_H + h_loc, d_rep_val)

    @triton.jit
    def _short_dc_chunk_reduce_fast_fwd_kernel(
        a_dc_ptr,
        b_dc_ptr,
        wv_ptr,
        chunk_p_ptr,
        chunk_s_ptr,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        NT,
        HALF_H: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fast Phase 1 fwd: consumes precomputed (a_dc, b_dc) directly (NO 64 MiB td read)."""
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh // HALF_H
        h = bh % HALF_H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        p_acc = 1.0
        s_acc = tl.zeros([BLOCK_D], dtype=tl.float32)
        for k in range(chunk_len):
            t = t_start + k
            row_h = (b * T + t) * H + h
            row_s = (b * T + t) * HALF_H + h
            a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
            b_t = tl.load(b_dc_ptr + row_s).to(tl.float32)
            v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            p_acc = p_acc * a_t
            s_acc = a_t * s_acc + b_t * v_t

        tl.store(chunk_p_ptr + bh * NT + c, p_acc)
        tl.store(chunk_s_ptr + (bh * NT + c) * D + offs_d, s_acc, mask=mask_d)

    @triton.jit
    def _short_dc_apply_rmsnorm_energy_fwd_kernel(
        states_ptr,
        a_dc_ptr,
        b_dc_ptr,
        wv_ptr,
        gl_ptr,
        h_ckpt_ptr,
        gn_w_ptr,
        norm_out_ptr,
        e_out_ptr,
        rstd_ptr,
        rmse_ptr,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        NT,
        eps,
        HALF_H: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused single-pass short-DC replay + subtraction + Soft-RMSNorm + log1p(rms) energy."""
        bh_all = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh_all // H
        h = bh_all % H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(gn_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        inv_d: tl.constexpr = 1.0 / D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        if h < HALF_H:
            bh_s = b * HALF_H + h
            dc = tl.load(
                h_ckpt_ptr + (bh_s * NT + c) * D + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            for k in range(chunk_len):
                t = t_start + k
                row_h = (b * T + t) * H + h
                row_s = (b * T + t) * HALF_H + h
                s_t = tl.load(
                    states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                ).to(tl.float32)
                a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
                b_t = tl.load(b_dc_ptr + row_s).to(tl.float32)
                v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
                gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0

                if READ_BEFORE_WRITE:
                    s_sub = s_t - gamma_t * dc
                    dc = a_t * dc + b_t * v_t
                else:
                    dc = a_t * dc + b_t * v_t
                    s_sub = s_t - gamma_t * dc

                mean_sq = tl.sum(tl.where(mask_d, s_sub * s_sub, 0.0), axis=0) * inv_d
                rstd = tl.rsqrt(mean_sq + eps)
                normed = (s_sub * rstd) * w
                rms_e = tl.sqrt(mean_sq + 1e-6)
                e_hit = tl.log(1.0 + rms_e)

                tl.store(norm_out_ptr + row_h * D + offs_d, normed, mask=mask_d)
                tl.store(e_out_ptr + row_h, e_hit)
                tl.store(rstd_ptr + row_h, rstd)
                tl.store(rmse_ptr + row_h, rms_e)
        else:
            for k in range(chunk_len):
                t = t_start + k
                row_h = (b * T + t) * H + h
                s_t = tl.load(
                    states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                ).to(tl.float32)
                mean_sq = tl.sum(tl.where(mask_d, s_t * s_t, 0.0), axis=0) * inv_d
                rstd = tl.rsqrt(mean_sq + eps)
                normed = (s_t * rstd) * w
                rms_e = tl.sqrt(mean_sq + 1e-6)
                e_hit = tl.log(1.0 + rms_e)

                tl.store(norm_out_ptr + row_h * D + offs_d, normed, mask=mask_d)
                tl.store(e_out_ptr + row_h, e_hit)
                tl.store(rstd_ptr + row_h, rstd)
                tl.store(rmse_ptr + row_h, rms_e)

    @triton.jit
    def _short_dc_rmsnorm_energy_bwd_p1_kernel(
        states_ptr,
        a_dc_ptr,
        b_dc_ptr,
        wv_ptr,
        gl_ptr,
        h_ckpt_ptr,
        gn_w_ptr,
        rstd_ptr,
        rmse_ptr,
        dnorm_ptr,
        de_ptr,
        dstates_ptr,
        chunk_buf_ptr,
        d_state_chunk_ptr,
        part_dw_ptr,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        NT,
        HALF_H: tl.constexpr,
        HAS_DNORM: tl.constexpr,
        HAS_DE: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused bwd Phase 1: replay dc into chunk_buf + RMSNorm/Energy bwd -> d_states + d_state_chunk."""
        bh_all = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh_all // H
        h = bh_all % H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        w = tl.load(gn_w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        inv_d: tl.constexpr = 1.0 / D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)

        if h < HALF_H:
            bh_s = b * HALF_H + h
            buf_base = chunk_buf_ptr + ((bh_s * NT + c) * BT) * D
            dc = tl.load(
                h_ckpt_ptr + (bh_s * NT + c) * D + offs_d, mask=mask_d, other=0.0
            ).to(tl.float32)
            for k in range(chunk_len):
                t = t_start + k
                row_h = (b * T + t) * H + h
                row_s = (b * T + t) * HALF_H + h
                tl.store(buf_base + k * D + offs_d, dc, mask=mask_d)

                a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
                b_t = tl.load(b_dc_ptr + row_s).to(tl.float32)
                v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                if HAS_DNORM or HAS_DE:
                    s_pre = tl.load(
                        states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                    ).to(tl.float32)
                    gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
                    gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0
                    if READ_BEFORE_WRITE:
                        s_sub = s_pre - gamma_t * dc
                        dc = a_t * dc + b_t * v_t
                    else:
                        dc = a_t * dc + b_t * v_t
                        s_sub = s_pre - gamma_t * dc

                    rstd = tl.load(rstd_ptr + row_h).to(tl.float32)
                    if HAS_DNORM:
                        d_norm = tl.load(
                            dnorm_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        x_hat = s_sub * rstd
                        acc_dw += tl.where(mask_d, d_norm * x_hat, 0.0)
                        d_x_hat = d_norm * w
                        c_row = tl.sum(tl.where(mask_d, d_x_hat * x_hat, 0.0), axis=0) * inv_d
                        d_s = rstd * (d_x_hat - x_hat * c_row)
                    else:
                        d_s = tl.zeros([BLOCK_D], dtype=tl.float32)
                    if HAS_DE:
                        d_e = tl.load(de_ptr + row_h).to(tl.float32)
                        rms_e = tl.load(rmse_ptr + row_h).to(tl.float32)
                        e_scale = d_e / (D * rms_e * (1.0 + rms_e))
                        d_s = d_s + e_scale * s_sub
                    tl.store(dstates_ptr + row_h * D + offs_d, d_s, mask=mask_d)
                else:
                    dc = a_t * dc + b_t * v_t

            tl.debug_barrier()
            ds = tl.zeros([BLOCK_D], dtype=tl.float32)
            if HAS_DNORM or HAS_DE:
                for rev_k in range(chunk_len):
                    t = t_end - 1 - rev_k
                    row_h = (b * T + t) * H + h
                    row_s = (b * T + t) * HALF_H + h
                    a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
                    gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
                    gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0
                    dy_t = tl.load(
                        dstates_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                    ).to(tl.float32)
                    if READ_BEFORE_WRITE:
                        ds = a_t * ds - gamma_t * dy_t
                    else:
                        ds = a_t * (ds - gamma_t * dy_t)
            tl.store(d_state_chunk_ptr + (bh_s * NT + c) * D + offs_d, ds, mask=mask_d)
        else:
            if HAS_DNORM or HAS_DE:
                for k in range(chunk_len):
                    t = t_start + k
                    row_h = (b * T + t) * H + h
                    s_t = tl.load(
                        states_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                    ).to(tl.float32)
                    rstd = tl.load(rstd_ptr + row_h).to(tl.float32)
                    if HAS_DNORM:
                        d_norm = tl.load(
                            dnorm_ptr + row_h * D + offs_d, mask=mask_d, other=0.0
                        ).to(tl.float32)
                        x_hat = s_t * rstd
                        acc_dw += tl.where(mask_d, d_norm * x_hat, 0.0)
                        d_x_hat = d_norm * w
                        c_row = tl.sum(tl.where(mask_d, d_x_hat * x_hat, 0.0), axis=0) * inv_d
                        d_s = rstd * (d_x_hat - x_hat * c_row)
                    else:
                        d_s = tl.zeros([BLOCK_D], dtype=tl.float32)
                    if HAS_DE:
                        d_e = tl.load(de_ptr + row_h).to(tl.float32)
                        rms_e = tl.load(rmse_ptr + row_h).to(tl.float32)
                        e_scale = d_e / (D * rms_e * (1.0 + rms_e))
                        d_s = d_s + e_scale * s_t
                    tl.store(dstates_ptr + row_h * D + offs_d, d_s, mask=mask_d)

        tl.store(part_dw_ptr + (bh_all * NT + c) * D + offs_d, acc_dw, mask=mask_d)

    @triton.jit
    def _short_dc_bwd_grad_fast_kernel(
        a_dc_ptr,
        b_dc_ptr,
        wv_ptr,
        gl_ptr,
        dh_end_ptr,
        chunk_buf_ptr,
        dy_ptr,
        d_a_dc_ptr,
        d_b_dc_ptr,
        d_wv_ptr,
        d_gl_ptr,
        T,
        H: tl.constexpr,
        D: tl.constexpr,
        NT,
        HALF_H: tl.constexpr,
        HAS_GRAD_Y: tl.constexpr,
        ADD_TO_DV: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fast Phase 3 bwd: reuses chunk_buf from Phase 1, outputs (d_a_dc, d_b_dc, d_gl), in-place += d_wv."""
        bh = tl.program_id(0).to(tl.int64)
        c = tl.program_id(1).to(tl.int64)
        b = bh // HALF_H
        h = bh % HALF_H

        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D

        t_start = c * BT
        t_end = tl.minimum(t_start + BT, T)
        chunk_len = t_end - t_start

        buf_base = chunk_buf_ptr + ((bh * NT + c) * BT) * D
        ds = tl.load(dh_end_ptr + (bh * NT + c) * D + offs_d, mask=mask_d, other=0.0).to(
            tl.float32
        )

        for rev_k in range(chunk_len):
            k = chunk_len - 1 - rev_k
            t = t_start + k
            row_h = (b * T + t) * H + h
            row_s = (b * T + t) * HALF_H + h

            s_prev = tl.load(buf_base + k * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            a_t = tl.load(a_dc_ptr + row_s).to(tl.float32)
            b_t = tl.load(b_dc_ptr + row_s).to(tl.float32)
            v_t = tl.load(wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(tl.float32)
            gl_t = tl.load(gl_ptr + row_s).to(tl.float32)
            gamma_t = 2.0 * tl.sigmoid(2.0 * gl_t) - 1.0
            if HAS_GRAD_Y:
                dy_t = tl.load(dy_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
            else:
                dy_t = tl.zeros([BLOCK_D], dtype=tl.float32)

            if READ_BEFORE_WRITE:
                d_a_t = tl.sum(tl.where(mask_d, ds * s_prev, 0.0), axis=0)
                d_b_t = tl.sum(tl.where(mask_d, ds * v_t, 0.0), axis=0)
                d_v_t = ds * b_t
                d_gamma_t = -tl.sum(tl.where(mask_d, dy_t * s_prev, 0.0), axis=0)
                ds = a_t * ds - gamma_t * dy_t
            else:
                s_curr = a_t * s_prev + b_t * v_t
                d_gamma_t = -tl.sum(tl.where(mask_d, dy_t * s_curr, 0.0), axis=0)
                ds = ds - gamma_t * dy_t
                d_a_t = tl.sum(tl.where(mask_d, ds * s_prev, 0.0), axis=0)
                d_b_t = tl.sum(tl.where(mask_d, ds * v_t, 0.0), axis=0)
                d_v_t = ds * b_t
                ds = a_t * ds

            d_gl_t = d_gamma_t * (1.0 - gamma_t * gamma_t)
            tl.store(d_gl_ptr + row_s, d_gl_t)
            tl.store(d_a_dc_ptr + row_s, d_a_t)
            tl.store(d_b_dc_ptr + row_s, d_b_t)
            if ADD_TO_DV:
                cur_dv = tl.load(d_wv_ptr + row_h * D + offs_d, mask=mask_d, other=0.0).to(
                    tl.float32
                )
                tl.store(d_wv_ptr + row_h * D + offs_d, cur_dv + d_v_t, mask=mask_d)
            else:
                tl.store(d_wv_ptr + row_h * D + offs_d, d_v_t, mask=mask_d)

    @triton.jit
    def _add3_silu_fwd_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        sum_out_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Fused 3-way add + SiLU: s = a + b + c; out = s * sigmoid(s)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        a = tl.load(a_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        c = tl.load(c_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        s = a + b + c
        out = s * tl.sigmoid(s)
        tl.store(sum_out_ptr + offs, s, mask=mask)
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _add3_silu_bwd_kernel(
        sum_ptr,
        dout_ptr,
        ds_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        s = tl.load(sum_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(s)
        ds = dy * sig * (1.0 + s * (1.0 - sig))
        tl.store(ds_ptr + offs, ds, mask=mask)

    @triton.jit
    def _silu_fwd_kernel(
        x_ptr,
        out_ptr,
        scale_ptr,
        n_elements,
        HAS_SCALE: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = x * tl.sigmoid(x)
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            out = out * s
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _silu_bwd_recomp_kernel(
        x_ptr,
        dout_ptr,
        scale_ptr,
        dx_ptr,
        y_recomp_ptr,
        part_ds_ptr,
        n_elements,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused SiLU backward + recompute y = s * silu(x) + zero-atomic partial ds."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_raw = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(x)
        y = x * sig
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            dy = dy_raw * s
            y_out = y * s
        else:
            dy = dy_raw
            y_out = y
        dx = dy * sig * (1.0 + x * (1.0 - sig))
        tl.store(dx_ptr + offs, dx, mask=mask)
        tl.store(y_recomp_ptr + offs, y_out, mask=mask)
        if COMPUTE_DS:
            ds_part = tl.sum(tl.where(mask, dy_raw * y, 0.0), axis=0)
            tl.store(part_ds_ptr + pid, ds_part)

    @triton.jit
    def _sigmoid_mul_bwd_recomp_kernel(
        og_ptr,
        x_ptr,
        dout_ptr,
        scale_ptr,
        dog_ptr,
        dx_ptr,
        y_recomp_ptr,
        part_ds_ptr,
        n_elements,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Fused sigmoid_mul backward + recompute y = s * sigmoid(og) * x + zero-atomic partial ds."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        og = tl.load(og_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        x = tl.load(x_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy_raw = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(og)
        y = x * g
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            dy = dy_raw * s
            y_out = y * s
        else:
            dy = dy_raw
            y_out = y
        tl.store(dx_ptr + offs, dy * g, mask=mask)
        tl.store(dog_ptr + offs, dy * y * (1.0 - g), mask=mask)
        tl.store(y_recomp_ptr + offs, y_out, mask=mask)
        if COMPUTE_DS:
            ds_part = tl.sum(tl.where(mask, dy_raw * y, 0.0), axis=0)
            tl.store(part_ds_ptr + pid, ds_part)

    @triton.jit
    def _coord_content_norm_gate_fwd_kernel(
        x_ptr,
        cg_ptr,
        w_ptr,
        scale_ptr,
        out_ptr,
        rstd_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        IS_HEAD_GATE: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Iris-1C-v7 forward: y = s * sigmoid(cg) * SoftRMSNorm(SiLU(x), w, eps) (0 spills)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < n_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]
        inv_d: tl.constexpr = 1.0 / D

        x = tl.load(x_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        u = x * tl.sigmoid(x)
        mean_sq = tl.sum(tl.where(mask_rd, u * u, 0.0), axis=1) * inv_d
        rstd = tl.rsqrt(mean_sq + eps)
        tl.store(rstd_ptr + offs_r, rstd, mask=mask_r)

        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        if IS_HEAD_GATE:
            cg = tl.load(cg_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            g = tl.sigmoid(cg)[:, None]
        else:
            cg = tl.load(cg_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            g = tl.sigmoid(cg)

        y = g * u * rstd[:, None] * w[None, :]
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            y = y * s
        tl.store(out_ptr + offs_rd, y, mask=mask_rd)

    @triton.jit
    def _coord_content_norm_gate_bwd_recomp_kernel(
        x_ptr,
        cg_ptr,
        w_ptr,
        rstd_ptr,
        dout_ptr,
        scale_ptr,
        dx_ptr,
        dcg_ptr,
        y_recomp_ptr,
        part_dw_ptr,
        part_ds_ptr,
        n_rows,
        D: tl.constexpr,
        IS_HEAD_GATE: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Iris-1C-v7 backward + recompute y + zero-atomic partial (dw, ds) (0 spills)."""
        bid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d: tl.constexpr = 1.0 / D

        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        s = tl.load(scale_ptr).to(tl.float32) if HAS_SCALE else 1.0
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        acc_ds = 0.0

        row_base = bid * ROWS_PER_BLOCK
        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < n_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            x = tl.load(x_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            r = tl.load(rstd_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            dy_raw = tl.load(dout_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)

            sig_x = tl.sigmoid(x)
            u = x * sig_x
            n = u * r[:, None]
            nw = n * w[None, :]

            if IS_HEAD_GATE:
                cg = tl.load(cg_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
                g_1d = tl.sigmoid(cg)
                g = g_1d[:, None]
            else:
                cg = tl.load(cg_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
                g = tl.sigmoid(cg)

            y_unscaled = g * nw
            if HAS_SCALE:
                y_out = y_unscaled * s
                dy_u = dy_raw * s
            else:
                y_out = y_unscaled
                dy_u = dy_raw

            tl.store(y_recomp_ptr + offs_rd, y_out, mask=mask_rd)
            if COMPUTE_DS:
                acc_ds = acc_ds + tl.sum(
                    tl.sum(tl.where(mask_rd, dy_raw * y_unscaled, 0.0), axis=1), axis=0
                )

            if IS_HEAD_GATE:
                d_g = tl.sum(tl.where(mask_rd, dy_u * nw, 0.0), axis=1)
                tl.store(dcg_ptr + offs_r, d_g * g_1d * (1.0 - g_1d), mask=mask_r)
            else:
                tl.store(dcg_ptr + offs_rd, dy_u * nw * g * (1.0 - g), mask=mask_rd)

            acc_dw = acc_dw + tl.sum(tl.where(mask_rd, dy_u * g * n, 0.0), axis=0)

            d_n = dy_u * g * w[None, :]
            dot = tl.sum(tl.where(mask_rd, d_n * u, 0.0), axis=1)
            d_u = r[:, None] * d_n - (r * r * r * inv_d * dot)[:, None] * u
            d_x = d_u * sig_x * (1.0 + x * (1.0 - sig_x))
            tl.store(dx_ptr + offs_rd, d_x, mask=mask_rd)

        tl.store(part_dw_ptr + bid * D + offs_d, acc_dw, mask=mask_d)
        if COMPUTE_DS:
            tl.store(part_ds_ptr + bid, acc_ds)

    @triton.jit
    def _content_norm_agree_fwd_kernel(
        ctx_ptr,
        ns_ptr,
        w_ptr,
        nc_out_ptr,
        chc_out_ptr,
        rstd_ptr,
        n_rows,
        D: tl.constexpr,
        eps,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fused Iris-1C-v8 forward: norm_ctx = SoftRMSNorm(SiLU(ctx), w, eps) and c_hc = mean_d(ns * norm_ctx)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < n_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]
        inv_d: tl.constexpr = 1.0 / D

        x = tl.load(ctx_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        ns = tl.load(ns_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)

        u = x * tl.sigmoid(x)
        mean_sq = tl.sum(tl.where(mask_rd, u * u, 0.0), axis=1) * inv_d
        rstd = tl.rsqrt(mean_sq + eps)
        nc = (u * rstd[:, None]) * w[None, :]
        chc = tl.sum(tl.where(mask_rd, ns * nc, 0.0), axis=1) * inv_d

        tl.store(nc_out_ptr + offs_rd, nc, mask=mask_rd)
        tl.store(chc_out_ptr + offs_r, chc, mask=mask_r)
        tl.store(rstd_ptr + offs_r, rstd, mask=mask_r)

    @triton.jit
    def _content_norm_agree_bwd_kernel(
        ctx_ptr,
        ns_ptr,
        w_ptr,
        rstd_ptr,
        dnc_ptr,
        dchc_ptr,
        dctx_ptr,
        dns_ptr,
        part_dw_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_DNC: tl.constexpr,
        HAS_DCHC: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Deterministic zero-spill backward for fused SoftRMSNorm(SiLU(ctx)) + c_hc agreement."""
        bid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        inv_d: tl.constexpr = 1.0 / D

        w = tl.load(w_ptr + offs_d, mask=mask_d, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_D], dtype=tl.float32)
        row_base = bid * ROWS_PER_BLOCK

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < n_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            x = tl.load(ctx_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            ns = tl.load(ns_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            r = tl.load(rstd_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

            sig_x = tl.sigmoid(x)
            u = x * sig_x
            n = u * r[:, None]
            nc = n * w[None, :]

            if HAS_DNC:
                d_nc = tl.load(dnc_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            else:
                d_nc = tl.zeros([STEP_ROWS, BLOCK_D], dtype=tl.float32)

            if HAS_DCHC:
                dc_s = tl.load(dchc_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32) * inv_d
                d_nc = d_nc + dc_s[:, None] * ns
                d_ns = dc_s[:, None] * nc
            else:
                d_ns = tl.zeros([STEP_ROWS, BLOCK_D], dtype=tl.float32)
            tl.store(dns_ptr + offs_rd, d_ns, mask=mask_rd)

            acc_dw = acc_dw + tl.sum(tl.where(mask_rd, d_nc * n, 0.0), axis=0)
            d_n = d_nc * w[None, :]
            dot = tl.sum(tl.where(mask_rd, d_n * u, 0.0), axis=1)
            d_u = r[:, None] * d_n - (r * r * r * inv_d * dot)[:, None] * u
            d_x = d_u * sig_x * (1.0 + x * (1.0 - sig_x))
            tl.store(dctx_ptr + offs_rd, d_x, mask=mask_rd)

        tl.store(part_dw_ptr + bid * D + offs_d, acc_dw, mask=mask_d)

    @triton.jit
    def _sigmoid_head_bias_mul_fwd_kernel(
        og_ptr,
        og_skip_ptr,
        ns_ptr,
        scale_ptr,
        out_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill forward: y[r, d] = s * sigmoid(og[r, d] + og_skip[r]) * ns[r, d]."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < n_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]

        og = tl.load(og_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        ogs = tl.load(og_skip_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        ns = tl.load(ns_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        y = tl.sigmoid(og + ogs[:, None]) * ns
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            y = y * s
        tl.store(out_ptr + offs_rd, y, mask=mask_rd)

    @triton.jit
    def _sigmoid_head_bias_mul_bwd_recomp_kernel(
        og_ptr,
        og_skip_ptr,
        ns_ptr,
        dout_ptr,
        scale_ptr,
        dog_ptr,
        dog_skip_ptr,
        dns_ptr,
        y_recomp_ptr,
        part_ds_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward + recompute for head-biased sigmoid(og + og_skip) * ns."""
        bid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s = tl.load(scale_ptr).to(tl.float32) if HAS_SCALE else 1.0
        acc_ds = 0.0
        row_base = bid * ROWS_PER_BLOCK

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < n_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            og = tl.load(og_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            ogs = tl.load(og_skip_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            ns = tl.load(ns_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            dy_raw = tl.load(dout_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)

            g = tl.sigmoid(og + ogs[:, None])
            y_unscaled = ns * g
            if HAS_SCALE:
                y_out = y_unscaled * s
                dy = dy_raw * s
            else:
                y_out = y_unscaled
                dy = dy_raw

            d_og = dy * y_unscaled * (1.0 - g)
            d_ogs = tl.sum(tl.where(mask_rd, d_og, 0.0), axis=1)

            tl.store(dns_ptr + offs_rd, dy * g, mask=mask_rd)
            tl.store(dog_ptr + offs_rd, d_og, mask=mask_rd)
            tl.store(dog_skip_ptr + offs_r, d_ogs, mask=mask_r)
            tl.store(y_recomp_ptr + offs_rd, y_out, mask=mask_rd)
            if COMPUTE_DS:
                acc_ds = acc_ds + tl.sum(
                    tl.sum(tl.where(mask_rd, dy_raw * y_unscaled, 0.0), axis=1), axis=0
                )

        if COMPUTE_DS:
            tl.store(part_ds_ptr + bid, acc_ds)

    @triton.jit
    def _head_sigmoid_mul_fwd_kernel(
        cg_ptr,
        nc_ptr,
        scale_ptr,
        out_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill forward: y[r, d] = s * sigmoid(cg[r]) * nc[r, d]."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < n_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]

        cg = tl.load(cg_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        nc = tl.load(nc_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        y = tl.sigmoid(cg)[:, None] * nc
        if HAS_SCALE:
            s = tl.load(scale_ptr).to(tl.float32)
            y = y * s
        tl.store(out_ptr + offs_rd, y, mask=mask_rd)

    @triton.jit
    def _head_sigmoid_mul_bwd_recomp_kernel(
        cg_ptr,
        nc_ptr,
        dout_ptr,
        scale_ptr,
        dcg_ptr,
        dnc_ptr,
        y_recomp_ptr,
        part_ds_ptr,
        n_rows,
        D: tl.constexpr,
        HAS_SCALE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward + recompute for head-gated sigmoid(cg) * nc."""
        bid = tl.program_id(0).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        mask_d = offs_d < D
        s = tl.load(scale_ptr).to(tl.float32) if HAS_SCALE else 1.0
        acc_ds = 0.0
        row_base = bid * ROWS_PER_BLOCK

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < n_rows
            mask_rd = mask_r[:, None] & mask_d[None, :]
            offs_rd = offs_r[:, None] * D + offs_d[None, :]

            cg = tl.load(cg_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            nc = tl.load(nc_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
            dy_raw = tl.load(dout_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)

            g = tl.sigmoid(cg)
            y_unscaled = g[:, None] * nc
            if HAS_SCALE:
                y_out = y_unscaled * s
                dy = dy_raw * s
            else:
                y_out = y_unscaled
                dy = dy_raw

            d_g = tl.sum(tl.where(mask_rd, dy * nc, 0.0), axis=1)
            tl.store(dcg_ptr + offs_r, d_g * g * (1.0 - g), mask=mask_r)
            tl.store(dnc_ptr + offs_rd, dy * g[:, None], mask=mask_rd)
            tl.store(y_recomp_ptr + offs_rd, y_out, mask=mask_rd)
            if COMPUTE_DS:
                acc_ds = acc_ds + tl.sum(
                    tl.sum(tl.where(mask_rd, dy_raw * y_unscaled, 0.0), axis=1), axis=0
                )

        if COMPUTE_DS:
            tl.store(part_ds_ptr + bid, acc_ds)

    @triton.jit
    def _ec_bus_ema_fwd_kernel(
        prev_bus_ptr,
        cur_ec_ptr,
        alpha_ptr,
        next_bus_ptr,
        next_ec_in_ptr,
        n_rows,
        E: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill fused cross-layer ec_bus EMA + [cur_ec, next_bus] pack."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_e = tl.arange(0, BLOCK_E)
        mask_r = offs_r < n_rows
        mask_e = offs_e < E
        mask_re = mask_r[:, None] & mask_e[None, :]
        offs_re = offs_r[:, None] * E + offs_e[None, :]

        al = tl.load(alpha_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        a = tl.sigmoid(al)
        pb = tl.load(prev_bus_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
        ce = tl.load(cur_ec_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
        nb = a[None, :] * pb + (1.0 - a[None, :]) * ce

        tl.store(next_bus_ptr + offs_re, nb, mask=mask_re)
        out_base = offs_r[:, None] * (2 * E) + offs_e[None, :]
        tl.store(next_ec_in_ptr + out_base, ce, mask=mask_re)
        tl.store(next_ec_in_ptr + out_base + E, nb, mask=mask_re)

    @triton.jit
    def _ec_bus_ema_bwd_kernel(
        prev_bus_ptr,
        cur_ec_ptr,
        alpha_ptr,
        gnb_ptr,
        gecin_ptr,
        dpb_ptr,
        dce_ptr,
        part_da_ptr,
        n_rows,
        E: tl.constexpr,
        HAS_GNB: tl.constexpr,
        HAS_GECIN: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward for fused ec_bus EMA + [cur_ec, next_bus] pack."""
        bid = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        al = tl.load(alpha_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        a = tl.sigmoid(al)
        one_minus_a = 1.0 - a
        acc_da = tl.zeros([BLOCK_E], dtype=tl.float32)
        row_base = bid * ROWS_PER_BLOCK

        for k in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_base + k + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < n_rows
            mask_re = mask_r[:, None] & mask_e[None, :]
            offs_re = offs_r[:, None] * E + offs_e[None, :]

            pb = tl.load(prev_bus_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            ce = tl.load(cur_ec_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)

            if HAS_GNB:
                g_bus = tl.load(gnb_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            else:
                g_bus = tl.zeros([STEP_ROWS, BLOCK_E], dtype=tl.float32)

            if HAS_GECIN:
                in_base = offs_r[:, None] * (2 * E) + offs_e[None, :]
                g_cur_dir = tl.load(gecin_ptr + in_base, mask=mask_re, other=0.0).to(tl.float32)
                g_bus = g_bus + tl.load(gecin_ptr + in_base + E, mask=mask_re, other=0.0).to(
                    tl.float32
                )
            else:
                g_cur_dir = tl.zeros([STEP_ROWS, BLOCK_E], dtype=tl.float32)

            tl.store(dpb_ptr + offs_re, a[None, :] * g_bus, mask=mask_re)
            tl.store(dce_ptr + offs_re, one_minus_a[None, :] * g_bus + g_cur_dir, mask=mask_re)
            acc_da = acc_da + tl.sum(tl.where(mask_re, g_bus * (pb - ce), 0.0), axis=0)

        tl.store(part_da_ptr + bid * E + offs_e, acc_da, mask=mask_e)

    @triton.jit
    def _add3_strided_fwd_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        out_ptr,
        n_rows,
        stride_a,
        stride_b,
        stride_c,
        C: tl.constexpr,
        HAS_C: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill zero-copy 2-way or 3-way row-strided add: out = a + b (+ c)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < n_rows
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]

        s = tl.load(
            a_ptr + offs_r[:, None] * stride_a + offs_c[None, :], mask=mask_rc, other=0.0
        ).to(tl.float32)
        s = s + tl.load(
            b_ptr + offs_r[:, None] * stride_b + offs_c[None, :], mask=mask_rc, other=0.0
        ).to(tl.float32)
        if HAS_C:
            s = s + tl.load(
                c_ptr + offs_r[:, None] * stride_c + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
        tl.store(out_ptr + offs_r[:, None] * C + offs_c[None, :], s, mask=mask_rc)

    @triton.jit
    def _add2_tanh_fwd_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        out_ptr,
        n_rows,
        stride_a,
        stride_b,
        stride_c,
        R: tl.constexpr,
        HAS_C: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-spill zero-copy fused 2-way or 3-way row-strided add + tanh: out = tanh(a + b (+ c))."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_R)
        mask_r = offs_r < n_rows
        mask_c = offs_c < R
        mask_rc = mask_r[:, None] & mask_c[None, :]

        x = tl.load(
            a_ptr + offs_r[:, None] * stride_a + offs_c[None, :], mask=mask_rc, other=0.0
        ).to(tl.float32)
        x = x + tl.load(
            b_ptr + offs_r[:, None] * stride_b + offs_c[None, :], mask=mask_rc, other=0.0
        ).to(tl.float32)
        if HAS_C:
            x = x + tl.load(
                c_ptr + offs_r[:, None] * stride_c + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
        y = 2.0 * tl.sigmoid(2.0 * x) - 1.0
        tl.store(out_ptr + offs_r[:, None] * R + offs_c[None, :], y, mask=mask_rc)

    @triton.jit
    def _add2_tanh_bwd_kernel(
        y_ptr,
        dy_ptr,
        ds_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        """Zero-spill backward for tanh(a + b): ds = dy * (1 - y^2)."""
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        y = tl.load(y_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(ds_ptr + offs, dy * (1.0 - y * y), mask=mask)

    @triton.jit
    def _add5_silu_fwd_kernel(
        a_ptr,
        b_ptr,
        c_ptr,
        d_ptr,
        e_ptr,
        sum_out_ptr,
        out_ptr,
        n_rows,
        stride_c,
        stride_d,
        stride_e,
        R: tl.constexpr,
        HAS_D: tl.constexpr,
        HAS_E: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        """Zero-spill zero-copy 3/4/5-way row-strided add + SiLU (reuses _add3_silu_bwd_kernel)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_R)
        mask_r = offs_r < n_rows
        mask_c = offs_c < R
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * R + offs_c[None, :]

        s = tl.load(a_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        s = s + tl.load(b_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        s = s + tl.load(
            c_ptr + offs_r[:, None] * stride_c + offs_c[None, :], mask=mask_rc, other=0.0
        ).to(tl.float32)
        if HAS_D:
            s = s + tl.load(
                d_ptr + offs_r[:, None] * stride_d + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
        if HAS_E:
            s = s + tl.load(
                e_ptr + offs_r[:, None] * stride_e + offs_c[None, :], mask=mask_rc, other=0.0
            ).to(tl.float32)
        out = s * tl.sigmoid(s)
        tl.store(sum_out_ptr + offs_rc, s, mask=mask_rc)
        tl.store(out_ptr + offs_rc, out, mask=mask_rc)

    @triton.jit
    def _skip_combine_fwd_kernel(
        cg_up_ptr,
        cur_oc_ptr,
        ec_oc_ptr,
        og_s_out_ptr,
        cg_tot_out_ptr,
        n_rows,
        stride_cur,
        stride_ec,
        H: tl.constexpr,
        HAS_EC: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ):
        """Zero-spill zero-copy symmetric head-skip combiner: og_s = cur_og + ec_og; cg_tot = cg_up + cur_cg + ec_cg."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_h = tl.arange(0, BLOCK_H)
        mask_r = offs_r < n_rows
        mask_h = offs_h < H
        mask_rh = mask_r[:, None] & mask_h[None, :]
        offs_rh = offs_r[:, None] * H + offs_h[None, :]

        cur_base = offs_r[:, None] * stride_cur + offs_h[None, :]
        og_s = tl.load(cur_oc_ptr + cur_base, mask=mask_rh, other=0.0).to(tl.float32)
        cg_t = tl.load(cg_up_ptr + offs_rh, mask=mask_rh, other=0.0).to(tl.float32) + tl.load(
            cur_oc_ptr + cur_base + H, mask=mask_rh, other=0.0
        ).to(tl.float32)
        if HAS_EC:
            ec_base = offs_r[:, None] * stride_ec + offs_h[None, :]
            og_s = og_s + tl.load(ec_oc_ptr + ec_base, mask=mask_rh, other=0.0).to(tl.float32)
            cg_t = cg_t + tl.load(ec_oc_ptr + ec_base + H, mask=mask_rh, other=0.0).to(tl.float32)
        tl.store(og_s_out_ptr + offs_rh, og_s, mask=mask_rh)
        tl.store(cg_tot_out_ptr + offs_rh, cg_t, mask=mask_rh)


class _TritonLinearScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, initial):
        # a: (B, H, T, Da) FP32 contiguous, Da in {1, D}
        # b: (B, H, T, D) FP32 contiguous
        # initial: Optional (B, H, D) FP32 contiguous
        B, H, T, D = b.shape
        broadcast_a = a.shape[-1] == 1
        has_init = initial is not None
        h = torch.empty_like(b)
        dummy = b.new_empty(1)
        block_d = triton.next_power_of_2(D)
        _linear_scan_fwd_kernel[(B * H,)](
            a,
            b,
            initial if has_init else dummy,
            h,
            T,
            D,
            HAS_INIT=has_init,
            BROADCAST_A=broadcast_a,
            BLOCK_D=block_d,
        )
        ctx.broadcast_a = broadcast_a
        ctx.has_init = has_init
        ctx.save_for_backward(a, h, initial if has_init else dummy)
        return h

    @staticmethod
    def backward(ctx, grad_h):
        a, h, init_or_dummy = ctx.saved_tensors
        grad_h = grad_h.float().contiguous()
        B, H, T, D = h.shape
        grad_a = torch.empty_like(a)
        grad_b = torch.empty_like(h)
        grad_init = torch.empty((B, H, D), device=h.device, dtype=torch.float32) if ctx.has_init else h.new_empty(1)
        block_d = triton.next_power_of_2(D)
        _linear_scan_bwd_kernel[(B * H,)](
            a,
            h,
            init_or_dummy,
            grad_h,
            grad_a,
            grad_b,
            grad_init,
            T,
            D,
            HAS_INIT=ctx.has_init,
            BROADCAST_A=ctx.broadcast_a,
            BLOCK_D=block_d,
        )
        return grad_a, grad_b, (grad_init if ctx.has_init else None)


def _multi_slot_block_config(num_slots: int, head_dim: int) -> tuple[int, int, int]:
    block_m = max(16, triton.next_power_of_2(num_slots))
    block_d = max(16, triton.next_power_of_2(head_dim))
    block_elems = block_m * block_d
    if block_elems >= 8192:
        num_warps = 16
    elif block_elems >= 2048:
        num_warps = 8
    else:
        num_warps = 4
    return block_m, block_d, num_warps


def _triton_multi_slot_scan_fwd(
    a: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    v: torch.Tensor,
    initial: torch.Tensor | None,
    read_before_write: bool,
    save_ckpt: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    B, H, T, M = a.shape
    D = v.shape[-1]
    has_init = initial is not None
    chunk_len = _MULTI_SLOT_CHUNK_LEN
    num_chunks = (T + chunk_len - 1) // chunk_len
    y = torch.empty((B, H, T, D), device=v.device, dtype=torch.float32)
    final_state = torch.empty((B, H, M, D), device=v.device, dtype=torch.float32)
    dummy = v.new_empty(1)
    s_ckpt = (
        torch.empty((B * H, num_chunks, M, D), device=v.device, dtype=torch.float32)
        if save_ckpt
        else dummy
    )
    block_m, block_d, num_warps = _multi_slot_block_config(M, D)
    _multi_slot_scan_fwd_kernel[(B * H,)](
        a,
        w,
        r,
        v,
        initial if has_init else dummy,
        y,
        final_state,
        s_ckpt,
        T,
        M,
        D,
        num_chunks,
        CHUNK_LEN=chunk_len,
        HAS_INIT=has_init,
        READ_BEFORE_WRITE=bool(read_before_write),
        SAVE_CKPT=save_ckpt,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return y, final_state, s_ckpt


def _triton_multi_slot_scan_bwd(
    a: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    v: torch.Tensor,
    s_ckpt: torch.Tensor,
    grad_y: torch.Tensor | None,
    grad_final_state: torch.Tensor | None,
    has_init: bool,
    read_before_write: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, H, T, M = a.shape
    D = v.shape[-1]
    chunk_len = _MULTI_SLOT_CHUNK_LEN
    num_chunks = s_ckpt.shape[1]
    buf_len = min(chunk_len, T)

    has_grad_y = grad_y is not None
    has_grad_final = grad_final_state is not None
    dummy = v.new_empty(1)
    gy = grad_y.float().contiguous() if has_grad_y else dummy
    gf = grad_final_state.float().contiguous() if has_grad_final else dummy

    grad_a = torch.empty_like(a)
    grad_w = torch.empty_like(w)
    grad_r = torch.empty_like(r)
    grad_v = torch.empty_like(v)
    grad_init = (
        torch.empty((B, H, M, D), device=v.device, dtype=torch.float32)
        if has_init
        else dummy
    )
    chunk_buf = torch.empty((B * H, buf_len, M, D), device=v.device, dtype=torch.float32)

    block_m, block_d, num_warps = _multi_slot_block_config(M, D)
    _multi_slot_scan_bwd_kernel[(B * H,)](
        a,
        w,
        r,
        v,
        s_ckpt,
        chunk_buf,
        gy,
        gf,
        grad_a,
        grad_w,
        grad_r,
        grad_v,
        grad_init,
        T,
        M,
        D,
        num_chunks,
        buf_len,
        CHUNK_LEN=chunk_len,
        HAS_INIT=has_init,
        HAS_GRAD_Y=has_grad_y,
        HAS_GRAD_FINAL=has_grad_final,
        READ_BEFORE_WRITE=read_before_write,
        BLOCK_M=block_m,
        BLOCK_D=block_d,
        num_warps=num_warps,
    )
    return grad_a, grad_w, grad_r, grad_v, (grad_init if has_init else None)


class _TritonMultiSlotScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, w, r, v, initial, read_before_write):
        # a, w, r: (B, H, T, M) FP32 contiguous
        # v: (B, H, T, D) FP32 contiguous
        # initial: Optional (B, H, M, D) FP32 contiguous
        y, final_state, s_ckpt = _triton_multi_slot_scan_fwd(
            a, w, r, v, initial, read_before_write=bool(read_before_write), save_ckpt=True
        )
        ctx.has_init = initial is not None
        ctx.read_before_write = bool(read_before_write)
        ctx.save_for_backward(a, w, r, v, s_ckpt)
        return y, final_state

    @staticmethod
    def backward(ctx, grad_y, grad_final_state):
        if grad_y is None and grad_final_state is None:
            return None, None, None, None, None, None

        a, w, r, v, s_ckpt = ctx.saved_tensors
        grad_a, grad_w, grad_r, grad_v, grad_init = _triton_multi_slot_scan_bwd(
            a, w, r, v, s_ckpt, grad_y, grad_final_state, ctx.has_init, ctx.read_before_write
        )
        return grad_a, grad_w, grad_r, grad_v, grad_init, None


def _is_cuda_autocast_enabled() -> bool:
    if hasattr(torch, "is_autocast_enabled"):
        try:
            return bool(torch.is_autocast_enabled("cuda"))
        except TypeError:
            return bool(torch.is_autocast_enabled())
    return bool(torch.is_autocast_gpu_enabled())


def _cuda_autocast_dtype() -> torch.dtype | None:
    if not _is_cuda_autocast_enabled():
        return None
    if hasattr(torch, "get_autocast_dtype"):
        try:
            return torch.get_autocast_dtype("cuda")
        except TypeError:
            pass
    if hasattr(torch, "get_autocast_gpu_dtype"):
        return torch.get_autocast_gpu_dtype()
    return None


def _resolve_chunk_dot_precision(device: torch.device, requested: str) -> str:
    """Resolve Tensor Core dot precision / backend for chunkwise scan.

    Autonomous platform routing when ``requested == "auto"``:
    - SM >= 8.0 (Ampere/Hopper, e.g. A800/A100/H100) + CUDA autocast: ``"tf32"`` (SRAM path).
    - SM 7.x (Volta/Turing, e.g. Tesla V100) + CUDA autocast: ``"volta_fp16"`` (zero-transpose
      scaled-FP16 HMMA.884 Tensor Core path, unless overridden via ``IRIS_SCAN_BACKEND``).
    - Non-autocast (exact FP32 eval/inference) or legacy GPUs: ``"ieee"``.
    - Explicit ``"tf32"`` / ``"tf32x3"`` is downgraded to ``"ieee"`` on SM < 8.0;
      explicit ``"fp16"`` on SM 7.x routes to ``"volta_fp16"`` (avoids Triton SM70 MMAv1 bug).
    """
    profile = get_platform_profile(device)
    major = profile.capability[0]
    if requested == "auto":
        if not _is_cuda_autocast_enabled():
            return "ieee"
        if profile.scan_backend == "sm80_sram" and major >= 8:
            return "tf32"
        if profile.scan_backend == "sm70_volta_hmma" and major >= 7:
            return "volta_fp16"
        return "ieee"
    if requested in ("tf32", "tf32x3") and major < 8:
        return "ieee"
    if requested == "fp16" and major < 8:
        return "volta_fp16"
    return requested


def _can_use_volta_hmma_scan(dot_prec: str, num_slots: int, head_dim: int) -> bool:
    """Volta HMMA L2-staged kernels support M <= 64 and D <= 64 (single-tile 64x64)."""
    return dot_prec == "volta_fp16" and num_slots <= 64 and head_dim <= 64


def _chunk_multi_slot_tile_config(
    num_slots: int, head_dim: int, device: torch.device
) -> tuple[int, int, int, int, int, int, int, int]:
    """Select platform-tuned, zero-spill tile sizes for the fused chunkwise scan kernels.

    Returns ``(bm_h, bd_h_fwd, bd_h_bwd, bm_o, bd_o, bm_bwd, bd_bwd, num_warps)``.
    """
    major, _ = torch.cuda.get_device_capability(device)
    block_m_full = max(16, triton.next_power_of_2(num_slots))
    block_d_full = max(16, triton.next_power_of_2(head_dim))

    bm_h = 32 if num_slots > 16 else 16
    bd_h_fwd = (64 if head_dim > 32 else (32 if head_dim > 16 else 16)) if major >= 8 else (32 if head_dim > 16 else 16)
    bd_h_bwd = 32 if head_dim > 16 else 16

    # Both SM80 (A800) and SM70 (V100, 96KB SRAM, 0 spills) benefit from 64x64 SINGLE_M/SINGLE_D tiles
    # on IEEE eval/fallback (V100 IEEE 64x64 is 1.42x faster than 32x32 with 0 spills).
    max_tile = 64 if major >= 7 else 32
    bm_o = min(max_tile, block_m_full)
    bd_o = min(max_tile, block_d_full)
    bm_bwd = min(max_tile, block_m_full)
    bd_bwd = min(max_tile, block_d_full)
    num_warps = 4
    return bm_h, bd_h_fwd, bd_h_bwd, bm_o, bd_o, bm_bwd, bd_bwd, num_warps


def _pad_chunk_inputs(
    a: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    v: torch.Tensor,
    bt: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    # Inputs are in native (B, T, H, M/D) contiguous layout -> zero transpose copies!
    T = a.shape[1]
    rem = T % bt
    if rem == 0:
        return a, w, r, v, T
    pad = bt - rem
    T_pad = T + pad
    a_pad = F.pad(a, (0, 0, 0, 0, 0, pad), value=1.0).contiguous()
    w_pad = F.pad(w, (0, 0, 0, 0, 0, pad), value=0.0).contiguous()
    r_pad = F.pad(r, (0, 0, 0, 0, 0, pad), value=0.0).contiguous()
    v_pad = F.pad(v, (0, 0, 0, 0, 0, pad), value=0.0).contiguous()
    return a_pad, w_pad, r_pad, v_pad, T_pad


def _triton_chunk_multi_slot_scan_fwd(
    a: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    v: torch.Tensor,
    initial: torch.Tensor | None,
    read_before_write: bool,
    clamp_min: bool,
    dot_precision: str = _MULTI_SLOT_CHUNK_DOT_PRECISION,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...]]:
    """2-kernel forward pass (Kernel 1: fused g+H; Kernel 2: on-chip SRAM A+O)."""
    B, T, H, M = a.shape
    D = v.shape[-1]
    bt = _MULTI_SLOT_CHUNK_BT
    bs = _MULTI_SLOT_CHUNK_BS
    a_pad, w_pad, r_pad, v_pad, T_pad = _pad_chunk_inputs(a, w, r, v, bt)
    NT = T_pad // bt
    num_sub = bt // bs
    has_init = initial is not None
    dot_prec = _resolve_chunk_dot_precision(v.device, dot_precision)
    bm_h, bd_h_fwd, _, bm_o, bd_o, _, _, num_warps = _chunk_multi_slot_tile_config(M, D, v.device)

    # Transient HBM buffer for chunk-local log2 cumsum (freed right after Kernel 2 -> zero cross-layer VRAM).
    g = torch.empty((B * H, T_pad, M), device=v.device, dtype=torch.float32)
    h_ckpt = torch.empty((B * H, NT, M, D), device=v.device, dtype=torch.float32)
    final_state = torch.empty((B, H, M, D), device=v.device, dtype=torch.float32)
    y_pad = torch.empty((B, T_pad, H, D), device=v.device, dtype=torch.float32)
    dummy = v.new_empty(1)

    # Kernel 1 (Fwd-1): Fused log2 cumsum + inter-chunk H scan
    use_volta_hmma = _can_use_volta_hmma_scan(dot_prec, M, D)
    h_dot_prec = "ieee" if use_volta_hmma else ("ieee" if dot_prec == "volta_fp16" else dot_prec)
    _chunk_fwd_h_fused_kernel[(triton.cdiv(M, bm_h), triton.cdiv(D, bd_h_fwd), B * H)](
        a_pad,
        w_pad,
        v_pad,
        g,
        initial if has_init else dummy,
        h_ckpt,
        final_state,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_INIT=has_init,
        CLAMP_MIN=bool(clamp_min),
        DOT_PREC=h_dot_prec,
        BT=bt,
        BM_H=bm_h,
        BD_H=bd_h_fwd,
        num_warps=num_warps,
        num_stages=2,
    )

    if use_volta_hmma:
        # Volta SM70 HMMA.884 path: L2-staged FP32 A_c + 64x64 zero-transpose HMMA fwd_o (0 spills)
        bm_v = max(16, triton.next_power_of_2(M))
        bd_v = max(16, triton.next_power_of_2(D))
        A_buf = torch.empty((B * H, NT, bt, bt), device=v.device, dtype=torch.float32)
        _volta_chunk_A_kernel[(num_sub, NT, B * H)](
            w_pad,
            r_pad,
            g,
            A_buf,
            T_pad,
            H,
            M,
            NT,
            READ_BEFORE_WRITE=bool(read_before_write),
            BT=bt,
            BS=bs,
            BM=bm_v,
            num_warps=4,
            num_stages=1,
        )
        _volta_chunk_fwd_o_kernel[(NT, B * H)](
            r_pad,
            v_pad,
            g,
            h_ckpt,
            A_buf,
            y_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            READ_BEFORE_WRITE=bool(read_before_write),
            BT=bt,
            BM=bm_v,
            BD=bd_v,
            num_warps=4,
            num_stages=1,
        )
        del A_buf
    else:
        # Kernel 2 (Fwd-2): SM80+ / IEEE on-chip SRAM A + output (ZERO HBM allocation for A)
        num_d_tiles = triton.cdiv(D, bd_o)
        _chunk_fwd_o_sram_kernel[(num_sub * num_d_tiles, NT, B * H)](
            w_pad,
            r_pad,
            v_pad,
            g,
            h_ckpt,
            y_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            READ_BEFORE_WRITE=bool(read_before_write),
            DOT_PREC=h_dot_prec,
            BT=bt,
            BS=bs,
            BM_O=bm_o,
            BD_O=bd_o,
            SINGLE_M=(M <= bm_o),
            num_warps=num_warps,
            num_stages=3,
        )
    del g

    y = y_pad if T_pad == T else y_pad[:, :T, :, :]
    return y, final_state, h_ckpt, (a_pad, w_pad, r_pad, v_pad)


def _triton_chunk_multi_slot_scan_bwd(
    a_pad: torch.Tensor,
    w_pad: torch.Tensor,
    r_pad: torch.Tensor,
    v_pad: torch.Tensor,
    h_ckpt: torch.Tensor,
    final_state: torch.Tensor,
    grad_y: torch.Tensor | None,
    grad_final_state: torch.Tensor | None,
    T: int,
    has_init: bool,
    read_before_write: bool,
    clamp_min: bool,
    dot_precision: str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    B, T_pad, H, M = a_pad.shape
    D = v_pad.shape[-1]
    bt = _MULTI_SLOT_CHUNK_BT
    bs = _MULTI_SLOT_CHUNK_BS
    NT = T_pad // bt
    num_sub = bt // bs
    bm_h, _, bd_h_bwd, _, _, bm_bwd, bd_bwd, num_warps = _chunk_multi_slot_tile_config(
        M, D, v_pad.device
    )

    has_grad_y = grad_y is not None
    has_grad_final = grad_final_state is not None
    dummy = v_pad.new_empty(1)

    if has_grad_y:
        gy = grad_y.float().contiguous()
        if T_pad != T:
            gy_pad = F.pad(gy, (0, 0, 0, 0, 0, T_pad - T), value=0.0).contiguous()
        else:
            gy_pad = gy
    else:
        gy_pad = dummy
    gf = grad_final_state.float().contiguous() if has_grad_final else dummy

    g = torch.empty((B * H, T_pad, M), device=v_pad.device, dtype=torch.float32)
    dh_ckpt = torch.empty((B * H, NT, M, D), device=v_pad.device, dtype=torch.float32)
    grad_init = (
        torch.empty((B, H, M, D), device=v_pad.device, dtype=torch.float32)
        if has_init
        else dummy
    )

    use_volta_hmma = _can_use_volta_hmma_scan(dot_precision, M, D)
    h_dot_prec = "ieee" if use_volta_hmma else ("ieee" if dot_precision == "volta_fp16" else dot_precision)

    _chunk_bwd_dh_kernel[(triton.cdiv(M, bm_h), triton.cdiv(D, bd_h_bwd), B * H)](
        a_pad,
        r_pad,
        g,
        gy_pad,
        gf,
        dh_ckpt,
        grad_init,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_INIT=has_init,
        HAS_GRAD_Y=has_grad_y,
        HAS_GRAD_FINAL=has_grad_final,
        READ_BEFORE_WRITE=read_before_write,
        CLAMP_MIN=clamp_min,
        DOT_PREC=h_dot_prec,
        BT=bt,
        BM_H=bm_h,
        BD_H=bd_h_bwd,
        num_warps=num_warps,
        num_stages=2,
    )

    grad_w_pad = torch.empty_like(w_pad)
    grad_r_pad = torch.empty_like(r_pad)
    grad_v_pad = torch.empty_like(v_pad)

    num_m_tiles = triton.cdiv(M, bm_bwd)
    num_d_tiles = triton.cdiv(D, bd_bwd)
    if use_volta_hmma:
        bm_v = max(16, triton.next_power_of_2(M))
        bd_v = max(16, triton.next_power_of_2(D))
        if has_grad_y:
            A_buf = torch.empty((B * H, NT, bt, bt), device=v_pad.device, dtype=torch.float32)
            _volta_chunk_A_kernel[(num_sub, NT, B * H)](
                w_pad,
                r_pad,
                g,
                A_buf,
                T_pad,
                H,
                M,
                NT,
                READ_BEFORE_WRITE=read_before_write,
                BT=bt,
                BS=bs,
                BM=bm_v,
                num_warps=4,
                num_stages=1,
            )
            dA_buf = torch.empty((B * H, NT, bt, bt), device=v_pad.device, dtype=torch.float32)
        else:
            A_buf = dummy
            dA_buf = dummy

        _volta_chunk_bwd_dA_dv_kernel[(NT, B * H)](
            w_pad,
            v_pad,
            g,
            dh_ckpt,
            gy_pad,
            A_buf,
            dA_buf,
            grad_v_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            HAS_GRAD_Y=has_grad_y,
            BT=bt,
            BM=bm_v,
            BD=bd_v,
            num_warps=4,
            num_stages=1,
        )
        del A_buf

        _volta_chunk_bwd_dr_kernel[(num_sub, NT, B * H)](
            w_pad,
            g,
            h_ckpt,
            gy_pad,
            dA_buf,
            grad_r_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            HAS_GRAD_Y=has_grad_y,
            READ_BEFORE_WRITE=read_before_write,
            BT=bt,
            BS=bs,
            BM=bm_v,
            BD=bd_v,
            num_warps=2,
            num_stages=1,
        )
        _volta_chunk_bwd_dw_kernel[(num_sub, NT, B * H)](
            r_pad,
            v_pad,
            g,
            dh_ckpt,
            dA_buf,
            grad_w_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            HAS_GRAD_Y=has_grad_y,
            READ_BEFORE_WRITE=read_before_write,
            BT=bt,
            BS=bs,
            BM=bm_v,
            BD=bd_v,
            num_warps=2,
            num_stages=1,
        )
        del dA_buf
    else:
        n_dv_tasks = num_sub * num_d_tiles
        n_dr_tasks = num_sub * num_m_tiles
        n_dw_tasks = num_sub * num_m_tiles
        _chunk_bwd_dqkv_sram_kernel[(n_dv_tasks + n_dr_tasks + n_dw_tasks, NT, B * H)](
            w_pad,
            r_pad,
            v_pad,
            g,
            h_ckpt,
            dh_ckpt,
            gy_pad,
            grad_w_pad,
            grad_r_pad,
            grad_v_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            N_DV_TASKS=n_dv_tasks,
            N_DR_TASKS=n_dr_tasks,
            HAS_GRAD_Y=has_grad_y,
            READ_BEFORE_WRITE=read_before_write,
            DOT_PREC=h_dot_prec,
            BT=bt,
            BS=bs,
            BM=bm_bwd,
            BD=bd_bwd,
            SINGLE_M=(M <= bm_bwd),
            SINGLE_D=(D <= bd_bwd),
            num_warps=num_warps,
            num_stages=2,
        )
    del g

    grad_a_pad = torch.empty_like(a_pad)
    _chunk_bwd_da_kernel[(num_m_tiles, NT, B * H)](
        a_pad,
        w_pad,
        r_pad,
        grad_w_pad,
        grad_r_pad,
        h_ckpt,
        final_state,
        dh_ckpt,
        grad_a_pad,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y=has_grad_y,
        READ_BEFORE_WRITE=read_before_write,
        CLAMP_MIN=clamp_min,
        BT=bt,
        BM_DA=bm_bwd,
        BD_DA=bd_bwd,
        num_warps=2,
    )
    del dh_ckpt

    if T_pad != T:
        grad_a = grad_a_pad[:, :T, :, :]
        grad_w = grad_w_pad[:, :T, :, :]
        grad_r = grad_r_pad[:, :T, :, :]
        grad_v = grad_v_pad[:, :T, :, :]
    else:
        grad_a = grad_a_pad
        grad_w = grad_w_pad
        grad_r = grad_r_pad
        grad_v = grad_v_pad

    return grad_a, grad_w, grad_r, grad_v, (grad_init if has_init else None)


class _TritonChunkMultiSlotScan(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, w, r, v, initial, read_before_write, clamp_min, dot_precision):
        # a, w, r: (B, T, H, M) FP32 contiguous; v: (B, T, H, D) FP32 contiguous
        T = a.shape[1]
        dot_prec = _resolve_chunk_dot_precision(v.device, dot_precision)
        y, final_state, h_ckpt, (a_pad, w_pad, r_pad, v_pad) = _triton_chunk_multi_slot_scan_fwd(
            a,
            w,
            r,
            v,
            initial,
            read_before_write=bool(read_before_write),
            clamp_min=bool(clamp_min),
            dot_precision=dot_prec,
        )
        ctx.T = T
        ctx.has_init = initial is not None
        ctx.read_before_write = bool(read_before_write)
        ctx.clamp_min = bool(clamp_min)
        ctx.dot_precision = dot_prec
        ctx.save_for_backward(a_pad, w_pad, r_pad, v_pad, h_ckpt, final_state)
        return y, final_state

    @staticmethod
    def backward(ctx, grad_y, grad_final_state):
        if grad_y is None and grad_final_state is None:
            return None, None, None, None, None, None, None, None

        a_pad, w_pad, r_pad, v_pad, h_ckpt, final_state = ctx.saved_tensors
        grad_a, grad_w, grad_r, grad_v, grad_init = _triton_chunk_multi_slot_scan_bwd(
            a_pad,
            w_pad,
            r_pad,
            v_pad,
            h_ckpt,
            final_state,
            grad_y,
            grad_final_state,
            ctx.T,
            ctx.has_init,
            ctx.read_before_write,
            ctx.clamp_min,
            ctx.dot_precision,
        )
        return (
            grad_a,
            grad_w,
            grad_r,
            grad_v,
            grad_init,
            None,
            None,
            None,
        )


# =============================================================================
# Module 2: Autograd Functions & Wrappers for Fused Conv / Gate / Norm Kernels
# =============================================================================


class _FusedDualCausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, w_causal, w_read, past):
        # u: (B, T, C) contiguous; w_causal, w_read: (C, 1, K); past: Optional (B, C, K - 1)
        u_c = u.contiguous()
        B, T, C = u_c.shape
        K = w_causal.shape[-1]
        wc_2d = w_causal.reshape(C, K).contiguous()
        wr_2d = w_read.reshape(C, K).contiguous()
        has_past = past is not None and K > 1
        past_c = past.contiguous() if has_past else u_c.new_empty(1)

        out_w = torch.empty_like(u_c)
        out_r = torch.empty_like(u_c)

        block_t = 32
        max_bc = 32 if (K > 4 or has_past) else 64
        block_c = max_bc if C >= max_bc else max(16, triton.next_power_of_2(C))
        grid = (triton.cdiv(C, block_c), triton.cdiv(T, block_t), B)
        _dual_causal_conv1d_fwd_kernel[grid](
            u_c,
            wc_2d,
            wr_2d,
            past_c,
            out_w,
            out_r,
            T,
            C,
            K=K,
            HAS_PAST=has_past,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )

        ctx.K = K
        ctx.has_past = has_past
        ctx.wc_dtype = w_causal.dtype
        ctx.wr_dtype = w_read.dtype
        ctx.save_for_backward(u_c, wc_2d, wr_2d, past_c)
        return out_w, out_r

    @staticmethod
    def backward(ctx, grad_out_w, grad_out_r):
        u_c, wc_2d, wr_2d, past_c = ctx.saved_tensors
        B, T, C = u_c.shape
        K = ctx.K

        dw_c = grad_out_w.contiguous() if grad_out_w is not None else torch.zeros_like(u_c)
        dr_c = grad_out_r.contiguous() if grad_out_r is not None else torch.zeros_like(u_c)

        du = torch.empty_like(u_c)
        block_t = 32
        block_c = 32 if C >= 32 else max(16, triton.next_power_of_2(C))
        nt_conv = triton.cdiv(T, block_t)
        part_dwc = torch.empty((B * nt_conv, C, K), device=u_c.device, dtype=torch.float32)
        part_dwr = torch.empty((B * nt_conv, C, K), device=u_c.device, dtype=torch.float32)

        grid = (triton.cdiv(C, block_c), nt_conv, B)
        _dual_causal_conv1d_bwd_kernel[grid](
            u_c,
            wc_2d,
            wr_2d,
            past_c,
            dw_c,
            dr_c,
            du,
            part_dwc,
            part_dwr,
            T,
            C,
            nt_conv,
            K=K,
            HAS_PAST=ctx.has_past,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=2,
        )

        dwc = part_dwc.sum(dim=0).view(C, 1, K).to(ctx.wc_dtype)
        dwr = part_dwr.sum(dim=0).view(C, 1, K).to(ctx.wr_dtype)
        return du, dwc, dwr, None


def _fused_dual_causal_conv1d(
    u: torch.Tensor,
    w_causal: torch.Tensor,
    w_read: torch.Tensor,
    past_key_value: torch.Tensor | None = None,
    use_cache: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused dual strictly-causal depthwise Conv1d in native ``(B, T, C)`` layout."""
    B, T, C = u.shape
    k = w_causal.shape[-1]
    if past_key_value is not None and k > 1:
        if past_key_value.shape != (B, C, k - 1):
            raise ValueError(
                f"Expected conv cache shape {(B, C, k - 1)}, "
                f"got {tuple(past_key_value.shape)}"
            )

    write_hidden, read_hidden = _FusedDualCausalConv1d.apply(u, w_causal, w_read, past_key_value)

    next_past = None
    if use_cache:
        if k == 1:
            next_past = u.new_empty((B, C, 0))
        elif T >= k - 1:
            next_past = u[:, -(k - 1) :, :].transpose(1, 2).contiguous()
        elif past_key_value is None:
            next_past = F.pad(u.transpose(1, 2), ((k - 1) - T, 0))
        else:
            next_past = torch.cat((past_key_value[:, :, T:], u.transpose(1, 2)), dim=-1)

    return write_hidden, read_hidden, next_past


class _FusedCenteredL2Beta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, write_logits: torch.Tensor, beta_logits: torch.Tensor) -> torch.Tensor:
        wg_c = write_logits.contiguous()
        bl_c = beta_logits.contiguous()
        M = wg_c.shape[-1]
        n_rows = wg_c.numel() // M

        out = torch.empty(wg_c.shape, device=wg_c.device, dtype=torch.float32)
        mean = torch.empty((n_rows,), device=wg_c.device, dtype=torch.float32)
        r = torch.empty((n_rows,), device=wg_c.device, dtype=torch.float32)
        beta = torch.empty((n_rows,), device=wg_c.device, dtype=torch.float32)

        block_m = max(16, triton.next_power_of_2(M))
        rows_per_cta = 8 if block_m <= 64 else 4
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _centered_l2_beta_fwd_kernel[grid](
                wg_c,
                bl_c,
                out,
                mean,
                r,
                beta,
                n_rows,
                M,
                EPS=1e-5,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_M=block_m,
                num_warps=4,
            )

        ctx.M = M
        ctx.block_m = block_m
        ctx.rows_per_cta = rows_per_cta
        ctx.save_for_backward(wg_c, bl_c, mean, r, beta)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        wg_c, bl_c, mean, r, beta = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        M = ctx.M
        n_rows = wg_c.numel() // M

        dwg = torch.empty_like(wg_c)
        dbl = torch.empty_like(bl_c)
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, ctx.rows_per_cta),)
            _centered_l2_beta_bwd_kernel[grid](
                wg_c,
                mean,
                r,
                beta,
                dy_c,
                dwg,
                dbl,
                n_rows,
                M,
                EPS=1e-5,
                ROWS_PER_CTA=ctx.rows_per_cta,
                BLOCK_M=ctx.block_m,
                num_warps=4,
            )
        return dwg, dbl


def _fused_centered_l2_beta(
    write_logits: torch.Tensor, beta_logits: torch.Tensor
) -> torch.Tensor:
    """Compute ``sigmoid(beta_logits).unsqueeze(-1) * F.normalize(wg - mean(wg), eps=1e-5)`` in FP32."""
    if (
        _HAS_TRITON
        and write_logits.is_cuda
        and beta_logits.is_cuda
        and write_logits.size(-1) <= 1024
        and write_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and beta_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedCenteredL2Beta.apply(write_logits, beta_logits)
    wg_fp32 = write_logits.float()
    wg_centered = wg_fp32 - wg_fp32.mean(dim=-1, keepdim=True)
    w_dir = F.normalize(wg_centered, dim=-1, eps=1e-5)
    beta = torch.sigmoid(beta_logits.float()).unsqueeze(-1)
    return beta * w_dir


class _FusedReadDecayPrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        read_logits: torch.Tensor,
        decay_logits: torch.Tensor,
        retention_prior: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rg_c = read_logits.contiguous()
        td_c = decay_logits.contiguous()
        B, T, H, M = rg_c.shape
        n_rows = B * T * H

        has_prior = retention_prior is not None
        prior_c = retention_prior.contiguous() if has_prior else rg_c.new_empty(1)

        rw_out = torch.empty(rg_c.shape, device=rg_c.device, dtype=torch.float32)
        td_out = torch.empty(td_c.shape, device=td_c.device, dtype=torch.float32)
        mean = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)
        r = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)

        block_m = max(16, triton.next_power_of_2(M))
        rows_per_cta = 8 if block_m <= 64 else 4
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _read_decay_prep_fwd_kernel[grid](
                rg_c,
                td_c,
                prior_c,
                rw_out,
                td_out,
                mean,
                r,
                n_rows,
                H,
                M,
                HAS_PRIOR=has_prior,
                EPS=1e-5,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_M=block_m,
                num_warps=4,
            )

        ctx.has_prior = has_prior
        ctx.prior_dtype = retention_prior.dtype if has_prior else torch.float32
        ctx.td_dtype = td_c.dtype
        ctx.block_m = block_m
        # Save td_out (already retained by multi_slot_scan -> zero extra VRAM) instead of td_c!
        ctx.save_for_backward(rg_c, mean, r, td_out)
        return rw_out, td_out

    @staticmethod
    def backward(ctx, grad_rw, grad_td):
        rg_c, mean, r, td_out = ctx.saved_tensors
        B, T, H, M = rg_c.shape
        bt_total = B * T

        has_drw = grad_rw is not None
        has_da = grad_td is not None
        dummy = td_out.new_empty(1)
        drw_c = grad_rw.contiguous() if has_drw else dummy
        da_c = grad_td.contiguous() if has_da else dummy

        drg = torch.empty_like(rg_c)
        dtd = torch.empty(rg_c.shape, device=rg_c.device, dtype=ctx.td_dtype)

        block_m = ctx.block_m
        step_rows = 8 if block_m <= 64 else 4
        block_bt = 128 if bt_total >= 128 else max(step_rows, triton.next_power_of_2(max(bt_total, 1)))
        num_bt_blocks = triton.cdiv(bt_total, block_bt) if bt_total > 0 else 0

        part_dprior = (
            torch.empty((num_bt_blocks, H, M), device=rg_c.device, dtype=torch.float32)
            if (ctx.has_prior and num_bt_blocks > 0)
            else dummy
        )

        if num_bt_blocks > 0:
            grid = (H, num_bt_blocks)
            _read_decay_prep_bwd_kernel[grid](
                rg_c,
                mean,
                r,
                td_out,
                drw_c,
                da_c,
                drg,
                dtd,
                part_dprior,
                bt_total,
                H,
                M,
                HAS_PRIOR=ctx.has_prior,
                HAS_DRW=has_drw,
                HAS_DA=has_da,
                EPS=1e-5,
                BLOCK_BT=block_bt,
                STEP_ROWS=step_rows,
                BLOCK_M=block_m,
                num_warps=4,
            )

        if ctx.has_prior:
            if num_bt_blocks > 0:
                d_prior = part_dprior.sum(dim=0).view(1, 1, H, M).to(ctx.prior_dtype)
            else:
                d_prior = torch.zeros((1, 1, H, M), device=rg_c.device, dtype=ctx.prior_dtype)
        else:
            d_prior = None

        return drg, dtd, d_prior


def _fused_read_decay_prep(
    read_logits: torch.Tensor,
    decay_logits: torch.Tensor,
    retention_prior: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 centered L2 read weights + sigmoid(decay_logits + retention_prior)."""
    if (
        _HAS_TRITON
        and read_logits.is_cuda
        and decay_logits.is_cuda
        and read_logits.size(-1) <= 1024
        and read_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and decay_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (retention_prior is None or retention_prior.is_cuda)
    ):
        return _FusedReadDecayPrep.apply(read_logits, decay_logits, retention_prior)
    rl = read_logits.float()
    read_weights = F.normalize(rl - rl.mean(dim=-1, keepdim=True), dim=-1, eps=1e-5)
    decay_input = decay_logits.float()
    if retention_prior is not None:
        decay_input = decay_input + retention_prior.float()
    return read_weights, torch.sigmoid(decay_input)


class _FusedReadDecayErasePrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        read_logits: torch.Tensor,
        decay_logits: torch.Tensor,
        retention_prior: torch.Tensor | None,
        write_logits: torch.Tensor,
        erase_logits: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rg_c = read_logits.contiguous()
        td_c = decay_logits.contiguous()
        wg_c = write_logits.contiguous()
        el_c = erase_logits.contiguous()
        B, T, H, M = rg_c.shape
        n_rows = B * T * H

        has_prior = retention_prior is not None
        prior_c = retention_prior.contiguous() if has_prior else rg_c.new_empty(1)

        rw_out = torch.empty(rg_c.shape, device=rg_c.device, dtype=torch.float32)
        td_out = torch.empty(td_c.shape, device=td_c.device, dtype=torch.float32)
        mean = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)
        r = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)

        block_m = max(16, triton.next_power_of_2(M))
        rows_per_cta = 8 if block_m <= 64 else 4
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _read_decay_erase_prep_fwd_kernel[grid](
                rg_c,
                td_c,
                prior_c,
                wg_c,
                el_c,
                rw_out,
                td_out,
                mean,
                r,
                n_rows,
                H,
                M,
                HAS_PRIOR=has_prior,
                EPS=1e-5,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_M=block_m,
                num_warps=4,
            )

        ctx.has_prior = has_prior
        ctx.prior_dtype = retention_prior.dtype if has_prior else torch.float32
        ctx.td_dtype = td_c.dtype
        ctx.block_m = block_m
        # Save td_out (already retained by multi_slot_scan) & wg_c (already saved by _FusedCenteredL2Beta)
        # so extra HBM activation overhead is effectively zero!
        ctx.save_for_backward(rg_c, mean, r, td_out, wg_c, el_c)
        return rw_out, td_out

    @staticmethod
    def backward(ctx, grad_rw, grad_td):
        if grad_rw is None and grad_td is None:
            return None, None, None, None, None

        rg_c, mean, r, td_out, wg_c, el_c = ctx.saved_tensors
        B, T, H, M = rg_c.shape
        bt_total = B * T

        has_drw = grad_rw is not None
        has_da = grad_td is not None
        dummy = td_out.new_empty(1)
        drw_c = grad_rw.contiguous() if has_drw else dummy
        da_c = grad_td.contiguous() if has_da else dummy

        drg = torch.empty_like(rg_c)
        dtd = torch.empty(rg_c.shape, device=rg_c.device, dtype=ctx.td_dtype)
        dwg = torch.empty_like(wg_c)
        d_el = torch.empty_like(el_c)

        block_m = ctx.block_m
        step_rows = 8 if block_m <= 64 else 4
        block_bt = 128 if bt_total >= 128 else max(step_rows, triton.next_power_of_2(max(bt_total, 1)))
        num_bt_blocks = triton.cdiv(bt_total, block_bt) if bt_total > 0 else 0

        part_dprior = (
            torch.empty((num_bt_blocks, H, M), device=rg_c.device, dtype=torch.float32)
            if (ctx.has_prior and num_bt_blocks > 0)
            else dummy
        )

        if num_bt_blocks > 0:
            grid = (H, num_bt_blocks)
            _read_decay_erase_prep_bwd_kernel[grid](
                rg_c,
                mean,
                r,
                td_out,
                wg_c,
                el_c,
                drw_c,
                da_c,
                drg,
                dtd,
                dwg,
                d_el,
                part_dprior,
                bt_total,
                H,
                M,
                HAS_PRIOR=ctx.has_prior,
                HAS_DRW=has_drw,
                HAS_DA=has_da,
                EPS=1e-5,
                BLOCK_BT=block_bt,
                STEP_ROWS=step_rows,
                BLOCK_M=block_m,
                num_warps=4,
            )

        if ctx.has_prior:
            if num_bt_blocks > 0:
                d_prior = part_dprior.sum(dim=0).view(1, 1, H, M).to(ctx.prior_dtype)
            else:
                d_prior = torch.zeros((1, 1, H, M), device=rg_c.device, dtype=ctx.prior_dtype)
        else:
            d_prior = None

        return drg, dtd, d_prior, dwg, d_el


def _fused_read_decay_erase_prep(
    read_logits: torch.Tensor,
    decay_logits: torch.Tensor,
    retention_prior: torch.Tensor | None,
    write_logits: torch.Tensor,
    erase_logits: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 centered L2 read weights + base decay with pure-diagonal slot-selective erasure."""
    if (
        _HAS_TRITON
        and read_logits.is_cuda
        and decay_logits.is_cuda
        and write_logits.is_cuda
        and erase_logits.is_cuda
        and read_logits.size(-1) <= 1024
        and read_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and decay_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and write_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and erase_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (retention_prior is None or retention_prior.is_cuda)
    ):
        return _FusedReadDecayErasePrep.apply(
            read_logits, decay_logits, retention_prior, write_logits, erase_logits
        )
    rl = read_logits.float()
    read_weights = F.normalize(rl - rl.mean(dim=-1, keepdim=True), dim=-1, eps=1e-5)
    decay_input = decay_logits.float()
    if retention_prior is not None:
        decay_input = decay_input + retention_prior.float()
    td_base = torch.sigmoid(decay_input)
    wl = write_logits.float()
    w_dir = F.normalize(wl - wl.mean(dim=-1, keepdim=True), dim=-1, eps=1e-5)
    alpha = F.hardtanh(erase_logits.float(), min_val=0.0, max_val=2.0).unsqueeze(-1)
    e = (alpha * float(wl.size(-1)) * w_dir.square()).clamp(max=10.0)
    time_decay = (td_base * torch.exp(-e)).clamp(min=1e-5, max=1.0)
    return read_weights, time_decay


class _FusedValueResidual(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        cur_ctx: torch.Tensor,
        value_first: torch.Tensor,
        v_gate_logits: torch.Tensor,
    ) -> torch.Tensor:
        c_c = cur_ctx.contiguous()
        vf_c = value_first.contiguous()
        vg_c = v_gate_logits.contiguous()
        out = torch.empty(c_c.shape, device=c_c.device, dtype=torch.float32)
        n_elements = c_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            _value_residual_fwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                c_c, vf_c, vg_c, out, n_elements, BLOCK=BLOCK, num_warps=4
            )
        ctx.save_for_backward(c_c, vf_c, vg_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        c_c, vf_c, vg_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        d_ctx = torch.empty_like(c_c)
        d_vf = torch.empty_like(vf_c)
        d_vg = torch.empty_like(vg_c)
        n_elements = c_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            _value_residual_bwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                c_c, vf_c, vg_c, dy_c, d_ctx, d_vf, d_vg, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return d_ctx, d_vf, d_vg


def _fused_value_residual(
    cur_ctx: torch.Tensor,
    value_first: torch.Tensor,
    v_gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Compute FP32 ``cur_ctx + (value_first - cur_ctx) * sigmoid(v_gate_logits)``."""
    if (
        _HAS_TRITON
        and cur_ctx.is_cuda
        and value_first.is_cuda
        and v_gate_logits.is_cuda
        and cur_ctx.numel() == v_gate_logits.numel()
        and cur_ctx.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and value_first.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and v_gate_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedValueResidual.apply(cur_ctx, value_first, v_gate_logits)
    v_gate = torch.sigmoid(v_gate_logits).reshape(cur_ctx.shape).to(cur_ctx.dtype)
    return (cur_ctx + (value_first.to(cur_ctx.dtype) - cur_ctx) * v_gate).float()


class _FusedSoftRMSNormOutGate(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        states: torch.Tensor,
        gn_weight: torch.Tensor,
        og_logits: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        s_c = states.contiguous()
        w_c = gn_weight.contiguous()
        og_c = og_logits.contiguous()
        B, T, H, D = s_c.shape
        n_rows = B * T * H

        out = torch.empty((B, T, H * D), device=s_c.device, dtype=og_c.dtype)
        rstd = torch.empty((n_rows,), device=s_c.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 64 else 4
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _soft_rmsnorm_outgate_fwd_kernel[grid](
                s_c,
                w_c,
                og_c,
                out,
                rstd,
                n_rows,
                D,
                float(eps),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )

        ctx.block_d = block_d
        ctx.save_for_backward(s_c, w_c, og_c, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        s_c, w_c, og_c, rstd = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        B, T, H, D = s_c.shape
        n_rows = B * T * H

        d_states = torch.empty_like(s_c)
        d_og = torch.empty_like(og_c)

        block_d = ctx.block_d
        step_rows = 8 if block_d <= 64 else 4
        rows_per_block = 256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        num_blocks = triton.cdiv(n_rows, rows_per_block) if n_rows > 0 else 0

        if num_blocks > 0:
            part_dw = torch.empty((num_blocks, D), device=s_c.device, dtype=torch.float32)
            _soft_rmsnorm_outgate_bwd_kernel[(num_blocks,)](
                s_c,
                w_c,
                og_c,
                rstd,
                dy_c,
                d_states,
                d_og,
                part_dw,
                n_rows,
                D,
                ROWS_PER_BLOCK=rows_per_block,
                STEP_ROWS=step_rows,
                BLOCK_D=block_d,
                num_warps=4,
            )
            d_gn_weight = part_dw.sum(dim=0).to(w_c.dtype)
        else:
            d_gn_weight = torch.zeros_like(w_c)

        return d_states, d_gn_weight, d_og, None


def _fused_soft_rmsnorm_outgate(
    states: torch.Tensor,
    gn_weight: torch.Tensor,
    og_logits: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Fused per-head soft RMSNorm + sigmoid output gate returning ``(B, T, H*D)``."""
    return _FusedSoftRMSNormOutGate.apply(states, gn_weight, og_logits, float(eps))


class _FusedReadWriteDecayH47CoupledPrep(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        read_logits: torch.Tensor,
        write_logits: torch.Tensor,
        decay_logits: torch.Tensor,
        retention_prior: torch.Tensor | None,
        beta_logits: torch.Tensor,
        erase_logits: torch.Tensor,
        replenish_scale_h47: torch.Tensor,
        r_bias: torch.Tensor | None,
        w_bias: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rg_c = read_logits.contiguous()
        wg_c = write_logits.contiguous()
        td_c = decay_logits.contiguous()
        bl_c = beta_logits.contiguous()
        el_c = erase_logits.contiguous()
        rep_c = replenish_scale_h47.contiguous()

        B, T, H, M = rg_c.shape
        bt_total = B * T
        n_rows = bt_total * H
        half_h = H // 2

        has_prior = retention_prior is not None
        has_r_bias = r_bias is not None
        has_w_bias = w_bias is not None
        dummy = rg_c.new_empty(1)
        prior_c = retention_prior.contiguous() if has_prior else dummy
        rb_c = r_bias.contiguous() if has_r_bias else dummy
        wb_c = w_bias.contiguous() if has_w_bias else dummy

        rw_out = torch.empty(rg_c.shape, device=rg_c.device, dtype=torch.float32)
        w_out = torch.empty(wg_c.shape, device=wg_c.device, dtype=torch.float32)
        td_out = torch.empty(td_c.shape, device=td_c.device, dtype=torch.float32)
        r_mean = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)
        r_norm = torch.empty((n_rows,), device=rg_c.device, dtype=torch.float32)

        block_m = max(16, triton.next_power_of_2(M))
        rows_per_cta = 8 if block_m <= 64 else 4
        if bt_total > 0:
            grid = (H, triton.cdiv(bt_total, rows_per_cta))
            _read_write_decay_h47_coupled_prep_fwd_kernel[grid](
                rg_c,
                wg_c,
                td_c,
                prior_c,
                bl_c,
                el_c,
                rep_c,
                rb_c,
                wb_c,
                rw_out,
                w_out,
                td_out,
                r_mean,
                r_norm,
                bt_total,
                H,
                M,
                HALF_H=half_h,
                HAS_PRIOR=has_prior,
                HAS_R_BIAS=has_r_bias,
                HAS_W_BIAS=has_w_bias,
                EPS=1e-5,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_M=block_m,
                num_warps=4,
            )

        ctx.has_prior = has_prior
        ctx.has_r_bias = has_r_bias
        ctx.has_w_bias = has_w_bias
        ctx.prior_dtype = retention_prior.dtype if has_prior else torch.float32
        ctx.rb_dtype = r_bias.dtype if has_r_bias else torch.float32
        ctx.wb_dtype = w_bias.dtype if has_w_bias else torch.float32
        ctx.rep_dtype = rep_c.dtype
        ctx.td_dtype = td_c.dtype
        ctx.block_m = block_m
        ctx.save_for_backward(rg_c, r_mean, r_norm, wg_c, td_out, bl_c, el_c, rep_c, rb_c, wb_c)
        return rw_out, w_out, td_out

    @staticmethod
    def backward(ctx, grad_rw, grad_w, grad_td):
        if grad_rw is None and grad_w is None and grad_td is None:
            return None, None, None, None, None, None, None, None, None

        rg_c, r_mean, r_norm, wg_c, td_out, bl_c, el_c, rep_c, rb_c, wb_c = ctx.saved_tensors
        B, T, H, M = rg_c.shape
        bt_total = B * T
        half_h = H // 2

        has_drw = grad_rw is not None
        has_dw = grad_w is not None
        has_da = grad_td is not None
        dummy = td_out.new_empty(1)
        drw_c = grad_rw.contiguous() if has_drw else dummy
        dw_c = grad_w.contiguous() if has_dw else dummy
        da_c = grad_td.contiguous() if has_da else dummy

        drg = torch.empty_like(rg_c)
        dwg = torch.empty_like(wg_c)
        dtd = torch.empty(rg_c.shape, device=rg_c.device, dtype=ctx.td_dtype)
        dbl = torch.empty_like(bl_c)
        d_el = torch.empty_like(el_c)

        block_m = ctx.block_m
        step_rows = 8 if block_m <= 64 else 4
        block_bt = 128 if bt_total >= 128 else max(step_rows, triton.next_power_of_2(max(bt_total, 1)))
        num_bt_blocks = triton.cdiv(bt_total, block_bt) if bt_total > 0 else 0

        part_dprior = (
            torch.empty((num_bt_blocks, H, M), device=rg_c.device, dtype=torch.float32)
            if (ctx.has_prior and num_bt_blocks > 0)
            else dummy
        )
        part_drep = (
            torch.empty((num_bt_blocks, half_h), device=rg_c.device, dtype=torch.float32)
            if num_bt_blocks > 0
            else dummy
        )
        part_drbias = (
            torch.empty((num_bt_blocks, H, M), device=rg_c.device, dtype=torch.float32)
            if (ctx.has_r_bias and num_bt_blocks > 0)
            else dummy
        )
        part_dwbias = (
            torch.empty((num_bt_blocks, H, M), device=rg_c.device, dtype=torch.float32)
            if (ctx.has_w_bias and num_bt_blocks > 0)
            else dummy
        )

        if num_bt_blocks > 0:
            grid = (H, num_bt_blocks)
            _read_write_decay_h47_coupled_prep_bwd_kernel[grid](
                rg_c,
                r_mean,
                r_norm,
                wg_c,
                td_out,
                bl_c,
                el_c,
                rep_c,
                rb_c,
                wb_c,
                drw_c,
                dw_c,
                da_c,
                drg,
                dwg,
                dtd,
                dbl,
                d_el,
                part_dprior,
                part_drep,
                part_drbias,
                part_dwbias,
                bt_total,
                H,
                M,
                HALF_H=half_h,
                HAS_PRIOR=ctx.has_prior,
                HAS_R_BIAS=ctx.has_r_bias,
                HAS_W_BIAS=ctx.has_w_bias,
                HAS_DRW=has_drw,
                HAS_DW=has_dw,
                HAS_DA=has_da,
                EPS=1e-5,
                BLOCK_BT=block_bt,
                STEP_ROWS=step_rows,
                BLOCK_M=block_m,
                num_warps=4,
            )

        if ctx.has_prior:
            d_prior = (
                part_dprior.sum(dim=0).view(1, 1, H, M).to(ctx.prior_dtype)
                if num_bt_blocks > 0
                else torch.zeros((1, 1, H, M), device=rg_c.device, dtype=ctx.prior_dtype)
            )
        else:
            d_prior = None

        d_rep = (
            part_drep.sum(dim=0).view(1, 1, half_h, 1).to(ctx.rep_dtype)
            if num_bt_blocks > 0
            else torch.zeros((1, 1, half_h, 1), device=rg_c.device, dtype=ctx.rep_dtype)
        )

        if ctx.has_r_bias:
            d_r_bias = (
                part_drbias.sum(dim=0).view(1, 1, H, M).to(ctx.rb_dtype)
                if num_bt_blocks > 0
                else torch.zeros((1, 1, H, M), device=rg_c.device, dtype=ctx.rb_dtype)
            )
        else:
            d_r_bias = None

        if ctx.has_w_bias:
            d_w_bias = (
                part_dwbias.sum(dim=0).view(1, 1, H, M).to(ctx.wb_dtype)
                if num_bt_blocks > 0
                else torch.zeros((1, 1, H, M), device=rg_c.device, dtype=ctx.wb_dtype)
            )
        else:
            d_w_bias = None

        return drg, dwg, dtd, d_prior, dbl, d_el, d_rep, d_r_bias, d_w_bias


def _fused_read_write_decay_h47_coupled_prep(
    read_logits: torch.Tensor,
    write_logits: torch.Tensor,
    decay_logits: torch.Tensor,
    retention_prior: torch.Tensor | None,
    beta_logits: torch.Tensor,
    erase_logits: torch.Tensor | None,
    replenish_scale_h47: torch.Tensor | None,
    r_bias: torch.Tensor | None = None,
    w_bias: torch.Tensor | None = None,
    use_softerase: bool = False,
    zero_erase: bool = False,
    use_h47_steep_shifted: bool = False,
    use_leaky_silu_slot: bool = False,
    use_h47_leaky_silu_slot: bool = False,
    use_h47_antijensen_decay: bool = False,
    h47_prior_floor: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused FP32 read/write/decay prep with H0..H/2-1 dense erase and H/2..H-1 sparse coupled erase."""
    if (
        (not use_softerase)
        and (not zero_erase)
        and (not use_h47_steep_shifted)
        and (not use_leaky_silu_slot)
        and (not use_h47_leaky_silu_slot)
        and (not use_h47_antijensen_decay)
        and _HAS_TRITON
        and read_logits.is_cuda
        and write_logits.is_cuda
        and decay_logits.is_cuda
        and beta_logits.is_cuda
        and erase_logits is not None
        and erase_logits.is_cuda
        and replenish_scale_h47 is not None
        and replenish_scale_h47.is_cuda
        and read_logits.size(-1) <= 1024
        and read_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and write_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and decay_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and beta_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and erase_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (retention_prior is None or retention_prior.is_cuda)
        and (r_bias is None or r_bias.is_cuda)
        and (w_bias is None or w_bias.is_cuda)
    ):
        return _FusedReadWriteDecayH47CoupledPrep.apply(
            read_logits,
            write_logits,
            decay_logits,
            retention_prior,
            beta_logits,
            erase_logits,
            replenish_scale_h47,
            r_bias,
            w_bias,
        )

    H = read_logits.size(2)
    M = float(read_logits.size(3))
    half_h = H // 2

    rl = read_logits.float()
    if r_bias is not None:
        rl = rl + r_bias.float()
    if use_leaky_silu_slot:
        rl = 0.5 * rl + 0.5 * F.silu(rl)
    elif use_h47_leaky_silu_slot:
        rl_hi = rl[:, :, half_h:]
        rl = torch.cat((rl[:, :, :half_h], 0.5 * rl_hi + 0.5 * F.silu(rl_hi)), dim=2)
    read_weights = F.normalize(rl - rl.mean(dim=-1, keepdim=True), dim=-1, eps=1e-5)

    wl = write_logits.float()
    if w_bias is not None:
        wl = wl + w_bias.float()
    if use_leaky_silu_slot:
        wl = 0.5 * wl + 0.5 * F.silu(wl)
    elif use_h47_leaky_silu_slot:
        wl_hi = wl[:, :, half_h:]
        wl = torch.cat((wl[:, :, :half_h], 0.5 * wl_hi + 0.5 * F.silu(wl_hi)), dim=2)
    w_dir = F.normalize(wl - wl.mean(dim=-1, keepdim=True), dim=-1, eps=1e-5)

    if use_h47_antijensen_decay and retention_prior is not None and h47_prior_floor is not None:
        decay_lo = decay_logits[:, :, :half_h].float() + retention_prior[:, :, :half_h].float()
        td_base_lo = torch.sigmoid(decay_lo)
        prior_hi_eff = torch.maximum(retention_prior[:, :, half_h:].float(), h47_prior_floor.float())
        forget_prior_hi = torch.sigmoid(-prior_hi_eff)
        td_base_hi = 1.0 - forget_prior_hi * (2.0 * torch.sigmoid(-decay_logits[:, :, half_h:].float()))
        td_base = torch.cat((td_base_lo, td_base_hi), dim=2)
    else:
        decay_in = decay_logits.float()
        if retention_prior is not None:
            decay_in = decay_in + retention_prior.float()
        td_base = torch.sigmoid(decay_in)

    beta = torch.sigmoid(beta_logits.float()).unsqueeze(-1)
    if zero_erase:
        time_decay = td_base.clamp(min=1e-5, max=1.0)
        write_gate = beta * w_dir
        return read_weights, write_gate, time_decay

    el_f = erase_logits.float().unsqueeze(-1)
    if use_softerase:
        alpha_lo = (0.25 * F.softplus(4.0 * el_f[:, :, :half_h])).clamp(max=2.0)
        if use_h47_steep_shifted:
            alpha_hi = (0.125 * F.softplus(8.0 * (el_f[:, :, half_h:] - 0.5))).clamp(max=2.5)
        else:
            alpha_hi = (0.25 * F.softplus(4.0 * el_f[:, :, half_h:])).clamp(max=2.5)
    else:
        alpha_lo = F.relu(el_f[:, :, :half_h]).clamp(max=2.0)
        alpha_hi = F.relu(el_f[:, :, half_h:]).clamp(max=2.5)
    e_lo = (alpha_lo * (M * w_dir[:, :, :half_h].square())).clamp(max=10.0)
    e_hi = (alpha_hi * F.relu(M * w_dir[:, :, half_h:].square() - 1.5)).clamp(max=10.0)
    keep_lo = torch.exp(-e_lo)
    keep_hi = torch.exp(-e_hi)

    time_decay = (td_base * torch.cat((keep_lo, keep_hi), dim=2)).clamp(min=1e-5, max=1.0)
    rep_hi = torch.sigmoid(replenish_scale_h47.float()) * (1.0 - keep_hi)
    wg_lo = beta[:, :, :half_h] * w_dir[:, :, :half_h]
    wg_hi = (beta[:, :, half_h:] + rep_hi) * w_dir[:, :, half_h:]
    write_gate = torch.cat((wg_lo, wg_hi), dim=2)
    return read_weights, write_gate, time_decay


class _FusedSoftRMSNormWithEnergy(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        states: torch.Tensor,
        gn_weight: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
        energy_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_c = states.contiguous()
        w_c = gn_weight.contiguous()
        B, T, H, D = s_c.shape
        n_rows = B * T * H

        norm_out = torch.empty((B, T, H, D), device=s_c.device, dtype=out_dtype)
        e_out = torch.empty((B, T, H), device=s_c.device, dtype=energy_dtype)
        rstd = torch.empty((n_rows,), device=s_c.device, dtype=torch.float32)
        rms_e = torch.empty((n_rows,), device=s_c.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 64 else 4
        if n_rows > 0:
            grid = (triton.cdiv(n_rows, rows_per_cta),)
            _soft_rmsnorm_with_energy_fwd_kernel[grid](
                s_c,
                w_c,
                norm_out,
                e_out,
                rstd,
                rms_e,
                n_rows,
                D,
                float(eps),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )

        ctx.block_d = block_d
        ctx.save_for_backward(s_c, w_c, rstd, rms_e)
        return norm_out, e_out

    @staticmethod
    def backward(ctx, grad_norm: torch.Tensor | None, grad_e: torch.Tensor | None):
        if grad_norm is None and grad_e is None:
            return None, None, None, None, None

        s_c, w_c, rstd, rms_e = ctx.saved_tensors
        B, T, H, D = s_c.shape
        n_rows = B * T * H

        has_dnorm = grad_norm is not None
        has_de = grad_e is not None
        dummy = s_c.new_empty(1)
        dn_c = grad_norm.contiguous() if has_dnorm else dummy
        de_c = grad_e.contiguous() if has_de else dummy

        d_states = torch.empty_like(s_c)
        block_d = ctx.block_d
        step_rows = 8 if block_d <= 64 else 4
        rows_per_block = 256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        num_blocks = triton.cdiv(n_rows, rows_per_block) if n_rows > 0 else 0

        if num_blocks > 0:
            part_dw = torch.empty((num_blocks, D), device=s_c.device, dtype=torch.float32)
            _soft_rmsnorm_with_energy_bwd_kernel[(num_blocks,)](
                s_c,
                w_c,
                rstd,
                rms_e,
                dn_c,
                de_c,
                d_states,
                part_dw,
                n_rows,
                D,
                HAS_DNORM=has_dnorm,
                HAS_DE=has_de,
                ROWS_PER_BLOCK=rows_per_block,
                STEP_ROWS=step_rows,
                BLOCK_D=block_d,
                num_warps=4,
            )
            d_gn_weight = part_dw.sum(dim=0).to(w_c.dtype)
        else:
            d_gn_weight = torch.zeros_like(w_c)

        return d_states, d_gn_weight, None, None, None


def _fused_soft_rmsnorm_with_energy(
    states: torch.Tensor,
    gn_weight: torch.Tensor | None,
    eps: float,
    out_dtype: torch.dtype,
    energy_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused single-pass per-head Soft-RMSNorm + ``log1p(sqrt(mean(s^2) + 1e-6))``."""
    if (
        _HAS_TRITON
        and states.is_cuda
        and gn_weight is not None
        and gn_weight.is_cuda
        and states.size(-1) <= 1024
        and states.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and out_dtype in (torch.float32, torch.bfloat16, torch.float16)
        and energy_dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedSoftRMSNormWithEnergy.apply(
            states, gn_weight, float(eps), out_dtype, energy_dtype
        )
    s_fp32 = states.float()
    mean_sq = s_fp32.square().mean(dim=-1, keepdim=True)
    normed = s_fp32 * torch.rsqrt(mean_sq + float(eps))
    if gn_weight is not None:
        normed = normed * gn_weight.float()
    norm_states = normed.to(out_dtype)
    e_hit = torch.log1p(torch.sqrt(mean_sq.squeeze(-1) + 1e-6)).to(energy_dtype)
    return norm_states, e_hit


class _FusedSigmoidMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, og_logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        og_c = og_logits.contiguous()
        x_c = x.contiguous()
        out = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            _sigmoid_mul_fwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                og_c, x_c, out, x_c, n_elements, HAS_SCALE=False, BLOCK=BLOCK, num_warps=4
            )
        ctx.save_for_backward(og_c, x_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        og_c, x_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        d_og = torch.empty_like(og_c)
        d_x = torch.empty_like(x_c)
        n_elements = x_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            _sigmoid_mul_bwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                og_c, x_c, dy_c, d_og, d_x, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return d_og, d_x


def _fused_sigmoid_mul(og_logits: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Compute ``sigmoid(og_logits) * x`` in FP32 and cast to ``x.dtype``."""
    if (
        _HAS_TRITON
        and og_logits.is_cuda
        and x.is_cuda
        and og_logits.numel() == x.numel()
        and og_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedSigmoidMul.apply(og_logits, x)
    return (torch.sigmoid(og_logits.float()) * x.float()).to(x.dtype)


class _FusedQuadCausalConv1d(torch.autograd.Function):
    @staticmethod
    def forward(ctx, u, w_c4, w_r4, w_c2, w_r2, past, out_dtype):
        u_c = u.contiguous()
        B, T, C = u_c.shape
        K = w_c4.shape[-1]
        wc4_2d = w_c4.reshape(C, K).contiguous()
        wr4_2d = w_r4.reshape(C, K).contiguous()
        wc2_2d = w_c2.reshape(C, 2).contiguous()
        wr2_2d = w_r2.reshape(C, 2).contiguous()
        has_past = past is not None and K > 1
        past_c = past.contiguous() if has_past else u_c.new_empty(1)

        wh_pair = torch.empty((2, B, T, C), device=u_c.device, dtype=out_dtype)
        rh_pair = torch.empty((2, B, T, C), device=u_c.device, dtype=out_dtype)

        if B > 0 and T > 0:
            if K == 4:
                if C >= 256:
                    block_c, chunk_t, nw = 256, 128, 4
                elif C >= 128:
                    block_c, chunk_t, nw = 128, 64, 4
                else:
                    block_c = max(16, triton.next_power_of_2(C))
                    chunk_t, nw = 64, 2
                grid = (triton.cdiv(C, block_c), triton.cdiv(T, chunk_t), B)
                _quad_causal_conv1d_k4_fwd_kernel[grid](
                    u_c,
                    wc4_2d,
                    wr4_2d,
                    wc2_2d,
                    wr2_2d,
                    past_c,
                    wh_pair,
                    rh_pair,
                    B,
                    T,
                    C,
                    HAS_PAST=has_past,
                    CHUNK_T=chunk_t,
                    BLOCK_C=block_c,
                    num_warps=nw,
                )
            else:
                block_t = 16
                block_c = 32 if C >= 32 else max(16, triton.next_power_of_2(C))
                grid = (triton.cdiv(C, block_c), triton.cdiv(T, block_t), B)
                _quad_causal_conv1d_fwd_kernel[grid](
                    u_c,
                    wc4_2d,
                    wr4_2d,
                    wc2_2d,
                    wr2_2d,
                    past_c,
                    wh_pair,
                    rh_pair,
                    B,
                    T,
                    C,
                    K=K,
                    HAS_PAST=has_past,
                    BLOCK_T=block_t,
                    BLOCK_C=block_c,
                    num_warps=4,
                )

        ctx.K = K
        ctx.has_past = has_past
        ctx.wc4_dtype = w_c4.dtype
        ctx.wr4_dtype = w_r4.dtype
        ctx.wc2_dtype = w_c2.dtype
        ctx.wr2_dtype = w_r2.dtype
        ctx.save_for_backward(u_c, wc4_2d, wr4_2d, wc2_2d, wr2_2d, past_c)
        return wh_pair, rh_pair

    @staticmethod
    def backward(ctx, grad_wh_pair, grad_rh_pair):
        u_c, wc4_2d, wr4_2d, wc2_2d, wr2_2d, past_c = ctx.saved_tensors
        B, T, C = u_c.shape
        K = ctx.K

        dwh_c = (
            grad_wh_pair.contiguous()
            if grad_wh_pair is not None
            else torch.zeros((2, B, T, C), device=u_c.device, dtype=u_c.dtype)
        )
        drh_c = (
            grad_rh_pair.contiguous()
            if grad_rh_pair is not None
            else torch.zeros((2, B, T, C), device=u_c.device, dtype=u_c.dtype)
        )

        du = torch.empty_like(u_c)
        if B == 0 or T == 0:
            return (
                du,
                torch.zeros((C, 1, K), device=u_c.device, dtype=ctx.wc4_dtype),
                torch.zeros((C, 1, K), device=u_c.device, dtype=ctx.wr4_dtype),
                torch.zeros((C, 1, 2), device=u_c.device, dtype=ctx.wc2_dtype),
                torch.zeros((C, 1, 2), device=u_c.device, dtype=ctx.wr2_dtype),
                None,
                None,
            )

        if K == 4:
            if C >= 256:
                block_c, chunk_t, nw = 256, 128, 4
            elif C >= 128:
                block_c, chunk_t, nw = 128, 64, 4
            else:
                block_c = max(16, triton.next_power_of_2(C))
                chunk_t, nw = 64, 2
            nt_conv = triton.cdiv(T, chunk_t)
            part_dw = torch.empty((B * nt_conv, 12, C), device=u_c.device, dtype=torch.float32)
            grid = (triton.cdiv(C, block_c), nt_conv, B)
            _quad_causal_conv1d_k4_bwd_kernel[grid](
                u_c,
                wc4_2d,
                wr4_2d,
                wc2_2d,
                wr2_2d,
                past_c,
                dwh_c,
                drh_c,
                du,
                part_dw,
                B,
                T,
                C,
                nt_conv,
                HAS_PAST=ctx.has_past,
                CHUNK_T=chunk_t,
                BLOCK_C=block_c,
                num_warps=nw,
            )
            dw = part_dw.sum(dim=0)
            dwc4 = dw[0:4].t().contiguous().view(C, 1, 4).to(ctx.wc4_dtype)
            dwr4 = dw[4:8].t().contiguous().view(C, 1, 4).to(ctx.wr4_dtype)
            dwc2 = dw[8:10].t().contiguous().view(C, 1, 2).to(ctx.wc2_dtype)
            dwr2 = dw[10:12].t().contiguous().view(C, 1, 2).to(ctx.wr2_dtype)
            return du, dwc4, dwr4, dwc2, dwr2, None, None

        block_t = 16
        block_c = 32 if C >= 32 else max(16, triton.next_power_of_2(C))
        nt_conv = triton.cdiv(T, block_t)
        part_dwc4 = torch.empty((B * nt_conv, C, K), device=u_c.device, dtype=torch.float32)
        part_dwr4 = torch.empty((B * nt_conv, C, K), device=u_c.device, dtype=torch.float32)
        part_dwc2 = torch.empty((B * nt_conv, C, 2), device=u_c.device, dtype=torch.float32)
        part_dwr2 = torch.empty((B * nt_conv, C, 2), device=u_c.device, dtype=torch.float32)

        grid = (triton.cdiv(C, block_c), nt_conv, B)
        _quad_causal_conv1d_bwd_kernel[grid](
            u_c,
            wc4_2d,
            wr4_2d,
            wc2_2d,
            wr2_2d,
            past_c,
            dwh_c,
            drh_c,
            du,
            part_dwc4,
            part_dwr4,
            part_dwc2,
            part_dwr2,
            B,
            T,
            C,
            nt_conv,
            K=K,
            HAS_PAST=ctx.has_past,
            BLOCK_T=block_t,
            BLOCK_C=block_c,
            num_warps=4,
        )

        dwc4 = part_dwc4.sum(dim=0).view(C, 1, K).to(ctx.wc4_dtype)
        dwr4 = part_dwr4.sum(dim=0).view(C, 1, K).to(ctx.wr4_dtype)
        dwc2 = part_dwc2.sum(dim=0).view(C, 1, 2).to(ctx.wc2_dtype)
        dwr2 = part_dwr2.sum(dim=0).view(C, 1, 2).to(ctx.wr2_dtype)
        return du, dwc4, dwr4, dwc2, dwr2, None, None


def _fused_quad_causal_conv1d(
    u: torch.Tensor,
    w_c4: torch.Tensor,
    w_r4: torch.Tensor,
    w_c2: torch.Tensor,
    w_r2: torch.Tensor,
    past_key_value: torch.Tensor | None = None,
    use_cache: bool = False,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Fused single-read quad strictly-causal depthwise Conv1d returning ``(2, B, T, C)`` pairs."""
    B, T, C = u.shape
    k = w_c4.shape[-1]
    if past_key_value is not None and k > 1:
        if past_key_value.shape != (B, C, k - 1):
            raise ValueError(
                f"Expected conv cache shape {(B, C, k - 1)}, "
                f"got {tuple(past_key_value.shape)}"
            )
    target_dtype = u.dtype if out_dtype is None else out_dtype
    wh_pair, rh_pair = _FusedQuadCausalConv1d.apply(
        u, w_c4, w_r4, w_c2, w_r2, past_key_value, target_dtype
    )

    next_past = None
    if use_cache:
        if k == 1:
            next_past = u.new_empty((B, C, 0))
        elif T >= k - 1:
            next_past = u[:, -(k - 1) :, :].transpose(1, 2).contiguous()
        elif past_key_value is None:
            next_past = F.pad(u.transpose(1, 2), ((k - 1) - T, 0))
        else:
            next_past = torch.cat((past_key_value[:, :, T:], u.transpose(1, 2)), dim=-1)

    return wh_pair, rh_pair, next_past


class _FusedShortDCScanSub(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        states: torch.Tensor,
        time_decay: torch.Tensor,
        beta_logits: torch.Tensor,
        write_val: torch.Tensor,
        gamma_logits: torch.Tensor,
        dc_init: torch.Tensor | None,
        read_before_write: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        s_c = states.float().contiguous()
        td_c = time_decay.float().contiguous()
        bl_c = beta_logits.contiguous()
        wv_c = write_val.float().contiguous()
        gl_c = gamma_logits.contiguous()
        has_init = dc_init is not None
        init_c = dc_init.float().contiguous() if has_init else s_c.new_empty(1)

        B, T, H, D = s_c.shape
        M = td_c.shape[-1]
        half_h = H // 2
        bt = 64
        nt = triton.cdiv(T, bt) if T > 0 else 0
        block_m = max(16, triton.next_power_of_2(M))
        block_d = max(16, triton.next_power_of_2(D))

        a_dc = torch.empty((B, T, half_h), device=s_c.device, dtype=torch.float32)
        chunk_p = torch.empty((B * half_h, nt), device=s_c.device, dtype=torch.float32)
        chunk_s = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
        h_ckpt = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
        final_dc = torch.empty((B, half_h, D), device=s_c.device, dtype=torch.float32)
        out = torch.empty_like(s_c)

        if B > 0 and T > 0:
            _short_dc_chunk_reduce_fwd_kernel[(B * half_h, nt)](
                td_c,
                bl_c,
                wv_c,
                a_dc,
                chunk_p,
                chunk_s,
                T,
                H,
                M,
                D,
                nt,
                HALF_H=half_h,
                BT=bt,
                BLOCK_M=block_m,
                BLOCK_D=block_d,
                num_warps=2,
            )
            _short_dc_interchunk_fwd_kernel[(B * half_h,)](
                chunk_p,
                chunk_s,
                init_c,
                h_ckpt,
                final_dc,
                D,
                nt,
                HAS_INIT=has_init,
                BLOCK_D=block_d,
                num_warps=2,
            )
            _short_dc_apply_fwd_kernel[(B * H, nt)](
                s_c,
                a_dc,
                bl_c,
                wv_c,
                gl_c,
                h_ckpt,
                out,
                T,
                H,
                D,
                nt,
                HALF_H=half_h,
                READ_BEFORE_WRITE=bool(read_before_write),
                BT=bt,
                BLOCK_D=block_d,
                num_warps=2,
            )

        ctx.M = M
        ctx.bt = bt
        ctx.nt = nt
        ctx.block_m = block_m
        ctx.block_d = block_d
        ctx.has_init = has_init
        ctx.read_before_write = bool(read_before_write)
        ctx.td_dtype = time_decay.dtype
        # Only tiny (a_dc, chunk_p, h_ckpt) are newly saved (~1.5 MiB/L); bl_c & wv_c are already saved!
        ctx.save_for_backward(a_dc, chunk_p, h_ckpt, bl_c, wv_c, gl_c)
        return out, final_dc

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None, grad_final_dc: torch.Tensor | None):
        if grad_out is None and grad_final_dc is None:
            return None, None, None, None, None, None, None

        a_dc, chunk_p, h_ckpt, bl_c, wv_c, gl_c = ctx.saved_tensors
        B, T, H, D = wv_c.shape
        M = ctx.M
        half_h = H // 2
        bt = ctx.bt
        nt = ctx.nt
        has_grad_y = grad_out is not None
        has_grad_final = grad_final_dc is not None
        dummy = wv_c.new_empty(1)

        dy_c = grad_out.float().contiguous() if has_grad_y else dummy
        gf_c = grad_final_dc.float().contiguous() if has_grad_final else dummy

        d_td = torch.zeros((B, T, H, M), device=wv_c.device, dtype=ctx.td_dtype)
        d_bl = torch.zeros_like(bl_c)
        d_wv = torch.zeros_like(wv_c)
        d_gl = torch.empty_like(gl_c)
        d_init = (
            torch.empty((B, half_h, D), device=wv_c.device, dtype=torch.float32)
            if ctx.has_init
            else dummy
        )

        if B > 0 and T > 0:
            d_state_chunk = torch.zeros((B * half_h, nt, D), device=wv_c.device, dtype=torch.float32)
            if has_grad_y:
                _short_dc_chunk_reduce_bwd_kernel[(B * half_h, nt)](
                    a_dc,
                    gl_c,
                    dy_c,
                    d_state_chunk,
                    T,
                    H,
                    D,
                    nt,
                    HALF_H=half_h,
                    READ_BEFORE_WRITE=ctx.read_before_write,
                    BT=bt,
                    BLOCK_D=ctx.block_d,
                    num_warps=2,
                )

            dh_end = torch.empty((B * half_h, nt, D), device=wv_c.device, dtype=torch.float32)
            _short_dc_interchunk_bwd_kernel[(B * half_h,)](
                chunk_p,
                d_state_chunk,
                gf_c,
                dh_end,
                d_init,
                D,
                nt,
                HAS_INIT=ctx.has_init,
                HAS_GRAD_FINAL=has_grad_final,
                BLOCK_D=ctx.block_d,
                num_warps=2,
            )
            del d_state_chunk

            chunk_buf = torch.empty((B * half_h, nt, bt, D), device=wv_c.device, dtype=torch.float32)
            _short_dc_bwd_grad_kernel[(B * half_h, nt)](
                a_dc,
                bl_c,
                wv_c,
                gl_c,
                h_ckpt,
                dh_end,
                chunk_buf,
                dy_c,
                d_td,
                d_bl,
                d_wv,
                d_gl,
                T,
                H,
                M,
                D,
                nt,
                HALF_H=half_h,
                HAS_GRAD_Y=has_grad_y,
                READ_BEFORE_WRITE=ctx.read_before_write,
                BT=bt,
                BLOCK_M=ctx.block_m,
                BLOCK_D=ctx.block_d,
                num_warps=2,
            )
            del chunk_buf, dh_end

        return (
            dy_c if has_grad_y else None,
            d_td,
            d_bl,
            d_wv,
            d_gl,
            (d_init if ctx.has_init else None),
            None,
        )


def _fused_short_dc_scan_sub(
    states: torch.Tensor,
    time_decay: torch.Tensor,
    beta_logits: torch.Tensor,
    write_val: torch.Tensor,
    gamma_logits: torch.Tensor,
    dc_init: torch.Tensor | None = None,
    read_before_write: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused native-layout chunked short-head 1-slot DC scan + baseline subtraction."""
    if (
        _HAS_TRITON
        and states.is_cuda
        and time_decay.is_cuda
        and beta_logits.is_cuda
        and write_val.is_cuda
        and gamma_logits.is_cuda
        and states.size(-1) <= 1024
        and time_decay.size(-1) <= 1024
        and (dc_init is None or dc_init.is_cuda)
    ):
        return _FusedShortDCScanSub.apply(
            states,
            time_decay,
            beta_logits,
            write_val,
            gamma_logits,
            dc_init,
            bool(read_before_write),
        )
    batch_size, seq_len, num_heads, head_dim = states.shape
    half_heads = num_heads // 2
    a_dc = time_decay[:, :, :half_heads].float().mean(dim=-1, keepdim=True)
    b_dc = torch.sigmoid(beta_logits[:, :, :half_heads].float()).unsqueeze(-1)
    dc_inc = parallel_associative_scan(
        a_dc,
        b_dc * write_val[:, :, :half_heads].float().contiguous(),
        initial=dc_init,
    )
    if read_before_write:
        init_dc = (
            torch.zeros(
                batch_size,
                half_heads,
                head_dim,
                device=dc_inc.device,
                dtype=torch.float32,
            )
            if dc_init is None
            else dc_init.float()
        )
        if seq_len == 1:
            dc_read = init_dc.unsqueeze(1)
        else:
            dc_read = torch.cat((init_dc.unsqueeze(1), dc_inc[:, :-1]), dim=1)
    else:
        dc_read = dc_inc
    gamma_dc = torch.tanh(gamma_logits.float()).unsqueeze(-1)
    out = torch.cat(
        (states[:, :, :half_heads].float() - gamma_dc * dc_read, states[:, :, half_heads:].float()),
        dim=2,
    )
    return out, dc_inc[:, -1]


class _FusedGroupedHeadProj(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        # x: (B, T, H, D), w: (H, D, K) -> out: (B, T, H * K) in x.dtype
        x_c = x.contiguous()
        w_c = w.contiguous()
        B, T, H, D = x_c.shape
        K = w_c.shape[-1]
        bt_total = B * T

        out = torch.empty((B, T, H * K), device=x_c.device, dtype=x_c.dtype)
        block_bt = 32
        block_d = max(16, triton.next_power_of_2(D))
        block_k = max(16, triton.next_power_of_2(K))
        if x_c.dtype == torch.bfloat16:
            dot_mode = 1
        elif x_c.dtype == torch.float16:
            dot_mode = 2
        else:
            dot_mode = 0

        if bt_total > 0:
            grid = (H, triton.cdiv(bt_total, block_bt))
            _grouped_head_proj_fwd_kernel[grid](
                x_c,
                w_c,
                out,
                bt_total,
                H,
                D,
                K,
                DOT_MODE=dot_mode,
                BLOCK_BT=block_bt,
                BLOCK_D=block_d,
                BLOCK_K=block_k,
                num_warps=4,
            )

        ctx.dot_mode = dot_mode
        ctx.block_d = block_d
        ctx.block_k = block_k
        ctx.w_dtype = w_c.dtype
        ctx.save_for_backward(x_c, w_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        x_c, w_c = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        B, T, H, D = x_c.shape
        K = w_c.shape[-1]
        bt_total = B * T

        dx = torch.empty_like(x_c)
        if bt_total > 0:
            block_bt_dx = 32
            _grouped_head_proj_bwd_dx_kernel[(H, triton.cdiv(bt_total, block_bt_dx))](
                w_c,
                dy_c,
                dx,
                bt_total,
                H,
                D,
                K,
                DOT_MODE=ctx.dot_mode,
                BLOCK_BT=block_bt_dx,
                BLOCK_D=ctx.block_d,
                BLOCK_K=ctx.block_k,
                num_warps=4,
            )
            step_bt = 32
            block_bt = 128 if bt_total >= 128 else max(step_bt, triton.next_power_of_2(max(bt_total, 1)))
            num_bt_blocks = triton.cdiv(bt_total, block_bt)
            part_dw = torch.empty((num_bt_blocks, H, D, K), device=x_c.device, dtype=torch.float32)
            _grouped_head_proj_bwd_dw_kernel[(H, num_bt_blocks)](
                x_c,
                dy_c,
                part_dw,
                bt_total,
                H,
                D,
                K,
                DOT_MODE=ctx.dot_mode,
                BLOCK_BT=block_bt,
                STEP_BT=step_bt,
                BLOCK_D=ctx.block_d,
                BLOCK_K=ctx.block_k,
                num_warps=4,
            )
            dw = part_dw.sum(dim=0).to(ctx.w_dtype)
        else:
            dw = torch.zeros_like(w_c)

        return dx, dw


def _fused_grouped_head_proj(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Native-layout per-head projection ``einsum('bthd,hdk->bthk', x, w).reshape(B, T, H*K)``."""
    if (
        _HAS_TRITON
        and x.is_cuda
        and w.is_cuda
        and x.size(-1) <= 256
        and w.size(-1) <= 256
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedGroupedHeadProj.apply(x, w)
    B, T, H, _ = x.shape
    return torch.einsum("bthd,hdk->bthk", x, w.to(x.dtype)).reshape(B, T, H * w.size(-1))


# =============================================================================
# Module 3B: Autograd Functions for Iris-1C-v5 Phase-2 SM80 Fused Path
# =============================================================================


class _FusedBandsplitWHProj(torch.autograd.Function):
    """Fused 2D cuBLASLt projections for band-split write_gate + decay_down/tanh/up (+ optional beta + erase + decay_pre_add)."""

    @staticmethod
    def forward(
        ctx,
        wh_pair: torch.Tensor,
        w_write: torch.Tensor,
        w_dd: torch.Tensor,
        w_du: torch.Tensor,
        w_beta: torch.Tensor | None,
        w_erase: torch.Tensor | None,
        decay_pre_add: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        wh_c = wh_pair.contiguous()
        _, B, T, C = wh_c.shape
        bt = B * T
        dtype = wh_c.dtype
        has_b = w_beta is not None
        has_e = w_erase is not None
        has_dadd = decay_pre_add is not None
        half_gate = w_write.size(0) // 2
        R = w_dd.size(0)
        half_hb = (w_beta.size(0) // 2) if has_b else 0
        half_he = (w_erase.size(0) // 2) if has_e else 0
        P = half_gate + R + half_hb + half_he

        w_w = w_write.to(dtype)
        w_d = w_dd.to(dtype)
        w_u = w_du.to(dtype)
        parts0 = [w_w[:half_gate], w_d]
        parts1 = [w_w[half_gate:], w_d]
        if has_b:
            w_b = w_beta.to(dtype)
            parts0.append(w_b[:half_hb])
            parts1.append(w_b[half_hb:])
        if has_e:
            w_e = w_erase.to(dtype)
            parts0.append(w_e[:half_he])
            parts1.append(w_e[half_he:])
        W0 = torch.cat(parts0, dim=0).contiguous()
        W1 = torch.cat(parts1, dim=0).contiguous()
        w_du0 = w_u[:half_gate].contiguous()
        w_du1 = w_u[half_gate:].contiguous()

        wh_2d = wh_c.view(2, bt, C)
        packed = torch.empty((2, bt, P), device=wh_c.device, dtype=dtype)
        decay_h = torch.empty((2, bt, R), device=wh_c.device, dtype=dtype)
        td_band = torch.empty((2, bt, half_gate), device=wh_c.device, dtype=dtype)
        if has_dadd:
            if (
                decay_pre_add.dtype == dtype
                and decay_pre_add.ndim == 3
                and decay_pre_add.stride(2) == 1
                and (
                    decay_pre_add.size(0) <= 1
                    or decay_pre_add.stride(0) == decay_pre_add.size(1) * decay_pre_add.stride(1)
                )
            ):
                dadd_c = decay_pre_add
                stride_add = decay_pre_add.stride(1)
            else:
                dadd_c = decay_pre_add.to(dtype).contiguous().view(bt, R)
                stride_add = R
        else:
            dadd_c = wh_c.new_empty(1)
            stride_add = R

        if bt > 0:
            torch.mm(wh_2d[0], W0.t(), out=packed[0])
            torch.mm(wh_2d[1], W1.t(), out=packed[1])

            block_r = max(16, triton.next_power_of_2(R))
            rows_per_cta = 8 if block_r <= 64 else 4
            _packed_tanh_fwd_kernel[(triton.cdiv(2 * bt, rows_per_cta),)](
                packed,
                dadd_c,
                decay_h,
                2 * bt,
                bt,
                stride_add,
                STRIDE_IN=P,
                OFF_COL=half_gate,
                R=R,
                HAS_ADD=has_dadd,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_R=block_r,
                num_warps=4,
            )

            torch.mm(decay_h[0], w_du0.t(), out=td_band[0])
            torch.mm(decay_h[1], w_du1.t(), out=td_band[1])

        ctx.has_b = has_b
        ctx.has_e = has_e
        ctx.has_dadd = has_dadd
        ctx.half_gate = half_gate
        ctx.R = R
        ctx.half_hb = half_hb
        ctx.half_he = half_he
        ctx.P = P
        ctx.w_write_dtype = w_write.dtype
        ctx.w_dd_dtype = w_dd.dtype
        ctx.w_du_dtype = w_du.dtype
        ctx.w_beta_dtype = w_beta.dtype if has_b else torch.float32
        ctx.w_erase_dtype = w_erase.dtype if has_e else torch.float32
        ctx.dadd_dtype = decay_pre_add.dtype if has_dadd else torch.float32
        ctx.save_for_backward(wh_c, W0, W1, decay_h, w_du0, w_du1)
        return packed.view(2, B, T, P), td_band.view(2, B, T, half_gate)

    @staticmethod
    def backward(ctx, grad_packed: torch.Tensor | None, grad_td_band: torch.Tensor | None):
        if grad_packed is None and grad_td_band is None:
            return None, None, None, None, None, None, None

        wh_c, W0, W1, decay_h, w_du0, w_du1 = ctx.saved_tensors
        _, B, T, C = wh_c.shape
        bt = B * T
        dtype = wh_c.dtype
        half_gate = ctx.half_gate
        R = ctx.R
        half_hb = ctx.half_hb
        half_he = ctx.half_he
        P = ctx.P

        if bt == 0:
            return (
                torch.empty_like(wh_c),
                torch.zeros((2 * half_gate, C), device=wh_c.device, dtype=ctx.w_write_dtype),
                torch.zeros((R, C), device=wh_c.device, dtype=ctx.w_dd_dtype),
                torch.zeros((2 * half_gate, R), device=wh_c.device, dtype=ctx.w_du_dtype),
                (
                    torch.zeros((2 * half_hb, C), device=wh_c.device, dtype=ctx.w_beta_dtype)
                    if ctx.has_b
                    else None
                ),
                (
                    torch.zeros((2 * half_he, C), device=wh_c.device, dtype=ctx.w_erase_dtype)
                    if ctx.has_e
                    else None
                ),
                (
                    torch.empty((B, T, R), device=wh_c.device, dtype=ctx.dadd_dtype)
                    if ctx.has_dadd
                    else None
                ),
            )

        if grad_packed is not None:
            d_packed = grad_packed.to(dtype).contiguous().view(2, bt, P)
        else:
            d_packed = torch.zeros((2, bt, P), device=wh_c.device, dtype=dtype)

        block_r = max(16, triton.next_power_of_2(R))
        rows_per_cta = 8 if block_r <= 64 else 4
        d_dadd = (
            torch.empty((bt, R), device=wh_c.device, dtype=ctx.dadd_dtype)
            if ctx.has_dadd
            else None
        )
        if grad_td_band is not None:
            g_td = grad_td_band.to(dtype).contiguous().view(2, bt, half_gate)
            d_decay_h = torch.empty((2, bt, R), device=wh_c.device, dtype=dtype)
            torch.mm(g_td[0], w_du0, out=d_decay_h[0])
            torch.mm(g_td[1], w_du1, out=d_decay_h[1])

            dw_du_cat = torch.empty((2 * half_gate, R), device=wh_c.device, dtype=dtype)
            torch.mm(g_td[0].t(), decay_h[0], out=dw_du_cat[:half_gate])
            torch.mm(g_td[1].t(), decay_h[1], out=dw_du_cat[half_gate:])
            dw_du = dw_du_cat.to(ctx.w_du_dtype)

            if ctx.has_dadd:
                _packed_tanh_bwd_add_kernel[(triton.cdiv(bt, rows_per_cta),)](
                    decay_h,
                    d_decay_h,
                    d_packed,
                    d_dadd,
                    bt,
                    STRIDE_OUT=P,
                    OFF_COL=half_gate,
                    R=R,
                    HAS_DY=True,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_R=block_r,
                    num_warps=4,
                )
            else:
                _packed_tanh_bwd_kernel[(triton.cdiv(2 * bt, rows_per_cta),)](
                    decay_h,
                    d_decay_h,
                    d_packed,
                    2 * bt,
                    STRIDE_OUT=P,
                    OFF_COL=half_gate,
                    R=R,
                    HAS_DY=True,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_R=block_r,
                    num_warps=4,
                )
            del d_decay_h
        else:
            dw_du = torch.zeros((2 * half_gate, R), device=wh_c.device, dtype=ctx.w_du_dtype)
            if ctx.has_dadd:
                _packed_tanh_bwd_add_kernel[(triton.cdiv(bt, rows_per_cta),)](
                    decay_h,
                    decay_h,
                    d_packed,
                    d_dadd,
                    bt,
                    STRIDE_OUT=P,
                    OFF_COL=half_gate,
                    R=R,
                    HAS_DY=False,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_R=block_r,
                    num_warps=4,
                )
            else:
                _packed_tanh_bwd_kernel[(triton.cdiv(2 * bt, rows_per_cta),)](
                    decay_h,
                    decay_h,
                    d_packed,
                    2 * bt,
                    STRIDE_OUT=P,
                    OFF_COL=half_gate,
                    R=R,
                    HAS_DY=False,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_R=block_r,
                    num_warps=4,
                )

        wh_2d = wh_c.view(2, bt, C)
        d_wh = torch.empty((2, bt, C), device=wh_c.device, dtype=dtype)
        torch.mm(d_packed[0], W0, out=d_wh[0])
        torch.mm(d_packed[1], W1, out=d_wh[1])

        dW0 = torch.mm(d_packed[0].t(), wh_2d[0])
        dW1 = torch.mm(d_packed[1].t(), wh_2d[1])

        off_b = half_gate + R
        dw_write = torch.cat((dW0[:half_gate], dW1[:half_gate]), dim=0).to(ctx.w_write_dtype)
        dw_dd = (dW0[half_gate:off_b].float() + dW1[half_gate:off_b].float()).to(ctx.w_dd_dtype)
        off_e = off_b + half_hb
        dw_beta = (
            torch.cat((dW0[off_b:off_e], dW1[off_b:off_e]), dim=0).to(ctx.w_beta_dtype)
            if ctx.has_b
            else None
        )
        dw_erase = (
            torch.cat((dW0[off_e:P], dW1[off_e:P]), dim=0).to(ctx.w_erase_dtype)
            if ctx.has_e
            else None
        )
        return (
            d_wh.view(2, B, T, C),
            dw_write,
            dw_dd,
            dw_du,
            dw_beta,
            dw_erase,
            d_dadd.view(B, T, R) if ctx.has_dadd else None,
        )


class _FusedBandsplitRHProj(torch.autograd.Function):
    """Fused 2D cuBLASLt projections for band-split read_gate + optional dc_proj_short."""

    @staticmethod
    def forward(
        ctx,
        rh_pair: torch.Tensor,
        w_read: torch.Tensor,
        w_dc: torch.Tensor | None,
        b_dc: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        rh_c = rh_pair.contiguous()
        _, B, T, C = rh_c.shape
        bt = B * T
        dtype = rh_c.dtype
        half_gate = w_read.size(0) // 2
        has_dc = w_dc is not None
        has_b_dc = has_dc and (b_dc is not None)

        w_r = w_read.to(dtype)
        W_r1 = w_r[half_gate:].contiguous()
        if has_dc:
            half_h = w_dc.size(0)
            pad_cols = (8 - (half_gate + half_h) % 8) % 8
            P_r0 = half_gate + half_h + pad_cols
            w_d = w_dc.to(dtype)
            if pad_cols > 0:
                W_r0 = torch.cat(
                    (
                        w_r[:half_gate],
                        w_d,
                        torch.zeros((pad_cols, C), device=rh_c.device, dtype=dtype),
                    ),
                    dim=0,
                ).contiguous()
            else:
                W_r0 = torch.cat((w_r[:half_gate], w_d), dim=0).contiguous()
        else:
            half_h = 0
            pad_cols = 0
            P_r0 = half_gate
            W_r0 = w_r[:half_gate].contiguous()

        rh_2d = rh_c.view(2, bt, C)
        rg0 = torch.empty((bt, P_r0), device=rh_c.device, dtype=dtype)
        rg1 = torch.empty((bt, half_gate), device=rh_c.device, dtype=dtype)
        gamma_logits = (
            torch.empty((B, T, half_h), device=rh_c.device, dtype=dtype) if has_dc else None
        )

        if bt > 0:
            torch.mm(rh_2d[0], W_r0.t(), out=rg0)
            torch.mm(rh_2d[1], W_r1.t(), out=rg1)
            if has_dc:
                block_k = max(16, triton.next_power_of_2(half_h))
                rows_per_cta = 32
                dummy = rh_c.new_empty(1)
                _extract_bias_fwd_kernel[(triton.cdiv(bt, rows_per_cta),)](
                    rg0,
                    b_dc.contiguous() if has_b_dc else dummy,
                    gamma_logits,
                    bt,
                    STRIDE_SRC=P_r0,
                    OFF_COL=half_gate,
                    K=half_h,
                    HAS_BIAS=has_b_dc,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_K=block_k,
                    num_warps=4,
                )

        ctx.half_gate = half_gate
        ctx.half_h = half_h
        ctx.pad_cols = pad_cols
        ctx.P_r0 = P_r0
        ctx.has_dc = has_dc
        ctx.has_b_dc = has_b_dc
        ctx.w_read_dtype = w_read.dtype
        ctx.w_dc_dtype = w_dc.dtype if has_dc else torch.float32
        ctx.b_dc_dtype = b_dc.dtype if has_b_dc else torch.float32
        ctx.save_for_backward(rh_c, W_r0, W_r1)
        return rg0.view(B, T, P_r0), rg1.view(B, T, half_gate), gamma_logits

    @staticmethod
    def backward(
        ctx,
        grad_rg0: torch.Tensor | None,
        grad_rg1: torch.Tensor | None,
        grad_gamma: torch.Tensor | None,
    ):
        if grad_rg0 is None and grad_rg1 is None and grad_gamma is None:
            return None, None, None, None

        rh_c, W_r0, W_r1 = ctx.saved_tensors
        _, B, T, C = rh_c.shape
        bt = B * T
        dtype = rh_c.dtype
        half_gate = ctx.half_gate
        half_h = ctx.half_h
        P_r0 = ctx.P_r0

        if bt == 0:
            return (
                torch.empty_like(rh_c),
                torch.zeros((2 * half_gate, C), device=rh_c.device, dtype=ctx.w_read_dtype),
                (
                    torch.zeros((half_h, C), device=rh_c.device, dtype=ctx.w_dc_dtype)
                    if ctx.has_dc
                    else None
                ),
                (
                    torch.zeros((half_h,), device=rh_c.device, dtype=ctx.b_dc_dtype)
                    if ctx.has_b_dc
                    else None
                ),
            )

        rh_2d = rh_c.view(2, bt, C)
        d_rh = torch.empty((2, bt, C), device=rh_c.device, dtype=dtype)

        if grad_rg0 is not None or (ctx.has_dc and grad_gamma is not None):
            if grad_rg0 is not None:
                d_rg0 = grad_rg0.to(dtype).contiguous().view(bt, P_r0)
            else:
                d_rg0 = torch.zeros((bt, P_r0), device=rh_c.device, dtype=dtype)
            if ctx.has_dc:
                pad_total = half_h + ctx.pad_cols
                block_p = max(16, triton.next_power_of_2(pad_total))
                rows_per_cta = 32
                has_dg = grad_gamma is not None
                dg_c = grad_gamma.to(dtype).contiguous() if has_dg else rh_c.new_empty(1)
                _scatter_gamma_bwd_kernel[(triton.cdiv(bt, rows_per_cta),)](
                    dg_c,
                    d_rg0,
                    bt,
                    STRIDE_DST=P_r0,
                    OFF_COL=half_gate,
                    K=half_h,
                    PAD_TOTAL=pad_total,
                    HAS_DGAMMA=has_dg,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_P=block_p,
                    num_warps=4,
                )
                db_dc = (
                    grad_gamma.sum(dim=(0, 1), dtype=torch.float32).to(ctx.b_dc_dtype)
                    if (ctx.has_b_dc and has_dg)
                    else (
                        torch.zeros((half_h,), device=rh_c.device, dtype=ctx.b_dc_dtype)
                        if ctx.has_b_dc
                        else None
                    )
                )
            else:
                db_dc = None
            torch.mm(d_rg0, W_r0, out=d_rh[0])
            dW_r0 = torch.mm(d_rg0.t(), rh_2d[0])
        else:
            d_rh[0].zero_()
            dW_r0 = torch.zeros_like(W_r0)
            db_dc = (
                torch.zeros((half_h,), device=rh_c.device, dtype=ctx.b_dc_dtype)
                if ctx.has_b_dc
                else None
            )

        if grad_rg1 is not None:
            d_rg1 = grad_rg1.to(dtype).contiguous().view(bt, half_gate)
            torch.mm(d_rg1, W_r1, out=d_rh[1])
            dW_r1 = torch.mm(d_rg1.t(), rh_2d[1])
        else:
            d_rh[1].zero_()
            dW_r1 = torch.zeros_like(W_r1)

        dw_read = torch.cat((dW_r0[:half_gate], dW_r1), dim=0).to(ctx.w_read_dtype)
        dw_dc = (
            dW_r0[half_gate : half_gate + half_h].to(ctx.w_dc_dtype) if ctx.has_dc else None
        )
        return d_rh.view(2, B, T, C), dw_read, dw_dc, db_dc


class _FusedReadWriteDecayPrepBand(torch.autograd.Function):
    """Zero-transpose native band-split read/write/decay/erase prep (Plan A, Plan B & v6)."""

    @staticmethod
    def forward(
        ctx,
        rg0: torch.Tensor,
        rg1: torch.Tensor,
        wh_packed: torch.Tensor,
        td_band: torch.Tensor,
        retention_prior: torch.Tensor | None,
        b_beta: torch.Tensor | None,
        b_erase: torch.Tensor | None,
        replenish_scale_h47: torch.Tensor | None,
        r_bias: torch.Tensor | None,
        w_bias: torch.Tensor | None,
        num_heads: int,
        num_slots: int,
        off_beta: int,
        off_erase: int,
        coupled_h47: bool,
        return_short_dc: bool,
        be_u: torch.Tensor | None = None,
        has_be_key: bool = False,
        use_softerase: bool = False,
        zero_erase: bool = False,
        use_h47_steep_shifted: bool = False,
        use_leaky_silu_slot: bool = False,
        use_h47_leaky_silu_slot: bool = False,
        use_h47_antijensen_decay: bool = False,
        h47_prior_floor: torch.Tensor | None = None,
    ):
        rg0_c = rg0.contiguous()
        rg1_c = rg1.contiguous()
        wp_c = wh_packed.contiguous()
        td_c = td_band.contiguous()

        B, T, stride_rg0 = rg0_c.shape
        H = int(num_heads)
        M = int(num_slots)
        half_h = H // 2
        bt_total = B * T
        n_rows = bt_total * H
        stride_wp = wp_c.shape[-1]

        zero_erase_b = bool(zero_erase)
        coupled_b = bool(coupled_h47) and (not zero_erase_b)
        has_be_u = be_u is not None
        has_be_key_b = bool(has_be_key)
        use_softerase_b = bool(use_softerase) and (not zero_erase_b)
        use_h47_steep_b = bool(use_h47_steep_shifted) and use_softerase_b and coupled_b
        use_leaky_silu_b = bool(use_leaky_silu_slot)
        use_h47_leaky_silu_b = bool(use_h47_leaky_silu_slot) and (not use_leaky_silu_b)
        has_prior = retention_prior is not None
        use_h47_antijensen_b = (
            bool(use_h47_antijensen_decay) and has_prior and (h47_prior_floor is not None)
        )
        has_b_beta = b_beta is not None
        has_b_erase = (b_erase is not None) and (not zero_erase_b)
        has_r_bias = r_bias is not None
        has_w_bias = w_bias is not None
        dummy = rg0_c.new_empty(1)

        be_u_c = be_u.contiguous() if has_be_u else dummy
        prior_c = retention_prior.contiguous() if has_prior else dummy
        floor_c = h47_prior_floor.contiguous() if use_h47_antijensen_b else dummy
        bb_c = b_beta.contiguous() if has_b_beta else dummy
        be_c = b_erase.contiguous() if has_b_erase else dummy
        rep_c = (
            replenish_scale_h47.contiguous()
            if (coupled_b and replenish_scale_h47 is not None)
            else dummy
        )
        rb_c = r_bias.contiguous() if has_r_bias else dummy
        wb_c = w_bias.contiguous() if has_w_bias else dummy

        rw_out = torch.empty((B, T, H, M), device=rg0_c.device, dtype=torch.float32)
        w_out = torch.empty((B, T, H, M), device=rg0_c.device, dtype=torch.float32)
        td_out = torch.empty((B, T, H, M), device=rg0_c.device, dtype=torch.float32)
        r_mean = torch.empty((n_rows,), device=rg0_c.device, dtype=torch.float32)
        r_norm = torch.empty((n_rows,), device=rg0_c.device, dtype=torch.float32)
        a_dc = (
            torch.empty((B, T, half_h), device=rg0_c.device, dtype=torch.float32)
            if return_short_dc
            else dummy
        )
        b_dc = (
            torch.empty((B, T, half_h), device=rg0_c.device, dtype=torch.float32)
            if return_short_dc
            else dummy
        )

        block_m = max(16, triton.next_power_of_2(M))
        rows_per_cta = 8 if block_m <= 64 else 4
        if bt_total > 0:
            _read_write_decay_prep_band_fwd_kernel[(H, triton.cdiv(bt_total, rows_per_cta))](
                rg0_c,
                rg1_c,
                wp_c,
                be_u_c,
                td_c,
                prior_c,
                floor_c,
                bb_c,
                be_c,
                rep_c,
                rb_c,
                wb_c,
                rw_out,
                w_out,
                td_out,
                r_mean,
                r_norm,
                a_dc,
                b_dc,
                bt_total,
                H=H,
                M=M,
                STRIDE_RG0=stride_rg0,
                STRIDE_WP=stride_wp,
                OFF_BETA=int(off_beta),
                OFF_ERASE=int(off_erase),
                HALF_H=half_h,
                COUPLED_H47=coupled_b,
                HAS_BE_U=has_be_u,
                HAS_PRIOR=has_prior,
                HAS_B_BETA=has_b_beta,
                HAS_B_ERASE=has_b_erase,
                HAS_R_BIAS=has_r_bias,
                HAS_W_BIAS=has_w_bias,
                RETURN_SHORT_DC=bool(return_short_dc),
                EPS=1e-5,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_M=block_m,
                HAS_BE_KEY=has_be_key_b,
                USE_SOFTERASE=use_softerase_b,
                ZERO_ERASE=zero_erase_b,
                USE_H47_STEEP_SHIFTED=use_h47_steep_b,
                USE_LEAKY_SILU_SLOT=use_leaky_silu_b,
                USE_H47_LEAKY_SILU_SLOT=use_h47_leaky_silu_b,
                USE_H47_ANTIJENSEN_DECAY=use_h47_antijensen_b,
                num_warps=4,
            )

        ctx.H = H
        ctx.M = M
        ctx.stride_rg0 = stride_rg0
        ctx.stride_wp = stride_wp
        ctx.off_beta = int(off_beta)
        ctx.off_erase = int(off_erase)
        ctx.coupled_h47 = coupled_b
        ctx.return_short_dc = bool(return_short_dc)
        ctx.has_be_u = has_be_u
        ctx.has_be_key = has_be_key_b
        ctx.use_softerase = use_softerase_b
        ctx.zero_erase = zero_erase_b
        ctx.use_h47_steep_shifted = use_h47_steep_b
        ctx.use_leaky_silu_slot = use_leaky_silu_b
        ctx.use_h47_leaky_silu_slot = use_h47_leaky_silu_b
        ctx.use_h47_antijensen_decay = use_h47_antijensen_b
        ctx.has_prior = has_prior
        ctx.has_b_beta = has_b_beta
        ctx.has_b_erase = has_b_erase
        ctx.has_r_bias = has_r_bias
        ctx.has_w_bias = has_w_bias
        ctx.prior_dtype = retention_prior.dtype if has_prior else torch.float32
        ctx.bb_dtype = b_beta.dtype if has_b_beta else torch.float32
        ctx.be_dtype = b_erase.dtype if has_b_erase else torch.float32
        ctx.rep_dtype = (
            replenish_scale_h47.dtype
            if (coupled_b and replenish_scale_h47 is not None)
            else torch.float32
        )
        ctx.rb_dtype = r_bias.dtype if has_r_bias else torch.float32
        ctx.wb_dtype = w_bias.dtype if has_w_bias else torch.float32
        ctx.td_dtype = td_c.dtype
        ctx.block_m = block_m
        ctx.save_for_backward(
            rg0_c,
            rg1_c,
            r_mean,
            r_norm,
            wp_c,
            be_u_c,
            td_out,
            td_c if use_h47_antijensen_b else dummy,
            prior_c if use_h47_antijensen_b else dummy,
            floor_c if use_h47_antijensen_b else dummy,
            bb_c,
            be_c,
            rep_c,
            rb_c,
            wb_c,
        )
        if return_short_dc:
            return rw_out, w_out, td_out, a_dc, b_dc
        return rw_out, w_out, td_out, None, None

    @staticmethod
    def backward(ctx, grad_rw, grad_w, grad_td, grad_a_dc, grad_b_dc):
        if (
            grad_rw is None
            and grad_w is None
            and grad_td is None
            and grad_a_dc is None
            and grad_b_dc is None
        ):
            return (None,) * 25

        (
            rg0_c,
            rg1_c,
            r_mean,
            r_norm,
            wp_c,
            be_u_c,
            td_out,
            td_in_c,
            prior_c,
            floor_c,
            bb_c,
            be_c,
            rep_c,
            rb_c,
            wb_c,
        ) = ctx.saved_tensors
        B, T, stride_rg0 = rg0_c.shape
        H = ctx.H
        M = ctx.M
        half_h = H // 2
        half_gate = half_h * M
        bt_total = B * T
        dummy = td_out.new_empty(1)

        has_drw = grad_rw is not None
        has_dw = grad_w is not None
        has_da = grad_td is not None
        has_da_dc = ctx.return_short_dc and (grad_a_dc is not None)
        has_db_dc = ctx.return_short_dc and (grad_b_dc is not None)

        drw_c = grad_rw.contiguous() if has_drw else dummy
        dw_c = grad_w.contiguous() if has_dw else dummy
        da_c = grad_td.contiguous() if has_da else dummy
        da_dc_c = grad_a_dc.contiguous() if has_da_dc else dummy
        db_dc_c = grad_b_dc.contiguous() if has_db_dc else dummy

        drg0 = torch.empty_like(rg0_c) if has_drw else torch.zeros_like(rg0_c)
        drg1 = torch.empty_like(rg1_c) if has_drw else torch.zeros_like(rg1_c)
        has_wd_grad = has_dw or has_da or has_da_dc or has_db_dc
        dwp = torch.empty_like(wp_c) if has_wd_grad else torch.zeros_like(wp_c)
        if ctx.has_be_u:
            dbe_u = torch.empty_like(be_u_c) if has_wd_grad else torch.zeros_like(be_u_c)
        else:
            dbe_u = None
        dtd = (
            torch.empty((2, B, T, half_gate), device=rg0_c.device, dtype=ctx.td_dtype)
            if has_wd_grad
            else torch.zeros((2, B, T, half_gate), device=rg0_c.device, dtype=ctx.td_dtype)
        )

        block_m = ctx.block_m
        step_rows = 8 if block_m <= 64 else 4
        block_bt = 128 if bt_total >= 128 else max(step_rows, triton.next_power_of_2(max(bt_total, 1)))
        num_bt_blocks = triton.cdiv(bt_total, block_bt) if bt_total > 0 else 0

        if num_bt_blocks > 0 and has_drw:
            part_drbias = (
                torch.empty((num_bt_blocks, H, M), device=rg0_c.device, dtype=torch.float32)
                if ctx.has_r_bias
                else dummy
            )
            _read_prep_band_bwd_kernel[(H, num_bt_blocks)](
                rg0_c,
                rg1_c,
                r_mean,
                r_norm,
                rb_c,
                drw_c,
                drg0,
                drg1,
                part_drbias,
                bt_total,
                H=H,
                M=M,
                STRIDE_RG0=stride_rg0,
                HALF_H=half_h,
                HAS_R_BIAS=ctx.has_r_bias,
                EPS=1e-5,
                BLOCK_BT=block_bt,
                STEP_ROWS=step_rows,
                BLOCK_M=block_m,
                USE_LEAKY_SILU_SLOT=ctx.use_leaky_silu_slot,
                USE_H47_LEAKY_SILU_SLOT=ctx.use_h47_leaky_silu_slot,
                num_warps=4,
            )
            d_r_bias = (
                part_drbias.sum(dim=0).view(1, 1, H, M).to(ctx.rb_dtype)
                if ctx.has_r_bias
                else None
            )
        else:
            d_r_bias = (
                torch.zeros((1, 1, H, M), device=rg0_c.device, dtype=ctx.rb_dtype)
                if ctx.has_r_bias
                else None
            )

        if num_bt_blocks > 0 and has_wd_grad:
            part_dprior = (
                torch.empty((num_bt_blocks, H, M), device=rg0_c.device, dtype=torch.float32)
                if ctx.has_prior
                else dummy
            )
            part_drep = (
                torch.empty((num_bt_blocks, half_h), device=rg0_c.device, dtype=torch.float32)
                if ctx.coupled_h47
                else dummy
            )
            part_dwbias = (
                torch.empty((num_bt_blocks, H, M), device=rg0_c.device, dtype=torch.float32)
                if ctx.has_w_bias
                else dummy
            )
            part_dbb = (
                torch.empty((num_bt_blocks, H), device=rg0_c.device, dtype=torch.float32)
                if ctx.has_b_beta
                else dummy
            )
            part_dbe = (
                torch.empty((num_bt_blocks, H), device=rg0_c.device, dtype=torch.float32)
                if ctx.has_b_erase
                else dummy
            )
            step_rows_wd = 4
            _write_decay_prep_band_bwd_kernel[(H, num_bt_blocks)](
                wp_c,
                be_u_c,
                td_out,
                td_in_c,
                prior_c,
                floor_c,
                bb_c,
                be_c,
                rep_c,
                wb_c,
                dw_c,
                da_c,
                da_dc_c,
                db_dc_c,
                dwp,
                dbe_u if ctx.has_be_u else dummy,
                dtd,
                part_dprior,
                part_drep,
                part_dwbias,
                part_dbb,
                part_dbe,
                bt_total,
                H=H,
                M=M,
                STRIDE_WP=ctx.stride_wp,
                OFF_BETA=ctx.off_beta,
                OFF_ERASE=ctx.off_erase,
                HALF_H=half_h,
                COUPLED_H47=ctx.coupled_h47,
                HAS_BE_U=ctx.has_be_u,
                HAS_PRIOR=ctx.has_prior,
                HAS_B_BETA=ctx.has_b_beta,
                HAS_B_ERASE=ctx.has_b_erase,
                HAS_W_BIAS=ctx.has_w_bias,
                HAS_DW=has_dw,
                HAS_DA=has_da,
                HAS_DA_DC=has_da_dc,
                HAS_DB_DC=has_db_dc,
                EPS=1e-5,
                BLOCK_BT=block_bt,
                STEP_ROWS=step_rows_wd,
                BLOCK_M=block_m,
                HAS_BE_KEY=ctx.has_be_key,
                USE_SOFTERASE=ctx.use_softerase,
                ZERO_ERASE=ctx.zero_erase,
                USE_H47_STEEP_SHIFTED=ctx.use_h47_steep_shifted,
                USE_LEAKY_SILU_SLOT=ctx.use_leaky_silu_slot,
                USE_H47_LEAKY_SILU_SLOT=ctx.use_h47_leaky_silu_slot,
                USE_H47_ANTIJENSEN_DECAY=ctx.use_h47_antijensen_decay,
                num_warps=4,
                num_stages=1,
            )
            d_prior = (
                part_dprior.sum(dim=0).view(1, 1, H, M).to(ctx.prior_dtype)
                if ctx.has_prior
                else None
            )
            d_b_beta = part_dbb.sum(dim=0).to(ctx.bb_dtype) if ctx.has_b_beta else None
            d_b_erase = part_dbe.sum(dim=0).to(ctx.be_dtype) if ctx.has_b_erase else None
            d_rep = (
                part_drep.sum(dim=0).view(1, 1, half_h, 1).to(ctx.rep_dtype)
                if ctx.coupled_h47
                else None
            )
            d_w_bias = (
                part_dwbias.sum(dim=0).view(1, 1, H, M).to(ctx.wb_dtype)
                if ctx.has_w_bias
                else None
            )
        else:
            d_prior = (
                torch.zeros((1, 1, H, M), device=rg0_c.device, dtype=ctx.prior_dtype)
                if ctx.has_prior
                else None
            )
            d_b_beta = (
                torch.zeros((H,), device=rg0_c.device, dtype=ctx.bb_dtype)
                if ctx.has_b_beta
                else None
            )
            d_b_erase = (
                torch.zeros((H,), device=rg0_c.device, dtype=ctx.be_dtype)
                if ctx.has_b_erase
                else None
            )
            d_rep = (
                torch.zeros((1, 1, half_h, 1), device=rg0_c.device, dtype=ctx.rep_dtype)
                if ctx.coupled_h47
                else None
            )
            d_w_bias = (
                torch.zeros((1, 1, H, M), device=rg0_c.device, dtype=ctx.wb_dtype)
                if ctx.has_w_bias
                else None
            )

        return (
            drg0,
            drg1,
            dwp,
            dtd,
            d_prior,
            d_b_beta,
            d_b_erase,
            d_rep,
            d_r_bias,
            d_w_bias,
            None,
            None,
            None,
            None,
            None,
            None,
            dbe_u,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _short_dc_rmsnorm_energy_fwd(
    states: torch.Tensor,
    a_dc: torch.Tensor,
    b_dc: torch.Tensor,
    write_val: torch.Tensor,
    gamma_logits: torch.Tensor,
    gn_weight: torch.Tensor,
    dc_init: torch.Tensor | None,
    eps: float,
    read_before_write: bool,
    out_dtype: torch.dtype,
    energy_dtype: torch.dtype,
):
    s_c = states.float().contiguous()
    a_c = a_dc.float().contiguous()
    b_c = b_dc.float().contiguous()
    wv_c = write_val.float().contiguous()
    gl_c = gamma_logits.contiguous()
    w_c = gn_weight.contiguous()
    has_dc_init = dc_init is not None
    dc_init_c = dc_init.float().contiguous() if has_dc_init else s_c.new_empty(1)

    B, T, H, D = s_c.shape
    half_h = H // 2
    bt = 64
    nt = triton.cdiv(T, bt) if T > 0 else 0
    block_d = max(16, triton.next_power_of_2(D))
    nw_dc = 1 if block_d <= 64 else 2

    chunk_p = torch.empty((B * half_h, nt), device=s_c.device, dtype=torch.float32)
    chunk_s = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
    h_ckpt_dc = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
    final_dc = torch.empty((B, half_h, D), device=s_c.device, dtype=torch.float32)
    norm_out = torch.empty((B, T, H, D), device=s_c.device, dtype=out_dtype)
    e_out = torch.empty((B, T, H), device=s_c.device, dtype=energy_dtype)
    rstd = torch.empty((B * T * H,), device=s_c.device, dtype=torch.float32)
    rmse = torch.empty((B * T * H,), device=s_c.device, dtype=torch.float32)

    if B > 0 and T > 0:
        _short_dc_chunk_reduce_fast_fwd_kernel[(B * half_h, nt)](
            a_c,
            b_c,
            wv_c,
            chunk_p,
            chunk_s,
            T,
            H=H,
            D=D,
            NT=nt,
            HALF_H=half_h,
            BT=bt,
            BLOCK_D=block_d,
            num_warps=nw_dc,
        )
        _short_dc_interchunk_fwd_kernel[(B * half_h,)](
            chunk_p,
            chunk_s,
            dc_init_c,
            h_ckpt_dc,
            final_dc,
            D,
            nt,
            HAS_INIT=has_dc_init,
            BLOCK_D=block_d,
            num_warps=nw_dc,
        )
        _short_dc_apply_rmsnorm_energy_fwd_kernel[(B * H, nt)](
            s_c,
            a_c,
            b_c,
            wv_c,
            gl_c,
            h_ckpt_dc,
            w_c,
            norm_out,
            e_out,
            rstd,
            rmse,
            T,
            H=H,
            D=D,
            NT=nt,
            eps=float(eps),
            HALF_H=half_h,
            READ_BEFORE_WRITE=bool(read_before_write),
            BT=bt,
            BLOCK_D=block_d,
            num_warps=nw_dc,
        )
    del chunk_s
    return norm_out, e_out, final_dc, (s_c, a_c, b_c, wv_c, gl_c, w_c, chunk_p, h_ckpt_dc, rstd, rmse)


class _FusedScanShortDCRMSNormEnergy(torch.autograd.Function):
    """Fused multi_slot_scan + short-head DC scan/sub + Soft-RMSNorm + state energy.

    Eliminates the 64 MiB/L states_sub HBM round-trip and all 64 MiB/L d_td & d_wv
    zero-fill + aten::add_ overhead while keeping multi_slot_scan kernels untouched.
    """

    @staticmethod
    def forward(
        ctx,
        time_decay: torch.Tensor,
        write_gate: torch.Tensor,
        read_weights: torch.Tensor,
        write_val: torch.Tensor,
        a_dc: torch.Tensor,
        b_dc: torch.Tensor,
        gamma_logits: torch.Tensor,
        gn_weight: torch.Tensor,
        states_past: torch.Tensor | None,
        dc_states_past: torch.Tensor | None,
        eps: float,
        read_before_write: bool,
        dot_precision: str,
        out_dtype: torch.dtype,
        energy_dtype: torch.dtype,
    ):
        B, T, H, M = time_decay.shape
        D = write_val.shape[-1]
        use_chunk = T >= _MULTI_SLOT_CHUNK_MIN_SEQ_LEN
        rbw = bool(read_before_write)
        init_scan = None if states_past is None else states_past.float().contiguous()

        if use_chunk:
            a_in = time_decay.float().contiguous()
            w_in = write_gate.float().contiguous()
            r_in = read_weights.float().contiguous()
            v_in = write_val.float().contiguous()
            dot_prec = _resolve_chunk_dot_precision(v_in.device, dot_precision)
            states, final_state, h_ckpt_scan, (a_sv, w_sv, r_sv, v_sv) = (
                _triton_chunk_multi_slot_scan_fwd(
                    a_in,
                    w_in,
                    r_in,
                    v_in,
                    init_scan,
                    read_before_write=rbw,
                    clamp_min=True,
                    dot_precision=dot_prec,
                )
            )
            wv_for_dc = v_in
        else:
            a_sv = time_decay.float().transpose(1, 2).contiguous()
            w_sv = write_gate.float().transpose(1, 2).contiguous()
            r_sv = read_weights.float().transpose(1, 2).contiguous()
            v_sv = write_val.float().transpose(1, 2).contiguous()
            dot_prec = "ieee"
            y_t, final_state, h_ckpt_scan = _triton_multi_slot_scan_fwd(
                a_sv, w_sv, r_sv, v_sv, init_scan, read_before_write=rbw, save_ckpt=True
            )
            states = y_t.transpose(1, 2).contiguous()
            wv_for_dc = write_val.float().contiguous()

        norm_out, e_out, final_dc, dc_saved = _short_dc_rmsnorm_energy_fwd(
            states,
            a_dc,
            b_dc,
            wv_for_dc,
            gamma_logits,
            gn_weight,
            dc_states_past,
            float(eps),
            rbw,
            out_dtype,
            energy_dtype,
        )
        s_c, a_c, b_c, wv_c, gl_c, w_c, chunk_p, h_ckpt_dc, rstd, rmse = dc_saved

        ctx.T = T
        ctx.H = H
        ctx.M = M
        ctx.D = D
        ctx.use_chunk = use_chunk
        ctx.has_scan_init = states_past is not None
        ctx.has_dc_init = dc_states_past is not None
        ctx.read_before_write = rbw
        ctx.dot_precision = dot_prec
        ctx.save_for_backward(
            a_sv,
            w_sv,
            r_sv,
            v_sv,
            h_ckpt_scan,
            final_state,
            s_c,
            a_c,
            b_c,
            wv_c,
            gl_c,
            w_c,
            chunk_p,
            h_ckpt_dc,
            rstd,
            rmse,
        )
        return norm_out, e_out, final_state, final_dc

    @staticmethod
    def backward(ctx, grad_norm, grad_e, grad_final_state, grad_final_dc):
        if (
            grad_norm is None
            and grad_e is None
            and grad_final_state is None
            and grad_final_dc is None
        ):
            return (None,) * 15

        (
            a_sv,
            w_sv,
            r_sv,
            v_sv,
            h_ckpt_scan,
            final_state,
            s_c,
            a_c,
            b_c,
            wv_c,
            gl_c,
            w_c,
            chunk_p,
            h_ckpt_dc,
            rstd,
            rmse,
        ) = ctx.saved_tensors
        B, T, H, D = s_c.shape
        half_h = H // 2
        bt = 64
        nt = triton.cdiv(T, bt) if T > 0 else 0
        block_d = max(16, triton.next_power_of_2(D))
        nw_dc = 1 if block_d <= 64 else 2

        has_dnorm = grad_norm is not None
        has_de = grad_e is not None
        has_y_grad = has_dnorm or has_de
        has_grad_final_scan = grad_final_state is not None
        has_grad_final_dc = grad_final_dc is not None
        dummy = s_c.new_empty(1)

        dn_c = grad_norm.contiguous() if has_dnorm else dummy
        de_c = grad_e.contiguous() if has_de else dummy
        gf_dc_c = grad_final_dc.float().contiguous() if has_grad_final_dc else dummy

        d_states = torch.empty_like(s_c) if has_y_grad else dummy
        d_a_dc = torch.empty_like(a_c)
        d_b_dc = torch.empty_like(b_c)
        d_gl = torch.empty_like(gl_c)
        d_dc_init = (
            torch.empty((B, half_h, D), device=s_c.device, dtype=torch.float32)
            if ctx.has_dc_init
            else dummy
        )

        if B > 0 and T > 0:
            chunk_buf = torch.empty((B * half_h, nt, bt, D), device=s_c.device, dtype=torch.float32)
            d_state_chunk = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
            part_dw = torch.empty((B * H * nt, D), device=s_c.device, dtype=torch.float32)

            _short_dc_rmsnorm_energy_bwd_p1_kernel[(B * H, nt)](
                s_c,
                a_c,
                b_c,
                wv_c,
                gl_c,
                h_ckpt_dc,
                w_c,
                rstd,
                rmse,
                dn_c,
                de_c,
                d_states,
                chunk_buf,
                d_state_chunk,
                part_dw,
                T,
                H=H,
                D=D,
                NT=nt,
                HALF_H=half_h,
                HAS_DNORM=has_dnorm,
                HAS_DE=has_de,
                READ_BEFORE_WRITE=ctx.read_before_write,
                BT=bt,
                BLOCK_D=block_d,
                num_warps=nw_dc,
            )
            d_gn_weight = part_dw.sum(dim=0).to(w_c.dtype) if has_dnorm else torch.zeros_like(w_c)
            del part_dw

            dh_end = torch.empty((B * half_h, nt, D), device=s_c.device, dtype=torch.float32)
            _short_dc_interchunk_bwd_kernel[(B * half_h,)](
                chunk_p,
                d_state_chunk,
                gf_dc_c,
                dh_end,
                d_dc_init,
                D,
                nt,
                HAS_INIT=ctx.has_dc_init,
                HAS_GRAD_FINAL=has_grad_final_dc,
                BLOCK_D=block_d,
                num_warps=nw_dc,
            )
            del d_state_chunk

            # Run 64-slot scan backward FIRST so short-DC Phase 3 adds d_wv directly in-place!
            if has_y_grad or has_grad_final_scan:
                if ctx.use_chunk:
                    grad_a, grad_w, grad_r, grad_v, grad_scan_init = (
                        _triton_chunk_multi_slot_scan_bwd(
                            a_sv,
                            w_sv,
                            r_sv,
                            v_sv,
                            h_ckpt_scan,
                            final_state,
                            d_states if has_y_grad else None,
                            grad_final_state,
                            ctx.T,
                            ctx.has_scan_init,
                            ctx.read_before_write,
                            True,
                            ctx.dot_precision,
                        )
                    )
                    if not grad_v.is_contiguous():
                        grad_v = grad_v.contiguous()
                else:
                    ga_t, gw_t, gr_t, gv_t, grad_scan_init = _triton_multi_slot_scan_bwd(
                        a_sv,
                        w_sv,
                        r_sv,
                        v_sv,
                        h_ckpt_scan,
                        d_states.transpose(1, 2) if has_y_grad else None,
                        grad_final_state,
                        ctx.has_scan_init,
                        ctx.read_before_write,
                    )
                    grad_a = ga_t.transpose(1, 2).contiguous()
                    grad_w = gw_t.transpose(1, 2).contiguous()
                    grad_r = gr_t.transpose(1, 2).contiguous()
                    grad_v = gv_t.transpose(1, 2).contiguous()
                add_to_dv = True
            else:
                grad_a = grad_w = grad_r = grad_scan_init = None
                grad_v = torch.zeros_like(wv_c)
                add_to_dv = False

            _short_dc_bwd_grad_fast_kernel[(B * half_h, nt)](
                a_c,
                b_c,
                wv_c,
                gl_c,
                dh_end,
                chunk_buf,
                d_states,
                d_a_dc,
                d_b_dc,
                grad_v,
                d_gl,
                T,
                H=H,
                D=D,
                NT=nt,
                HALF_H=half_h,
                HAS_GRAD_Y=has_y_grad,
                ADD_TO_DV=add_to_dv,
                READ_BEFORE_WRITE=ctx.read_before_write,
                BT=bt,
                BLOCK_D=block_d,
                num_warps=nw_dc,
            )
            del chunk_buf, dh_end, d_states
        else:
            grad_a = grad_w = grad_r = grad_v = grad_scan_init = None
            d_gn_weight = torch.zeros_like(w_c)

        return (
            grad_a,
            grad_w,
            grad_r,
            grad_v,
            d_a_dc,
            d_b_dc,
            d_gl,
            d_gn_weight,
            grad_scan_init if ctx.has_scan_init else None,
            d_dc_init if ctx.has_dc_init else None,
            None,
            None,
            None,
            None,
            None,
        )


def _fused_scan_short_dc_rmsnorm_energy(
    time_decay: torch.Tensor,
    write_gate: torch.Tensor,
    read_weights: torch.Tensor,
    write_val: torch.Tensor,
    a_dc: torch.Tensor,
    b_dc: torch.Tensor,
    gamma_logits: torch.Tensor,
    gn_weight: torch.Tensor,
    states_past: torch.Tensor | None,
    dc_states_past: torch.Tensor | None,
    eps: float,
    read_before_write: bool,
    out_dtype: torch.dtype,
    energy_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused 64-slot scan + short-head DC scan/sub + Soft-RMSNorm + log1p(rms) energy."""
    need_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad
        for t in (
            time_decay,
            write_gate,
            read_weights,
            write_val,
            a_dc,
            b_dc,
            gamma_logits,
            gn_weight,
            states_past,
            dc_states_past,
        )
    )
    if need_grad:
        return _FusedScanShortDCRMSNormEnergy.apply(
            time_decay,
            write_gate,
            read_weights,
            write_val,
            a_dc,
            b_dc,
            gamma_logits,
            gn_weight,
            states_past,
            dc_states_past,
            float(eps),
            bool(read_before_write),
            _MULTI_SLOT_CHUNK_DOT_PRECISION,
            out_dtype,
            energy_dtype,
        )

    states, final_state = multi_slot_scan(
        time_decay,
        write_gate,
        read_weights,
        write_val,
        initial=states_past,
        read_before_write=bool(read_before_write),
        strict_positive_decay=True,
    )
    norm_out, e_out, final_dc, _ = _short_dc_rmsnorm_energy_fwd(
        states,
        a_dc,
        b_dc,
        write_val,
        gamma_logits,
        gn_weight,
        dc_states_past,
        float(eps),
        bool(read_before_write),
        out_dtype,
        energy_dtype,
    )
    return norm_out, e_out, final_state, final_dc


class _FusedAdd3SiLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        c_c = c.contiguous()
        out_dtype = a_c.dtype
        s_buf = torch.empty_like(a_c)
        out = torch.empty_like(a_c)
        n_elements = a_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            _add3_silu_fwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                a_c, b_c, c_c, s_buf, out, n_elements, BLOCK=BLOCK, num_warps=4
            )
        ctx.save_for_backward(s_buf)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (s_buf,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        ds = torch.empty_like(s_buf)
        n_elements = s_buf.numel()
        if n_elements > 0:
            BLOCK = 1024
            _add3_silu_bwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                s_buf, dy_c, ds, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return ds, ds, ds


def _fused_add3_silu(a: torch.Tensor, b: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(a + b + c)`` in a single Triton pass."""
    if (
        _HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and c.is_cuda
        and a.shape == b.shape == c.shape
        and a.dtype == b.dtype == c.dtype
        and a.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedAdd3SiLU.apply(a, b, c)
    return F.silu(a + b + c)


class _FusedHistoryOutProj(torch.autograd.Function):
    """Fused ``s_hist * history_proj(sigmoid(og) * norm_states) + s_out * out_proj(silu(ctx))``.

    Saves 64 MiB/L (2.125 GiB across 34L at mb=32) by recomputing gated_states and
    silu(ctx) for free inside the backward activation kernels, fuses scalar residual
    scales with zero host syncs and deterministic zero-atomic partial-sum reductions,
    and fuses the final addition into cuBLASLt addmm_ (beta=1.0).
    """

    @staticmethod
    def forward(
        ctx,
        og_logits: torch.Tensor,
        norm_states: torch.Tensor,
        ctx_in: torch.Tensor,
        w_hist: torch.Tensor,
        w_out: torch.Tensor,
        s_hist: torch.Tensor | None = None,
        s_out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        og_c = og_logits.contiguous()
        ns_c = norm_states.contiguous()
        ctx_c = ctx_in.contiguous()
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = w_hist.size(0)
        bt = B * T
        dtype = ctx_c.dtype
        n_elements = bt * C_in

        has_s_hist = s_hist is not None
        has_s_out = s_out is not None
        dummy = ctx_c.new_empty(1)
        sh_c = s_hist.contiguous().reshape(1) if has_s_hist else dummy
        so_c = s_out.contiguous().reshape(1) if has_s_out else dummy

        wh_t = w_hist.to(dtype)
        wo_t = w_out.to(dtype)
        mixed = torch.empty((bt, C_out), device=ctx_c.device, dtype=dtype)

        if bt > 0:
            BLOCK = 1024
            grid = (triton.cdiv(n_elements, BLOCK),)
            gated = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
            _sigmoid_mul_fwd_kernel[grid](
                og_c, ns_c, gated, sh_c, n_elements, HAS_SCALE=has_s_hist, BLOCK=BLOCK, num_warps=4
            )
            torch.mm(gated, wh_t.t(), out=mixed)
            del gated

            silu_ctx = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
            _silu_fwd_kernel[grid](
                ctx_c, silu_ctx, so_c, n_elements, HAS_SCALE=has_s_out, BLOCK=BLOCK, num_warps=4
            )
            mixed.addmm_(silu_ctx, wo_t.t())
            del silu_ctx

        ctx.w_hist_dtype = w_hist.dtype
        ctx.w_out_dtype = w_out.dtype
        ctx.has_s_hist = has_s_hist
        ctx.has_s_out = has_s_out
        ctx.s_hist_dtype = s_hist.dtype if has_s_hist else torch.float32
        ctx.s_out_dtype = s_out.dtype if has_s_out else torch.float32
        ctx.s_hist_shape = s_hist.shape if has_s_hist else ()
        ctx.s_out_shape = s_out.shape if has_s_out else ()
        ctx.save_for_backward(og_c, ns_c, ctx_c, wh_t, wo_t, sh_c, so_c)
        return mixed.view(B, T, C_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None, None, None, None, None

        og_c, ns_c, ctx_c, wh_t, wo_t, sh_c, so_c = ctx.saved_tensors
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = wh_t.size(0)
        bt = B * T
        dtype = ctx_c.dtype
        n_elements = bt * C_in

        compute_dsh = ctx.has_s_hist and ctx.needs_input_grad[5]
        compute_dso = ctx.has_s_out and ctx.needs_input_grad[6]

        if bt == 0:
            return (
                torch.empty_like(og_c),
                torch.empty_like(ns_c),
                torch.empty_like(ctx_c),
                torch.zeros((C_out, C_in), device=ctx_c.device, dtype=ctx.w_hist_dtype),
                torch.zeros((C_out, C_in), device=ctx_c.device, dtype=ctx.w_out_dtype),
                (
                    torch.zeros(ctx.s_hist_shape, device=ctx_c.device, dtype=ctx.s_hist_dtype)
                    if compute_dsh
                    else None
                ),
                (
                    torch.zeros(ctx.s_out_shape, device=ctx_c.device, dtype=ctx.s_out_dtype)
                    if compute_dso
                    else None
                ),
            )

        g_out = grad_out.to(dtype).contiguous().view(bt, C_out)
        BLOCK = 1024
        num_blocks = triton.cdiv(n_elements, BLOCK)
        grid = (num_blocks,)
        dummy = ctx_c.new_empty(1)

        d_gated = torch.mm(g_out, wh_t)
        d_og = torch.empty_like(og_c)
        d_ns = torch.empty_like(ns_c)
        gated_recomp = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
        part_dsh = (
            torch.empty((num_blocks,), device=ctx_c.device, dtype=torch.float32)
            if compute_dsh
            else dummy
        )
        _sigmoid_mul_bwd_recomp_kernel[grid](
            og_c,
            ns_c,
            d_gated,
            sh_c,
            d_og,
            d_ns,
            gated_recomp,
            part_dsh,
            n_elements,
            HAS_SCALE=ctx.has_s_hist,
            COMPUTE_DS=compute_dsh,
            BLOCK=BLOCK,
            num_warps=4,
        )
        del d_gated
        dw_hist = torch.mm(g_out.t(), gated_recomp).to(ctx.w_hist_dtype)
        del gated_recomp
        d_s_hist = (
            part_dsh.sum(dtype=torch.float32).reshape(ctx.s_hist_shape).to(ctx.s_hist_dtype)
            if compute_dsh
            else None
        )

        d_silu = torch.mm(g_out, wo_t)
        d_ctx = torch.empty_like(ctx_c)
        silu_recomp = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
        part_dso = (
            torch.empty((num_blocks,), device=ctx_c.device, dtype=torch.float32)
            if compute_dso
            else dummy
        )
        _silu_bwd_recomp_kernel[grid](
            ctx_c,
            d_silu,
            so_c,
            d_ctx,
            silu_recomp,
            part_dso,
            n_elements,
            HAS_SCALE=ctx.has_s_out,
            COMPUTE_DS=compute_dso,
            BLOCK=BLOCK,
            num_warps=4,
        )
        del d_silu
        dw_out = torch.mm(g_out.t(), silu_recomp).to(ctx.w_out_dtype)
        del silu_recomp
        d_s_out = (
            part_dso.sum(dtype=torch.float32).reshape(ctx.s_out_shape).to(ctx.s_out_dtype)
            if compute_dso
            else None
        )

        return d_og, d_ns, d_ctx, dw_hist, dw_out, d_s_hist, d_s_out


class _FusedMixerUProj(torch.autograd.Function):
    """Single-cast shared-input cuBLAS projections for (ctx_proj, out_gate_down, value_gate_down, beta/erase).

    Casts FP32 ``u`` to BF16 ONCE instead of 3-5x (saving 2.125 GiB VRAM across 34L at mb=32) and
    fuses backward ``d_u`` accumulation via ``addmm_`` (eliminating redundant aten::add_ and casts).
    """

    @staticmethod
    def forward(
        ctx,
        u: torch.Tensor,
        w_ctx: torch.Tensor,
        w_og: torch.Tensor | None,
        w_vg: torch.Tensor | None,
        w_beta: torch.Tensor | None = None,
        w_erase: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype if amp_dtype is not None else torch.promote_types(u.dtype, w_ctx.dtype)
        )
        B, T, C = u.shape
        bt = B * T
        has_og = w_og is not None
        has_vg = w_vg is not None
        has_b = w_beta is not None
        has_e = w_erase is not None
        has_be = has_b or has_e
        dummy = u.new_empty(1, dtype=gemm_dtype)

        with torch.autocast(device_type="cuda", enabled=False):
            u_g = u.to(gemm_dtype).contiguous().view(bt, C)
            w_ctx_g = w_ctx.to(gemm_dtype).contiguous()
            w_og_g = w_og.to(gemm_dtype).contiguous() if has_og else dummy
            w_vg_g = w_vg.to(gemm_dtype).contiguous() if has_vg else dummy
            h_b = w_beta.size(0) if has_b else 0
            h_e = w_erase.size(0) if has_e else 0
            be_cols = h_b + h_e
            if has_b and has_e:
                w_be_g = torch.cat(
                    (w_beta.to(gemm_dtype), w_erase.to(gemm_dtype)), dim=0
                ).contiguous()
            elif has_b:
                w_be_g = w_beta.to(gemm_dtype).contiguous()
            elif has_e:
                w_be_g = w_erase.to(gemm_dtype).contiguous()
            else:
                w_be_g = dummy

            c_ctx = w_ctx_g.size(0)
            ctx_out = torch.empty((bt, c_ctx), device=u.device, dtype=gemm_dtype)
            og_out = (
                torch.empty((bt, w_og_g.size(0)), device=u.device, dtype=gemm_dtype)
                if has_og
                else None
            )
            vg_out = (
                torch.empty((bt, w_vg_g.size(0)), device=u.device, dtype=gemm_dtype)
                if has_vg
                else None
            )
            be_out = (
                torch.empty((bt, be_cols), device=u.device, dtype=gemm_dtype)
                if has_be
                else None
            )
            if bt > 0:
                torch.mm(u_g, w_ctx_g.t(), out=ctx_out)
                if has_og:
                    torch.mm(u_g, w_og_g.t(), out=og_out)
                if has_vg:
                    torch.mm(u_g, w_vg_g.t(), out=vg_out)
                if has_be:
                    torch.mm(u_g, w_be_g.t(), out=be_out)

        ctx.B = B
        ctx.T = T
        ctx.has_og = has_og
        ctx.has_vg = has_vg
        ctx.has_b = has_b
        ctx.has_e = has_e
        ctx.has_be = has_be
        ctx.h_b = h_b
        ctx.h_e = h_e
        ctx.u_dtype = u.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.w_ctx_dtype = w_ctx.dtype
        ctx.w_og_dtype = w_og.dtype if has_og else torch.float32
        ctx.w_vg_dtype = w_vg.dtype if has_vg else torch.float32
        ctx.w_beta_dtype = w_beta.dtype if has_b else torch.float32
        ctx.w_erase_dtype = w_erase.dtype if has_e else torch.float32
        ctx.save_for_backward(u_g, w_ctx_g, w_og_g, w_vg_g, w_be_g)
        return (
            ctx_out.view(B, T, c_ctx),
            (og_out.view(B, T, w_og_g.size(0)) if has_og else None),
            (vg_out.view(B, T, w_vg_g.size(0)) if has_vg else None),
            (be_out.view(B, T, be_cols) if has_be else None),
        )

    @staticmethod
    def backward(
        ctx,
        grad_ctx: torch.Tensor | None,
        grad_og: torch.Tensor | None,
        grad_vg: torch.Tensor | None,
        grad_be: torch.Tensor | None,
    ):
        u_g, w_ctx_g, w_og_g, w_vg_g, w_be_g = ctx.saved_tensors
        B, T = ctx.B, ctx.T
        bt, C = u_g.shape
        gemm_dtype = ctx.gemm_dtype
        need_du = ctx.needs_input_grad[0]
        need_dw_ctx = ctx.needs_input_grad[1]
        need_dw_og = ctx.has_og and ctx.needs_input_grad[2]
        need_dw_vg = ctx.has_vg and ctx.needs_input_grad[3]
        need_dw_beta = ctx.has_b and ctx.needs_input_grad[4]
        need_dw_erase = ctx.has_e and ctx.needs_input_grad[5]

        if bt == 0:
            return (
                torch.empty((B, T, C), device=u_g.device, dtype=ctx.u_dtype) if need_du else None,
                (
                    torch.zeros((w_ctx_g.size(0), C), device=u_g.device, dtype=ctx.w_ctx_dtype)
                    if need_dw_ctx
                    else None
                ),
                (
                    torch.zeros((w_og_g.size(0), C), device=u_g.device, dtype=ctx.w_og_dtype)
                    if need_dw_og
                    else None
                ),
                (
                    torch.zeros((w_vg_g.size(0), C), device=u_g.device, dtype=ctx.w_vg_dtype)
                    if need_dw_vg
                    else None
                ),
                (
                    torch.zeros((ctx.h_b, C), device=u_g.device, dtype=ctx.w_beta_dtype)
                    if need_dw_beta
                    else None
                ),
                (
                    torch.zeros((ctx.h_e, C), device=u_g.device, dtype=ctx.w_erase_dtype)
                    if need_dw_erase
                    else None
                ),
            )

        with torch.autocast(device_type="cuda", enabled=False):
            d_u_g = None
            if grad_ctx is not None:
                gc = grad_ctx.to(gemm_dtype).contiguous().view(bt, -1)
                if need_du:
                    d_u_g = torch.mm(gc, w_ctx_g)
                dw_ctx = torch.mm(gc.t(), u_g).to(ctx.w_ctx_dtype) if need_dw_ctx else None
            else:
                dw_ctx = (
                    torch.zeros((w_ctx_g.size(0), C), device=u_g.device, dtype=ctx.w_ctx_dtype)
                    if need_dw_ctx
                    else None
                )

            if ctx.has_og and grad_og is not None:
                go = grad_og.to(gemm_dtype).contiguous().view(bt, -1)
                if need_du:
                    if d_u_g is None:
                        d_u_g = torch.mm(go, w_og_g)
                    else:
                        d_u_g.addmm_(go, w_og_g)
                dw_og = torch.mm(go.t(), u_g).to(ctx.w_og_dtype) if need_dw_og else None
            else:
                dw_og = (
                    torch.zeros((w_og_g.size(0), C), device=u_g.device, dtype=ctx.w_og_dtype)
                    if need_dw_og
                    else None
                )

            if ctx.has_vg and grad_vg is not None:
                gv = grad_vg.to(gemm_dtype).contiguous().view(bt, -1)
                if need_du:
                    if d_u_g is None:
                        d_u_g = torch.mm(gv, w_vg_g)
                    else:
                        d_u_g.addmm_(gv, w_vg_g)
                dw_vg = torch.mm(gv.t(), u_g).to(ctx.w_vg_dtype) if need_dw_vg else None
            else:
                dw_vg = (
                    torch.zeros((w_vg_g.size(0), C), device=u_g.device, dtype=ctx.w_vg_dtype)
                    if need_dw_vg
                    else None
                )

            if ctx.has_be and grad_be is not None:
                gb = grad_be.to(gemm_dtype).contiguous().view(bt, ctx.h_b + ctx.h_e)
                if need_du:
                    if d_u_g is None:
                        d_u_g = torch.mm(gb, w_be_g)
                    else:
                        d_u_g.addmm_(gb, w_be_g)
                if need_dw_beta or need_dw_erase:
                    dw_be = torch.mm(gb.t(), u_g)
                    dw_beta = dw_be[: ctx.h_b].to(ctx.w_beta_dtype) if need_dw_beta else None
                    dw_erase = dw_be[ctx.h_b :].to(ctx.w_erase_dtype) if need_dw_erase else None
                else:
                    dw_beta = None
                    dw_erase = None
            else:
                dw_beta = (
                    torch.zeros((ctx.h_b, C), device=u_g.device, dtype=ctx.w_beta_dtype)
                    if need_dw_beta
                    else None
                )
                dw_erase = (
                    torch.zeros((ctx.h_e, C), device=u_g.device, dtype=ctx.w_erase_dtype)
                    if need_dw_erase
                    else None
                )

            if need_du:
                d_u = (
                    d_u_g.to(ctx.u_dtype).view(B, T, C)
                    if d_u_g is not None
                    else torch.zeros((B, T, C), device=u_g.device, dtype=ctx.u_dtype)
                )
            else:
                d_u = None

        return d_u, dw_ctx, dw_og, dw_vg, dw_beta, dw_erase


def _linear_has_no_hooks(mod: nn.Linear | None) -> bool:
    return (
        mod is not None
        and not mod._forward_hooks
        and not mod._forward_pre_hooks
        and not mod._backward_hooks
        and not mod._backward_pre_hooks
    )


def _linear_is_plain_no_bias(mod: nn.Linear | None) -> bool:
    return _linear_has_no_hooks(mod) and mod.bias is None


def _fused_history_out_proj(
    og_logits: torch.Tensor,
    norm_states: torch.Tensor,
    ctx_in: torch.Tensor,
    history_proj: nn.Linear,
    out_proj: nn.Linear,
    res_hist_scale: torch.Tensor | None = None,
    res_out_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``s_hist * history_proj(sigmoid(og) * norm_states) + s_out * out_proj(silu(ctx))`` with CPU fallback."""
    if (
        _HAS_TRITON
        and og_logits.is_cuda
        and norm_states.is_cuda
        and ctx_in.is_cuda
        and _linear_is_plain_no_bias(history_proj)
        and _linear_is_plain_no_bias(out_proj)
        and history_proj.weight.is_cuda
        and out_proj.weight.is_cuda
        and (res_hist_scale is None or (res_hist_scale.is_cuda and res_hist_scale.numel() == 1))
        and (res_out_scale is None or (res_out_scale.is_cuda and res_out_scale.numel() == 1))
        and og_logits.numel() == norm_states.numel() == ctx_in.numel()
        and ctx_in.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_states.dtype == ctx_in.dtype
        and og_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedHistoryOutProj.apply(
            og_logits,
            norm_states,
            ctx_in,
            history_proj.weight,
            out_proj.weight,
            res_hist_scale,
            res_out_scale,
        )
    gated_states = _fused_sigmoid_mul(og_logits, norm_states.flatten(-2))
    hist_out = history_proj(gated_states)
    ctx_out = out_proj(F.silu(ctx_in).flatten(-2))
    if res_hist_scale is not None:
        hist_out = res_hist_scale.to(hist_out.dtype) * hist_out
    if res_out_scale is not None:
        ctx_out = res_out_scale.to(ctx_out.dtype) * ctx_out
    return hist_out + ctx_out


class _FusedHistoryOutProjCoord(torch.autograd.Function):
    """Fused Iris-1C-v7 readout:
    ``s_hist * history_proj(sigmoid(og) * norm_states) + s_out * out_proj(sigmoid(cg) * SoftRMSNorm(SiLU(ctx), w, eps))``.

    Supports both per-head (B, T, H) and per-channel (B, T, H*D) coordinated content gates
    with zero-spill Triton recomputation in backward and zero atomic adds.
    """

    @staticmethod
    def forward(
        ctx,
        og_logits: torch.Tensor,
        norm_states: torch.Tensor,
        ctx_in: torch.Tensor,
        cg_logits: torch.Tensor,
        content_norm_w: torch.Tensor,
        w_hist: torch.Tensor,
        w_out: torch.Tensor,
        s_hist: torch.Tensor | None,
        s_out: torch.Tensor | None,
        eps: float,
        is_head_gate: bool,
    ) -> torch.Tensor:
        og_c = og_logits.contiguous()
        ns_c = norm_states.contiguous()
        ctx_c = ctx_in.contiguous()
        cg_c = cg_logits.contiguous()
        cnw_c = content_norm_w.contiguous()
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = w_hist.size(0)
        bt = B * T
        n_rows = bt * H
        dtype = ctx_c.dtype
        n_elements = bt * C_in

        has_s_hist = s_hist is not None
        has_s_out = s_out is not None
        dummy = ctx_c.new_empty(1)
        sh_c = s_hist.contiguous().reshape(1) if has_s_hist else dummy
        so_c = s_out.contiguous().reshape(1) if has_s_out else dummy

        wh_t = w_hist.to(dtype)
        wo_t = w_out.to(dtype)
        mixed = torch.empty((bt, C_out), device=ctx_c.device, dtype=dtype)
        rstd = torch.empty((n_rows,), device=ctx_c.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 64 else 4

        if bt > 0:
            BLOCK = 1024
            grid_el = (triton.cdiv(n_elements, BLOCK),)
            gated_h = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
            _sigmoid_mul_fwd_kernel[grid_el](
                og_c, ns_c, gated_h, sh_c, n_elements, HAS_SCALE=has_s_hist, BLOCK=BLOCK, num_warps=4
            )
            torch.mm(gated_h, wh_t.t(), out=mixed)
            del gated_h

            gated_c = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
            _coord_content_norm_gate_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                ctx_c,
                cg_c,
                cnw_c,
                so_c,
                gated_c,
                rstd,
                n_rows,
                D=D,
                eps=float(eps),
                IS_HEAD_GATE=bool(is_head_gate),
                HAS_SCALE=has_s_out,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )
            mixed.addmm_(gated_c, wo_t.t())
            del gated_c

        ctx.block_d = block_d
        ctx.is_head_gate = bool(is_head_gate)
        ctx.w_hist_dtype = w_hist.dtype
        ctx.w_out_dtype = w_out.dtype
        ctx.cnw_dtype = content_norm_w.dtype
        ctx.has_s_hist = has_s_hist
        ctx.has_s_out = has_s_out
        ctx.s_hist_dtype = s_hist.dtype if has_s_hist else torch.float32
        ctx.s_out_dtype = s_out.dtype if has_s_out else torch.float32
        ctx.s_hist_shape = s_hist.shape if has_s_hist else ()
        ctx.s_out_shape = s_out.shape if has_s_out else ()
        ctx.save_for_backward(og_c, ns_c, ctx_c, cg_c, cnw_c, rstd, wh_t, wo_t, sh_c, so_c)
        return mixed.view(B, T, C_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 11

        og_c, ns_c, ctx_c, cg_c, cnw_c, rstd, wh_t, wo_t, sh_c, so_c = ctx.saved_tensors
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = wh_t.size(0)
        bt = B * T
        n_rows = bt * H
        dtype = ctx_c.dtype
        n_elements = bt * C_in

        compute_dsh = ctx.has_s_hist and ctx.needs_input_grad[7]
        compute_dso = ctx.has_s_out and ctx.needs_input_grad[8]

        if bt == 0:
            return (
                torch.empty_like(og_c),
                torch.empty_like(ns_c),
                torch.empty_like(ctx_c),
                torch.empty_like(cg_c),
                torch.zeros_like(cnw_c),
                torch.zeros((C_out, C_in), device=ctx_c.device, dtype=ctx.w_hist_dtype),
                torch.zeros((C_out, C_in), device=ctx_c.device, dtype=ctx.w_out_dtype),
                (
                    torch.zeros(ctx.s_hist_shape, device=ctx_c.device, dtype=ctx.s_hist_dtype)
                    if compute_dsh
                    else None
                ),
                (
                    torch.zeros(ctx.s_out_shape, device=ctx_c.device, dtype=ctx.s_out_dtype)
                    if compute_dso
                    else None
                ),
                None,
                None,
            )

        g_out = grad_out.to(dtype).contiguous().view(bt, C_out)
        BLOCK = 1024
        num_el_blocks = triton.cdiv(n_elements, BLOCK)
        dummy = ctx_c.new_empty(1)

        d_gated_h = torch.mm(g_out, wh_t)
        d_og = torch.empty_like(og_c)
        d_ns = torch.empty_like(ns_c)
        gated_h_recomp = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
        part_dsh = (
            torch.empty((num_el_blocks,), device=ctx_c.device, dtype=torch.float32)
            if compute_dsh
            else dummy
        )
        _sigmoid_mul_bwd_recomp_kernel[(num_el_blocks,)](
            og_c,
            ns_c,
            d_gated_h,
            sh_c,
            d_og,
            d_ns,
            gated_h_recomp,
            part_dsh,
            n_elements,
            HAS_SCALE=ctx.has_s_hist,
            COMPUTE_DS=compute_dsh,
            BLOCK=BLOCK,
            num_warps=4,
        )
        del d_gated_h
        dw_hist = torch.mm(g_out.t(), gated_h_recomp).to(ctx.w_hist_dtype)
        del gated_h_recomp
        d_s_hist = (
            part_dsh.sum(dtype=torch.float32).reshape(ctx.s_hist_shape).to(ctx.s_hist_dtype)
            if compute_dsh
            else None
        )

        d_gated_c = torch.mm(g_out, wo_t)
        d_ctx = torch.empty_like(ctx_c)
        d_cg = torch.empty_like(cg_c)
        gated_c_recomp = torch.empty((bt, C_in), device=ctx_c.device, dtype=dtype)
        block_d = ctx.block_d
        step_rows = 8 if block_d <= 64 else 4
        rows_per_block = (
            256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        )
        num_row_blocks = triton.cdiv(n_rows, rows_per_block)
        part_dw = torch.empty((num_row_blocks, D), device=ctx_c.device, dtype=torch.float32)
        part_dso = (
            torch.empty((num_row_blocks,), device=ctx_c.device, dtype=torch.float32)
            if compute_dso
            else dummy
        )
        _coord_content_norm_gate_bwd_recomp_kernel[(num_row_blocks,)](
            ctx_c,
            cg_c,
            cnw_c,
            rstd,
            d_gated_c,
            so_c,
            d_ctx,
            d_cg,
            gated_c_recomp,
            part_dw,
            part_dso,
            n_rows,
            D=D,
            IS_HEAD_GATE=ctx.is_head_gate,
            HAS_SCALE=ctx.has_s_out,
            COMPUTE_DS=compute_dso,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_D=block_d,
            num_warps=4,
        )
        del d_gated_c
        dw_out = torch.mm(g_out.t(), gated_c_recomp).to(ctx.w_out_dtype)
        del gated_c_recomp
        d_cnw = part_dw.sum(dim=0).to(ctx.cnw_dtype)
        d_s_out = (
            part_dso.sum(dtype=torch.float32).reshape(ctx.s_out_shape).to(ctx.s_out_dtype)
            if compute_dso
            else None
        )
        return d_og, d_ns, d_ctx, d_cg, d_cnw, dw_hist, dw_out, d_s_hist, d_s_out, None, None


def _fused_history_out_proj_coord(
    og_logits: torch.Tensor,
    norm_states: torch.Tensor,
    ctx_in: torch.Tensor,
    cg_logits: torch.Tensor,
    content_norm_weight: torch.Tensor,
    eps: float,
    history_proj: nn.Linear,
    out_proj: nn.Linear,
    res_hist_scale: torch.Tensor | None = None,
    res_out_scale: torch.Tensor | None = None,
    is_head_gate: bool = True,
) -> torch.Tensor:
    """Fused Iris-1C-v7 history + state-coordinated SoftRMSNorm content readout with CPU fallback."""
    if (
        _HAS_TRITON
        and og_logits.is_cuda
        and norm_states.is_cuda
        and ctx_in.is_cuda
        and cg_logits.is_cuda
        and content_norm_weight.is_cuda
        and _linear_is_plain_no_bias(history_proj)
        and _linear_is_plain_no_bias(out_proj)
        and history_proj.weight.is_cuda
        and out_proj.weight.is_cuda
        and (res_hist_scale is None or (res_hist_scale.is_cuda and res_hist_scale.numel() == 1))
        and (res_out_scale is None or (res_out_scale.is_cuda and res_out_scale.numel() == 1))
        and norm_states.size(-1) <= 1024
        and og_logits.numel() == norm_states.numel() == ctx_in.numel()
        and ctx_in.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_states.dtype == ctx_in.dtype
        and og_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and cg_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedHistoryOutProjCoord.apply(
            og_logits,
            norm_states,
            ctx_in,
            cg_logits,
            content_norm_weight,
            history_proj.weight,
            out_proj.weight,
            res_hist_scale,
            res_out_scale,
            float(eps),
            bool(is_head_gate),
        )
    gated_states = _fused_sigmoid_mul(og_logits, norm_states.flatten(-2))
    hist_out = history_proj(gated_states)
    u_ctx = F.silu(ctx_in.float())
    rstd = torch.rsqrt(u_ctx.square().mean(dim=-1, keepdim=True) + float(eps))
    norm_ctx = u_ctx * rstd * content_norm_weight.float()
    g_ctx = torch.sigmoid(cg_logits.float())
    if is_head_gate:
        gated_ctx = (g_ctx.unsqueeze(-1) * norm_ctx).flatten(-2).to(ctx_in.dtype)
    else:
        gated_ctx = (g_ctx * norm_ctx.flatten(-2)).to(ctx_in.dtype)
    ctx_out = out_proj(gated_ctx)
    if res_hist_scale is not None:
        hist_out = res_hist_scale.to(hist_out.dtype) * hist_out
    if res_out_scale is not None:
        ctx_out = res_out_scale.to(ctx_out.dtype) * ctx_out
    return hist_out + ctx_out


class _FusedContentNormAgree(torch.autograd.Function):
    """Fused Iris-1C-v8 content SoftRMSNorm(SiLU(ctx), w, eps) + c_hc agreement (0 spills)."""

    @staticmethod
    def forward(
        ctx,
        ctx_in: torch.Tensor,
        norm_states: torch.Tensor,
        content_norm_w: torch.Tensor,
        eps: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx_c = ctx_in.contiguous()
        ns_c = norm_states.contiguous()
        cnw_c = content_norm_w.contiguous()
        B, T, H, D = ctx_c.shape
        n_rows = B * T * H
        dtype = ctx_c.dtype

        norm_ctx = torch.empty_like(ctx_c)
        c_hc = torch.empty((B, T, H), device=ctx_c.device, dtype=dtype)
        rstd = torch.empty((n_rows,), device=ctx_c.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 64 else 4
        if n_rows > 0:
            _content_norm_agree_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                ctx_c,
                ns_c,
                cnw_c,
                norm_ctx,
                c_hc,
                rstd,
                n_rows,
                D=D,
                eps=float(eps),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )

        ctx.block_d = block_d
        ctx.cnw_dtype = content_norm_w.dtype
        ctx.save_for_backward(ctx_c, ns_c, cnw_c, rstd)
        return norm_ctx, c_hc

    @staticmethod
    def backward(ctx, grad_nc: torch.Tensor | None, grad_chc: torch.Tensor | None):
        if grad_nc is None and grad_chc is None:
            return None, None, None, None
        ctx_c, ns_c, cnw_c, rstd = ctx.saved_tensors
        B, T, H, D = ctx_c.shape
        n_rows = B * T * H
        if n_rows == 0:
            return (
                torch.empty_like(ctx_c),
                torch.empty_like(ns_c),
                torch.zeros_like(cnw_c),
                None,
            )

        has_dnc = grad_nc is not None
        has_dchc = grad_chc is not None
        dummy = ctx_c.new_empty(1)
        dnc_c = grad_nc.contiguous() if has_dnc else dummy
        dchc_c = grad_chc.contiguous() if has_dchc else dummy

        d_ctx = torch.empty_like(ctx_c)
        d_ns = torch.empty_like(ns_c)
        block_d = ctx.block_d
        step_rows = 8 if block_d <= 64 else 4
        rows_per_block = (
            256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        )
        num_row_blocks = triton.cdiv(n_rows, rows_per_block)
        part_dw = torch.empty((num_row_blocks, D), device=ctx_c.device, dtype=torch.float32)

        _content_norm_agree_bwd_kernel[(num_row_blocks,)](
            ctx_c,
            ns_c,
            cnw_c,
            rstd,
            dnc_c,
            dchc_c,
            d_ctx,
            d_ns,
            part_dw,
            n_rows,
            D=D,
            HAS_DNC=has_dnc,
            HAS_DCHC=has_dchc,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_D=block_d,
            num_warps=4,
        )
        d_cnw = part_dw.sum(dim=0).to(ctx.cnw_dtype)
        return d_ctx, d_ns, d_cnw, None


def _fused_content_norm_agree(
    ctx_in: torch.Tensor,
    norm_states: torch.Tensor,
    content_norm_weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute ``norm_ctx = SoftRMSNorm(SiLU(ctx), w, eps)`` and ``c_hc = mean_d(norm_states * norm_ctx)``."""
    if (
        _HAS_TRITON
        and ctx_in.is_cuda
        and norm_states.is_cuda
        and content_norm_weight.is_cuda
        and ctx_in.shape == norm_states.shape
        and ctx_in.size(-1) <= 1024
        and ctx_in.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_states.dtype == ctx_in.dtype
    ):
        return _FusedContentNormAgree.apply(ctx_in, norm_states, content_norm_weight, float(eps))
    u = F.silu(ctx_in.float())
    rstd = torch.rsqrt(u.square().mean(dim=-1, keepdim=True) + float(eps))
    norm_ctx_f = u * rstd * content_norm_weight.float()
    c_hc = (norm_states.float() * norm_ctx_f).mean(dim=-1).to(ctx_in.dtype)
    return norm_ctx_f.to(ctx_in.dtype), c_hc


class _FusedHistoryOutProjV8(torch.autograd.Function):
    """Fused Iris-1C-v8 readout with symmetric head-level og_skip and pre-normalized content:
    ``s_hist * history_proj(sigmoid(og + og_skip) * norm_states) + s_out * out_proj(sigmoid(cg) * norm_ctx)``.
    """

    @staticmethod
    def forward(
        ctx,
        og_logits: torch.Tensor,
        og_skip: torch.Tensor,
        norm_states: torch.Tensor,
        norm_ctx: torch.Tensor,
        cg_logits: torch.Tensor,
        w_hist: torch.Tensor,
        w_out: torch.Tensor,
        s_hist: torch.Tensor | None,
        s_out: torch.Tensor | None,
    ) -> torch.Tensor:
        og_c = og_logits.contiguous()
        ogs_c = og_skip.contiguous()
        ns_c = norm_states.contiguous()
        nc_c = norm_ctx.contiguous()
        cg_c = cg_logits.contiguous()
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = w_hist.size(0)
        bt = B * T
        n_rows = bt * H
        dtype = ns_c.dtype

        has_s_hist = s_hist is not None
        has_s_out = s_out is not None
        dummy = ns_c.new_empty(1)
        sh_c = s_hist.contiguous().reshape(1) if has_s_hist else dummy
        so_c = s_out.contiguous().reshape(1) if has_s_out else dummy

        wh_t = w_hist.to(dtype)
        wo_t = w_out.to(dtype)
        mixed = torch.empty((bt, C_out), device=ns_c.device, dtype=dtype)

        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 64 else 4

        if bt > 0:
            grid_rows = (triton.cdiv(n_rows, rows_per_cta),)
            gated_h = torch.empty((bt, C_in), device=ns_c.device, dtype=dtype)
            _sigmoid_head_bias_mul_fwd_kernel[grid_rows](
                og_c,
                ogs_c,
                ns_c,
                sh_c,
                gated_h,
                n_rows,
                D=D,
                HAS_SCALE=has_s_hist,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )
            torch.mm(gated_h, wh_t.t(), out=mixed)
            del gated_h

            gated_c = torch.empty((bt, C_in), device=ns_c.device, dtype=dtype)
            _head_sigmoid_mul_fwd_kernel[grid_rows](
                cg_c,
                nc_c,
                so_c,
                gated_c,
                n_rows,
                D=D,
                HAS_SCALE=has_s_out,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=4,
            )
            mixed.addmm_(gated_c, wo_t.t())
            del gated_c

        ctx.block_d = block_d
        ctx.w_hist_dtype = w_hist.dtype
        ctx.w_out_dtype = w_out.dtype
        ctx.has_s_hist = has_s_hist
        ctx.has_s_out = has_s_out
        ctx.s_hist_dtype = s_hist.dtype if has_s_hist else torch.float32
        ctx.s_out_dtype = s_out.dtype if has_s_out else torch.float32
        ctx.s_hist_shape = s_hist.shape if has_s_hist else ()
        ctx.s_out_shape = s_out.shape if has_s_out else ()
        ctx.save_for_backward(og_c, ogs_c, ns_c, nc_c, cg_c, wh_t, wo_t, sh_c, so_c)
        return mixed.view(B, T, C_out)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return (None,) * 9
        og_c, ogs_c, ns_c, nc_c, cg_c, wh_t, wo_t, sh_c, so_c = ctx.saved_tensors
        B, T, H, D = ns_c.shape
        C_in = H * D
        C_out = wh_t.size(0)
        bt = B * T
        n_rows = bt * H
        dtype = ns_c.dtype

        compute_dsh = ctx.has_s_hist and ctx.needs_input_grad[7]
        compute_dso = ctx.has_s_out and ctx.needs_input_grad[8]

        if bt == 0:
            return (
                torch.empty_like(og_c),
                torch.empty_like(ogs_c),
                torch.empty_like(ns_c),
                torch.empty_like(nc_c),
                torch.empty_like(cg_c),
                torch.zeros((C_out, C_in), device=ns_c.device, dtype=ctx.w_hist_dtype),
                torch.zeros((C_out, C_in), device=ns_c.device, dtype=ctx.w_out_dtype),
                (
                    torch.zeros(ctx.s_hist_shape, device=ns_c.device, dtype=ctx.s_hist_dtype)
                    if compute_dsh
                    else None
                ),
                (
                    torch.zeros(ctx.s_out_shape, device=ns_c.device, dtype=ctx.s_out_dtype)
                    if compute_dso
                    else None
                ),
            )

        g_out = grad_out.to(dtype).contiguous().view(bt, C_out)
        dummy = ns_c.new_empty(1)
        block_d = ctx.block_d
        step_rows = 8 if block_d <= 64 else 4
        rows_per_block = (
            256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        )
        num_row_blocks = triton.cdiv(n_rows, rows_per_block)

        d_gated_h = torch.mm(g_out, wh_t)
        d_og = torch.empty_like(og_c)
        d_ogs = torch.empty_like(ogs_c)
        d_ns = torch.empty_like(ns_c)
        gated_h_recomp = torch.empty((bt, C_in), device=ns_c.device, dtype=dtype)
        part_dsh = (
            torch.empty((num_row_blocks,), device=ns_c.device, dtype=torch.float32)
            if compute_dsh
            else dummy
        )
        _sigmoid_head_bias_mul_bwd_recomp_kernel[(num_row_blocks,)](
            og_c,
            ogs_c,
            ns_c,
            d_gated_h,
            sh_c,
            d_og,
            d_ogs,
            d_ns,
            gated_h_recomp,
            part_dsh,
            n_rows,
            D=D,
            HAS_SCALE=ctx.has_s_hist,
            COMPUTE_DS=compute_dsh,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_D=block_d,
            num_warps=4,
        )
        del d_gated_h
        dw_hist = torch.mm(g_out.t(), gated_h_recomp).to(ctx.w_hist_dtype)
        del gated_h_recomp
        d_s_hist = (
            part_dsh.sum(dtype=torch.float32).reshape(ctx.s_hist_shape).to(ctx.s_hist_dtype)
            if compute_dsh
            else None
        )

        d_gated_c = torch.mm(g_out, wo_t)
        d_cg = torch.empty_like(cg_c)
        d_nc = torch.empty_like(nc_c)
        gated_c_recomp = torch.empty((bt, C_in), device=ns_c.device, dtype=dtype)
        part_dso = (
            torch.empty((num_row_blocks,), device=ns_c.device, dtype=torch.float32)
            if compute_dso
            else dummy
        )
        _head_sigmoid_mul_bwd_recomp_kernel[(num_row_blocks,)](
            cg_c,
            nc_c,
            d_gated_c,
            so_c,
            d_cg,
            d_nc,
            gated_c_recomp,
            part_dso,
            n_rows,
            D=D,
            HAS_SCALE=ctx.has_s_out,
            COMPUTE_DS=compute_dso,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_D=block_d,
            num_warps=4,
        )
        del d_gated_c
        dw_out = torch.mm(g_out.t(), gated_c_recomp).to(ctx.w_out_dtype)
        del gated_c_recomp
        d_s_out = (
            part_dso.sum(dtype=torch.float32).reshape(ctx.s_out_shape).to(ctx.s_out_dtype)
            if compute_dso
            else None
        )
        return d_og, d_ogs, d_ns, d_nc, d_cg, dw_hist, dw_out, d_s_hist, d_s_out


def _fused_history_out_proj_v8(
    og_logits: torch.Tensor,
    og_skip: torch.Tensor,
    norm_states: torch.Tensor,
    norm_ctx: torch.Tensor,
    cg_logits: torch.Tensor,
    history_proj: nn.Linear,
    out_proj: nn.Linear,
    res_hist_scale: torch.Tensor | None = None,
    res_out_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused Iris-1C-v8 symmetric head-skip history + pre-normalized content readout with CPU fallback."""
    if (
        _HAS_TRITON
        and og_logits.is_cuda
        and og_skip.is_cuda
        and norm_states.is_cuda
        and norm_ctx.is_cuda
        and cg_logits.is_cuda
        and _linear_is_plain_no_bias(history_proj)
        and _linear_is_plain_no_bias(out_proj)
        and history_proj.weight.is_cuda
        and out_proj.weight.is_cuda
        and (res_hist_scale is None or (res_hist_scale.is_cuda and res_hist_scale.numel() == 1))
        and (res_out_scale is None or (res_out_scale.is_cuda and res_out_scale.numel() == 1))
        and norm_states.size(-1) <= 1024
        and og_logits.numel() == norm_states.numel() == norm_ctx.numel()
        and norm_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and norm_ctx.dtype == norm_states.dtype
        and og_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and og_skip.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and cg_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedHistoryOutProjV8.apply(
            og_logits,
            og_skip,
            norm_states,
            norm_ctx,
            cg_logits,
            history_proj.weight,
            out_proj.weight,
            res_hist_scale,
            res_out_scale,
        )
    B, T, H, D = norm_states.shape
    og_f = og_logits.float().view(B, T, H, D) + og_skip.float().unsqueeze(-1)
    gated_hist = (torch.sigmoid(og_f) * norm_states.float()).flatten(-2).to(norm_states.dtype)
    gated_ctx = (torch.sigmoid(cg_logits.float()).unsqueeze(-1) * norm_ctx.float()).flatten(-2).to(norm_ctx.dtype)
    hist_out = history_proj(gated_hist)
    ctx_out = out_proj(gated_ctx)
    if res_hist_scale is not None:
        hist_out = res_hist_scale.to(hist_out.dtype) * hist_out
    if res_out_scale is not None:
        ctx_out = res_out_scale.to(ctx_out.dtype) * ctx_out
    return hist_out + ctx_out


def _row_strided_2d(t: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Return (tensor, row_stride) with zero copy when last dim is contiguous and rows are uniformly strided."""
    if t.ndim == 2 and t.stride(1) == 1:
        return t, t.stride(0)
    if (
        t.ndim == 3
        and t.stride(2) == 1
        and (t.size(0) <= 1 or t.stride(0) == t.size(1) * t.stride(1))
    ):
        return t, t.stride(1)
    tc = t.contiguous()
    return tc, tc.size(-1)


class _FusedEcBusStep(torch.autograd.Function):
    """Fused zero-spill cross-layer ec_bus EMA + [cur_ec, next_bus] pack."""

    @staticmethod
    def forward(
        ctx,
        prev_bus: torch.Tensor,
        cur_ec: torch.Tensor,
        alpha_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pb_c = prev_bus.contiguous()
        ce_c = cur_ec.contiguous()
        al_c = alpha_logit.contiguous()
        B, T, E = ce_c.shape
        n_rows = B * T
        dtype = ce_c.dtype

        next_bus = torch.empty_like(ce_c)
        next_ec_in = torch.empty((B, T, 2 * E), device=ce_c.device, dtype=dtype)
        block_e = max(16, triton.next_power_of_2(E))
        rows_per_cta = 16 if block_e <= 32 else 8
        if n_rows > 0:
            _ec_bus_ema_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                pb_c,
                ce_c,
                al_c,
                next_bus,
                next_ec_in,
                n_rows,
                E=E,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_E=block_e,
                num_warps=4,
            )

        ctx.block_e = block_e
        ctx.al_dtype = alpha_logit.dtype
        ctx.save_for_backward(pb_c, ce_c, al_c)
        return next_bus, next_ec_in

    @staticmethod
    def backward(ctx, grad_next_bus: torch.Tensor | None, grad_next_ec_in: torch.Tensor | None):
        if grad_next_bus is None and grad_next_ec_in is None:
            return None, None, None
        pb_c, ce_c, al_c = ctx.saved_tensors
        B, T, E = ce_c.shape
        n_rows = B * T
        if n_rows == 0:
            return (
                torch.empty_like(pb_c),
                torch.empty_like(ce_c),
                torch.zeros_like(al_c, dtype=ctx.al_dtype),
            )

        has_gnb = grad_next_bus is not None
        has_gecin = grad_next_ec_in is not None
        dummy = ce_c.new_empty(1)
        gnb_c = grad_next_bus.contiguous() if has_gnb else dummy
        gecin_c = grad_next_ec_in.contiguous() if has_gecin else dummy

        d_pb = torch.empty_like(pb_c)
        d_ce = torch.empty_like(ce_c)
        block_e = ctx.block_e
        step_rows = 16 if block_e <= 32 else 8
        rows_per_block = (
            256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        )
        num_row_blocks = triton.cdiv(n_rows, rows_per_block)
        part_da = torch.empty((num_row_blocks, E), device=ce_c.device, dtype=torch.float32)

        _ec_bus_ema_bwd_kernel[(num_row_blocks,)](
            pb_c,
            ce_c,
            al_c,
            gnb_c,
            gecin_c,
            d_pb,
            d_ce,
            part_da,
            n_rows,
            E=E,
            HAS_GNB=has_gnb,
            HAS_GECIN=has_gecin,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )
        sig_al = torch.sigmoid(al_c.float())
        d_al = (part_da.sum(dim=0) * sig_al * (1.0 - sig_al)).to(ctx.al_dtype)
        return d_pb, d_ce, d_al


def _fused_ec_bus_step(
    prev_bus: torch.Tensor,
    cur_ec: torch.Tensor,
    alpha_logit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute next_bus = sig(alpha)*prev_bus + (1-sig(alpha))*cur_ec and next_ec_in = cat(cur_ec, next_bus)."""
    if (
        _HAS_TRITON
        and prev_bus.is_cuda
        and cur_ec.is_cuda
        and alpha_logit.is_cuda
        and prev_bus.shape == cur_ec.shape
        and prev_bus.dtype == cur_ec.dtype
        and cur_ec.size(-1) <= 256
        and cur_ec.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedEcBusStep.apply(prev_bus, cur_ec, alpha_logit)
    alpha = torch.sigmoid(alpha_logit.float())
    next_bus = (alpha * prev_bus.float() + (1.0 - alpha) * cur_ec.float()).to(cur_ec.dtype)
    next_ec_in = torch.cat((cur_ec, next_bus), dim=-1)
    return next_bus, next_ec_in


class _FusedAddStrided(torch.autograd.Function):
    """Zero-copy 2-way or 3-way row-strided add with zero-kernel backward."""

    @staticmethod
    def forward(
        ctx, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None = None
    ) -> torch.Tensor:
        a_s, stride_a = _row_strided_2d(a)
        b_s, stride_b = _row_strided_2d(b)
        has_c = c is not None
        if has_c:
            c_s, stride_c = _row_strided_2d(c)
        else:
            c_s = a_s.new_empty(1)
            stride_c = a.size(-1)
        C = a.size(-1)
        n_rows = a.numel() // C
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
        if n_rows > 0:
            block_c = max(16, triton.next_power_of_2(C))
            rows_per_cta = 16 if block_c <= 32 else (8 if block_c <= 64 else 4)
            _add3_strided_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                a_s,
                b_s,
                c_s,
                out,
                n_rows,
                stride_a,
                stride_b,
                stride_c,
                C=C,
                HAS_C=has_c,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_C=block_c,
                num_warps=4,
            )
        ctx.has_c = has_c
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        return grad_out, grad_out, (grad_out if ctx.has_c else None)


def _fused_add_strided(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and (c is None or c.is_cuda)
        and a.shape == b.shape
        and (c is None or a.shape == c.shape)
        and a.dtype == b.dtype
        and (c is None or a.dtype == c.dtype)
        and a.size(-1) <= 256
        and a.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedAddStrided.apply(a, b, c)
    return (a + b) if c is None else (a + b + c)


class _FusedAdd2Tanh(torch.autograd.Function):
    """Zero-copy fused tanh(a + b (+ c)) where all inputs may be row-strided."""

    @staticmethod
    def forward(
        ctx, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None = None
    ) -> torch.Tensor:
        a_s, stride_a = _row_strided_2d(a)
        b_s, stride_b = _row_strided_2d(b)
        has_c = c is not None
        if has_c:
            c_s, stride_c = _row_strided_2d(c)
        else:
            c_s = a_s.new_empty(1)
            stride_c = a.size(-1)
        R = a.size(-1)
        n_rows = a.numel() // R
        out = torch.empty(a.shape, device=a.device, dtype=a.dtype)
        if n_rows > 0:
            block_r = max(16, triton.next_power_of_2(R))
            rows_per_cta = 8 if block_r <= 64 else 4
            _add2_tanh_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                a_s,
                b_s,
                c_s,
                out,
                n_rows,
                stride_a,
                stride_b,
                stride_c,
                R=R,
                HAS_C=has_c,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_R=block_r,
                num_warps=4,
            )
        ctx.has_c = has_c
        ctx.save_for_backward(out)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (y,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        ds = torch.empty_like(y)
        n_elements = y.numel()
        if n_elements > 0:
            BLOCK = 1024
            _add2_tanh_bwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                y, dy_c, ds, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return ds, ds, (ds if ctx.has_c else None)


def _fused_add2_tanh(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor | None = None
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and (c is None or c.is_cuda)
        and a.shape == b.shape
        and (c is None or a.shape == c.shape)
        and a.dtype == b.dtype
        and (c is None or a.dtype == c.dtype)
        and a.size(-1) <= 256
        and a.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedAdd2Tanh.apply(a, b, c)
    s = a + b.to(a.dtype)
    if c is not None:
        s = s + c.to(a.dtype)
    return torch.tanh(s)


class _FusedAddV8SiLU(torch.autograd.Function):
    """Zero-copy fused 3/4/5-way add + SiLU (reusing _add3_silu_bwd_kernel)."""

    @staticmethod
    def forward(
        ctx,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        d: torch.Tensor | None = None,
        e: torch.Tensor | None = None,
    ) -> torch.Tensor:
        a_c = a.contiguous()
        b_c = b.contiguous()
        c_s, stride_c = _row_strided_2d(c)
        has_d = d is not None
        has_e = e is not None
        dummy = a_c.new_empty(1)
        if has_d:
            d_s, stride_d = _row_strided_2d(d)
        else:
            d_s, stride_d = dummy, a_c.size(-1)
        if has_e:
            e_s, stride_e = _row_strided_2d(e)
        else:
            e_s, stride_e = dummy, a_c.size(-1)

        R = a_c.size(-1)
        n_rows = a_c.numel() // R
        s_buf = torch.empty_like(a_c)
        out = torch.empty_like(a_c)
        if n_rows > 0:
            block_r = max(16, triton.next_power_of_2(R))
            rows_per_cta = 8 if block_r <= 64 else 4
            _add5_silu_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                a_c,
                b_c,
                c_s,
                d_s,
                e_s,
                s_buf,
                out,
                n_rows,
                stride_c,
                stride_d,
                stride_e,
                R=R,
                HAS_D=has_d,
                HAS_E=has_e,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_R=block_r,
                num_warps=4,
            )
        ctx.has_d = has_d
        ctx.has_e = has_e
        ctx.save_for_backward(s_buf)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        (s_buf,) = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        ds = torch.empty_like(s_buf)
        n_elements = s_buf.numel()
        if n_elements > 0:
            BLOCK = 1024
            _add3_silu_bwd_kernel[(triton.cdiv(n_elements, BLOCK),)](
                s_buf, dy_c, ds, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return ds, ds, ds, (ds if ctx.has_d else None), (ds if ctx.has_e else None)


def _fused_add_v8_silu(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor | None = None,
    e: torch.Tensor | None = None,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and a.is_cuda
        and b.is_cuda
        and c.is_cuda
        and (d is None or d.is_cuda)
        and (e is None or e.is_cuda)
        and a.shape == b.shape == c.shape
        and (d is None or a.shape == d.shape)
        and (e is None or a.shape == e.shape)
        and a.dtype == b.dtype == c.dtype
        and (d is None or a.dtype == d.dtype)
        and (e is None or a.dtype == e.dtype)
        and a.size(-1) <= 256
        and a.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedAddV8SiLU.apply(a, b, c, d, e)
    s = a + b + c
    if d is not None:
        s = s + d
    if e is not None:
        s = s + e
    return F.silu(s)


class _FusedSkipCombine(torch.autograd.Function):
    """Zero-copy symmetric head-skip combiner: og_s = cur_og + ec_og; cg_tot = cg_up + cur_cg + ec_cg."""

    @staticmethod
    def forward(
        ctx,
        cg_up: torch.Tensor,
        cur_oc_skip: torch.Tensor,
        ec_oc_skip: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cg_c = cg_up.contiguous()
        cur_s, stride_cur = _row_strided_2d(cur_oc_skip)
        has_ec = ec_oc_skip is not None
        if has_ec:
            ec_s, stride_ec = _row_strided_2d(ec_oc_skip)
        else:
            ec_s = cg_c.new_empty(1)
            stride_ec = 2 * cg_c.size(-1)
        H = cg_c.size(-1)
        n_rows = cg_c.numel() // H
        og_s_out = torch.empty_like(cg_c)
        cg_tot_out = torch.empty_like(cg_c)
        if n_rows > 0:
            block_h = max(16, triton.next_power_of_2(H))
            rows_per_cta = 16 if block_h <= 32 else 8
            _skip_combine_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                cg_c,
                cur_s,
                ec_s,
                og_s_out,
                cg_tot_out,
                n_rows,
                stride_cur,
                stride_ec,
                H=H,
                HAS_EC=has_ec,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_H=block_h,
                num_warps=4,
            )
        ctx.has_ec = has_ec
        ctx.shape_h = cg_c.shape
        ctx.dtype = cg_c.dtype
        return og_s_out, cg_tot_out

    @staticmethod
    def backward(ctx, grad_og_s: torch.Tensor | None, grad_cg_tot: torch.Tensor | None):
        if grad_og_s is None and grad_cg_tot is None:
            return None, None, None
        dev = grad_og_s.device if grad_og_s is not None else grad_cg_tot.device
        g_og = (
            grad_og_s.contiguous()
            if grad_og_s is not None
            else torch.zeros(ctx.shape_h, device=dev, dtype=ctx.dtype)
        )
        g_cg = (
            grad_cg_tot.contiguous()
            if grad_cg_tot is not None
            else torch.zeros(ctx.shape_h, device=dev, dtype=ctx.dtype)
        )
        g_oc = torch.cat((g_og, g_cg), dim=-1)
        return g_cg, g_oc, (g_oc if ctx.has_ec else None)


def _fused_skip_combine(
    cg_up: torch.Tensor,
    cur_oc_skip: torch.Tensor,
    ec_oc_skip: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _HAS_TRITON
        and cg_up.is_cuda
        and cur_oc_skip.is_cuda
        and (ec_oc_skip is None or ec_oc_skip.is_cuda)
        and cg_up.dtype == cur_oc_skip.dtype
        and (ec_oc_skip is None or cg_up.dtype == ec_oc_skip.dtype)
        and cg_up.size(-1) <= 128
        and cg_up.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedSkipCombine.apply(cg_up, cur_oc_skip, ec_oc_skip)
    H = cg_up.size(-1)
    og_s = cur_oc_skip[..., :H]
    cg_s = cur_oc_skip[..., H:]
    if ec_oc_skip is not None:
        og_s = og_s + ec_oc_skip[..., :H]
        cg_s = cg_s + ec_oc_skip[..., H:]
    return og_s, cg_up + cg_s


class _FusedEcInProj(torch.autograd.Function):
    """Single stacked cuBLAS GEMM for all 7 prev_ec_* control-bus projections (zero-copy sliced views)."""

    @staticmethod
    def forward(
        ctx,
        ec_in: torch.Tensor,
        w_decay: torch.Tensor,
        w_vg: torch.Tensor | None,
        w_beta: torch.Tensor,
        w_erase: torch.Tensor,
        w_og: torch.Tensor,
        w_ogs: torch.Tensor,
        w_cgs: torch.Tensor,
    ):
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype if amp_dtype is not None else torch.promote_types(ec_in.dtype, w_decay.dtype)
        )
        B, T, E = ec_in.shape
        bt = B * T
        has_vg = w_vg is not None
        c_dec = w_decay.size(0)
        c_vg = w_vg.size(0) if has_vg else 0
        c_b = w_beta.size(0)
        c_e = w_erase.size(0)
        c_be = c_b + c_e
        c_og = w_og.size(0)
        c_ogs = w_ogs.size(0)
        c_cgs = w_cgs.size(0)
        c_oc = c_ogs + c_cgs
        c_tot = c_dec + c_vg + c_be + c_og + c_oc

        with torch.autocast(device_type="cuda", enabled=False):
            ec_g = ec_in.to(gemm_dtype).contiguous().view(bt, E)
            parts = [w_decay]
            if has_vg:
                parts.append(w_vg)
            parts.extend((w_beta, w_erase, w_og, w_ogs, w_cgs))
            W_all = torch.cat(parts, dim=0).to(gemm_dtype).contiguous()
            Y = torch.empty((bt, c_tot), device=ec_in.device, dtype=gemm_dtype)
            if bt > 0:
                torch.mm(ec_g, W_all.t(), out=Y)

        Y3 = Y.view(B, T, c_tot)
        o0 = c_dec
        o1 = o0 + c_vg
        o2 = o1 + c_be
        o3 = o2 + c_og

        ctx.B = B
        ctx.T = T
        ctx.has_vg = has_vg
        ctx.sizes = (c_dec, c_vg, c_b, c_e, c_og, c_ogs, c_cgs)
        ctx.ec_dtype = ec_in.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.w_dtypes = (
            w_decay.dtype,
            w_vg.dtype if has_vg else torch.float32,
            w_beta.dtype,
            w_erase.dtype,
            w_og.dtype,
            w_ogs.dtype,
            w_cgs.dtype,
        )
        ctx.save_for_backward(ec_g, W_all)
        return (
            Y3[:, :, :o0],
            (Y3[:, :, o0:o1] if has_vg else None),
            Y3[:, :, o1:o2],
            Y3[:, :, o2:o3],
            Y3[:, :, o3:],
        )

    @staticmethod
    def backward(ctx, g_dec, g_vg, g_be, g_og, g_oc):
        if g_dec is None and g_vg is None and g_be is None and g_og is None and g_oc is None:
            return (None,) * 8
        ec_g, W_all = ctx.saved_tensors
        B, T = ctx.B, ctx.T
        bt, E = ec_g.shape
        c_dec, c_vg, c_b, c_e, c_og, c_ogs, c_cgs = ctx.sizes
        c_be = c_b + c_e
        c_oc = c_ogs + c_cgs
        gemm_dtype = ctx.gemm_dtype
        dev = ec_g.device

        if bt == 0:
            d_ec = (
                torch.empty((B, T, E), device=dev, dtype=ctx.ec_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            dw_list = []
            for idx, (sz, dt) in enumerate(zip(ctx.sizes, ctx.w_dtypes)):
                if idx == 1 and not ctx.has_vg:
                    dw_list.append(None)
                elif ctx.needs_input_grad[idx + 1]:
                    dw_list.append(torch.zeros((sz, E), device=dev, dtype=dt))
                else:
                    dw_list.append(None)
            return (d_ec, *dw_list)

        def _prep(g, cols):
            if g is None:
                return torch.zeros((bt, cols), device=dev, dtype=gemm_dtype)
            return g.to(gemm_dtype).reshape(bt, cols)

        with torch.autocast(device_type="cuda", enabled=False):
            g_parts = [_prep(g_dec, c_dec)]
            if ctx.has_vg:
                g_parts.append(_prep(g_vg, c_vg))
            g_parts.extend((_prep(g_be, c_be), _prep(g_og, c_og), _prep(g_oc, c_oc)))
            g_all = torch.cat(g_parts, dim=-1)

            d_ec = (
                torch.mm(g_all, W_all).to(ctx.ec_dtype).view(B, T, E)
                if ctx.needs_input_grad[0]
                else None
            )
            need_any_dw = any(ctx.needs_input_grad[1:])
            if need_any_dw:
                dW_all = torch.mm(g_all.t(), ec_g)
                base_dt = ctx.w_dtypes[0]
                same_dt = all(
                    (dt == base_dt)
                    for idx, dt in enumerate(ctx.w_dtypes)
                    if not (idx == 1 and not ctx.has_vg)
                )
                if same_dt:
                    dW_cast = dW_all.to(base_dt)
                else:
                    dW_cast = None
                dw_list = []
                cur = 0
                for idx, (sz, dt) in enumerate(zip(ctx.sizes, ctx.w_dtypes)):
                    if idx == 1 and not ctx.has_vg:
                        dw_list.append(None)
                        continue
                    nxt = cur + sz
                    if ctx.needs_input_grad[idx + 1]:
                        if dW_cast is not None:
                            dw_list.append(dW_cast[cur:nxt].contiguous())
                        else:
                            dw_list.append(dW_all[cur:nxt].to(dt).contiguous())
                    else:
                        dw_list.append(None)
                    cur = nxt
            else:
                dw_list = [None] * 7
        return (d_ec, *dw_list)


class _FusedPrevOgProj(torch.autograd.Function):
    """Single stacked cuBLAS GEMM for all 3 (or 5 with v9 decay+vg) prev_og_* projections (zero-copy views)."""

    @staticmethod
    def forward(
        ctx,
        prev_og: torch.Tensor,
        w_hw: torch.Tensor,
        w_beta: torch.Tensor,
        w_erase: torch.Tensor,
        w_decay: torch.Tensor | None = None,
        w_vg: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype if amp_dtype is not None else torch.promote_types(prev_og.dtype, w_hw.dtype)
        )
        B, T, R = prev_og.shape
        bt = B * T
        has_dec = w_decay is not None
        has_vg = w_vg is not None
        c_hw = w_hw.size(0)
        c_b = w_beta.size(0)
        c_e = w_erase.size(0)
        c_be = c_b + c_e
        c_dec = w_decay.size(0) if has_dec else 0
        c_vg = w_vg.size(0) if has_vg else 0
        c_tot = c_hw + c_be + c_dec + c_vg

        with torch.autocast(device_type="cuda", enabled=False):
            og_g = prev_og.to(gemm_dtype).contiguous().view(bt, R)
            parts = [w_hw, w_beta, w_erase]
            if has_dec:
                parts.append(w_decay)
            if has_vg:
                parts.append(w_vg)
            W_all = torch.cat(parts, dim=0).to(gemm_dtype).contiguous()
            Y = torch.empty((bt, c_tot), device=prev_og.device, dtype=gemm_dtype)
            if bt > 0:
                torch.mm(og_g, W_all.t(), out=Y)

        Y3 = Y.view(B, T, c_tot)
        o0 = c_hw
        o1 = o0 + c_be
        o2 = o1 + c_dec
        ctx.B = B
        ctx.T = T
        ctx.has_dec = has_dec
        ctx.has_vg = has_vg
        ctx.sizes = (c_hw, c_b, c_e, c_dec, c_vg)
        ctx.og_dtype = prev_og.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.w_dtypes = (
            w_hw.dtype,
            w_beta.dtype,
            w_erase.dtype,
            w_decay.dtype if has_dec else torch.float32,
            w_vg.dtype if has_vg else torch.float32,
        )
        ctx.save_for_backward(og_g, W_all)
        return (
            Y3[:, :, :o0],
            Y3[:, :, o0:o1],
            (Y3[:, :, o1:o2] if has_dec else None),
            (Y3[:, :, o2:] if has_vg else None),
        )

    @staticmethod
    def backward(
        ctx,
        g_hw: torch.Tensor | None,
        g_be: torch.Tensor | None,
        g_dec: torch.Tensor | None,
        g_vg: torch.Tensor | None,
    ):
        if g_hw is None and g_be is None and g_dec is None and g_vg is None:
            return None, None, None, None, None, None
        og_g, W_all = ctx.saved_tensors
        B, T = ctx.B, ctx.T
        bt, R = og_g.shape
        c_hw, c_b, c_e, c_dec, c_vg = ctx.sizes
        c_be = c_b + c_e
        gemm_dtype = ctx.gemm_dtype
        dev = og_g.device

        if bt == 0:
            d_og = (
                torch.empty((B, T, R), device=dev, dtype=ctx.og_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            dw_list = []
            active = (True, True, True, ctx.has_dec, ctx.has_vg)
            for idx, (act, sz, dt) in enumerate(zip(active, ctx.sizes, ctx.w_dtypes)):
                if act and ctx.needs_input_grad[idx + 1]:
                    dw_list.append(torch.zeros((sz, R), device=dev, dtype=dt))
                else:
                    dw_list.append(None)
            return (d_og, *dw_list)

        def _prep(g, cols):
            if g is None:
                return torch.zeros((bt, cols), device=dev, dtype=gemm_dtype)
            return g.to(gemm_dtype).reshape(bt, cols)

        with torch.autocast(device_type="cuda", enabled=False):
            g_parts = [_prep(g_hw, c_hw), _prep(g_be, c_be)]
            if ctx.has_dec:
                g_parts.append(_prep(g_dec, c_dec))
            if ctx.has_vg:
                g_parts.append(_prep(g_vg, c_vg))
            g_all = torch.cat(g_parts, dim=-1)
            d_og = (
                torch.mm(g_all, W_all).to(ctx.og_dtype).view(B, T, R)
                if ctx.needs_input_grad[0]
                else None
            )
            if any(ctx.needs_input_grad[1:]):
                dW_all = torch.mm(g_all.t(), og_g)
                active = (True, True, True, ctx.has_dec, ctx.has_vg)
                base_dt = ctx.w_dtypes[0]
                same_dt = all(dt == base_dt for act, dt in zip(active, ctx.w_dtypes) if act)
                dW_c = dW_all.to(base_dt) if same_dt else None
                dw_list = []
                cur = 0
                for idx, (act, sz, dt) in enumerate(zip(active, ctx.sizes, ctx.w_dtypes)):
                    if not act:
                        dw_list.append(None)
                        continue
                    nxt = cur + sz
                    if ctx.needs_input_grad[idx + 1]:
                        if dW_c is not None:
                            dw_list.append(dW_c[cur:nxt].contiguous())
                        else:
                            dw_list.append(dW_all[cur:nxt].to(dt).contiguous())
                    else:
                        dw_list.append(None)
                    cur = nxt
            else:
                dw_list = [None] * 5
        return (d_og, *dw_list)


class _FusedCurEcProj(torch.autograd.Function):
    """Single stacked cuBLAS GEMM for state_energy_proj + agree_energy_proj + og_direct_skip + cg_direct_skip."""

    @staticmethod
    def forward(
        ctx,
        ec_cat: torch.Tensor,
        w_se: torch.Tensor,
        w_agree: torch.Tensor,
        w_ogs: torch.Tensor,
        w_cgs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype if amp_dtype is not None else torch.promote_types(ec_cat.dtype, w_se.dtype)
        )
        B, T, E = ec_cat.shape
        bt = B * T
        H = w_se.size(1)
        c_og = w_se.size(0)
        c_tot = c_og + 2 * H

        with torch.autocast(device_type="cuda", enabled=False):
            ec_g = ec_cat.to(gemm_dtype).contiguous().view(bt, E)
            w_og_cat = torch.cat((w_se, w_agree), dim=1)
            W_all = torch.cat((w_og_cat, w_ogs, w_cgs), dim=0).to(gemm_dtype).contiguous()
            Y = torch.empty((bt, c_tot), device=ec_cat.device, dtype=gemm_dtype)
            if bt > 0:
                torch.mm(ec_g, W_all.t(), out=Y)

        Y3 = Y.view(B, T, c_tot)
        ctx.B = B
        ctx.T = T
        ctx.H = H
        ctx.c_og = c_og
        ctx.ec_dtype = ec_cat.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.w_dtypes = (w_se.dtype, w_agree.dtype, w_ogs.dtype, w_cgs.dtype)
        ctx.save_for_backward(ec_g, W_all)
        return Y3[:, :, :c_og], Y3[:, :, c_og:]

    @staticmethod
    def backward(ctx, g_og: torch.Tensor | None, g_oc: torch.Tensor | None):
        if g_og is None and g_oc is None:
            return None, None, None, None, None
        ec_g, W_all = ctx.saved_tensors
        B, T = ctx.B, ctx.T
        bt, E = ec_g.shape
        H = ctx.H
        c_og = ctx.c_og
        gemm_dtype = ctx.gemm_dtype
        dev = ec_g.device

        if bt == 0:
            return (
                torch.empty((B, T, E), device=dev, dtype=ctx.ec_dtype)
                if ctx.needs_input_grad[0]
                else None,
                torch.zeros((c_og, H), device=dev, dtype=ctx.w_dtypes[0])
                if ctx.needs_input_grad[1]
                else None,
                torch.zeros((c_og, H), device=dev, dtype=ctx.w_dtypes[1])
                if ctx.needs_input_grad[2]
                else None,
                torch.zeros((H, E), device=dev, dtype=ctx.w_dtypes[2])
                if ctx.needs_input_grad[3]
                else None,
                torch.zeros((H, E), device=dev, dtype=ctx.w_dtypes[3])
                if ctx.needs_input_grad[4]
                else None,
            )

        with torch.autocast(device_type="cuda", enabled=False):
            go = (
                g_og.to(gemm_dtype).reshape(bt, c_og)
                if g_og is not None
                else torch.zeros((bt, c_og), device=dev, dtype=gemm_dtype)
            )
            gc = (
                g_oc.to(gemm_dtype).reshape(bt, 2 * H)
                if g_oc is not None
                else torch.zeros((bt, 2 * H), device=dev, dtype=gemm_dtype)
            )
            g_all = torch.cat((go, gc), dim=-1)
            d_ec = (
                torch.mm(g_all, W_all).to(ctx.ec_dtype).view(B, T, E)
                if ctx.needs_input_grad[0]
                else None
            )
            if any(ctx.needs_input_grad[1:]):
                dW_all = torch.mm(g_all.t(), ec_g)
                if ctx.w_dtypes[0] == ctx.w_dtypes[1] == ctx.w_dtypes[2] == ctx.w_dtypes[3]:
                    dW_c = dW_all.to(ctx.w_dtypes[0])
                    dw_se = dW_c[:c_og, :H].contiguous() if ctx.needs_input_grad[1] else None
                    dw_ag = dW_c[:c_og, H:].contiguous() if ctx.needs_input_grad[2] else None
                    dw_ogs = dW_c[c_og : c_og + H].contiguous() if ctx.needs_input_grad[3] else None
                    dw_cgs = dW_c[c_og + H :].contiguous() if ctx.needs_input_grad[4] else None
                else:
                    dw_se = dW_all[:c_og, :H].to(ctx.w_dtypes[0]).contiguous() if ctx.needs_input_grad[1] else None
                    dw_ag = dW_all[:c_og, H:].to(ctx.w_dtypes[1]).contiguous() if ctx.needs_input_grad[2] else None
                    dw_ogs = dW_all[c_og : c_og + H].to(ctx.w_dtypes[2]).contiguous() if ctx.needs_input_grad[3] else None
                    dw_cgs = dW_all[c_og + H :].to(ctx.w_dtypes[3]).contiguous() if ctx.needs_input_grad[4] else None
            else:
                dw_se = dw_ag = dw_ogs = dw_cgs = None
        return d_ec, dw_se, dw_ag, dw_ogs, dw_cgs


class _FusedOgCgUpProj(torch.autograd.Function):
    """Single-cast shared-input cuBLAS projections for (out_gate_up, content_gate_up) with fused bias & addmm_ bwd."""

    @staticmethod
    def forward(
        ctx,
        og_mid: torch.Tensor,
        w_og_up: torch.Tensor,
        b_og_up: torch.Tensor | None,
        w_cg_up: torch.Tensor,
        b_cg_up: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype if amp_dtype is not None else torch.promote_types(og_mid.dtype, w_og_up.dtype)
        )
        B, T, R = og_mid.shape
        bt = B * T
        c_og = w_og_up.size(0)
        c_cg = w_cg_up.size(0)
        has_b_og = b_og_up is not None
        has_b_cg = b_cg_up is not None

        with torch.autocast(device_type="cuda", enabled=False):
            x_g = og_mid.to(gemm_dtype).contiguous().view(bt, R)
            w_og_g = w_og_up.to(gemm_dtype).contiguous()
            w_cg_g = w_cg_up.to(gemm_dtype).contiguous()
            og_out = torch.empty((bt, c_og), device=og_mid.device, dtype=gemm_dtype)
            cg_out = torch.empty((bt, c_cg), device=og_mid.device, dtype=gemm_dtype)
            if bt > 0:
                if has_b_og:
                    torch.addmm(b_og_up.to(gemm_dtype), x_g, w_og_g.t(), out=og_out)
                else:
                    torch.mm(x_g, w_og_g.t(), out=og_out)
                if has_b_cg:
                    torch.addmm(b_cg_up.to(gemm_dtype), x_g, w_cg_g.t(), out=cg_out)
                else:
                    torch.mm(x_g, w_cg_g.t(), out=cg_out)

        ctx.B = B
        ctx.T = T
        ctx.has_b_og = has_b_og
        ctx.has_b_cg = has_b_cg
        ctx.x_dtype = og_mid.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.w_og_dtype = w_og_up.dtype
        ctx.b_og_dtype = b_og_up.dtype if has_b_og else torch.float32
        ctx.w_cg_dtype = w_cg_up.dtype
        ctx.b_cg_dtype = b_cg_up.dtype if has_b_cg else torch.float32
        ctx.save_for_backward(x_g, w_og_g, w_cg_g)
        return og_out.view(B, T, c_og), cg_out.view(B, T, c_cg)

    @staticmethod
    def backward(ctx, grad_og: torch.Tensor | None, grad_cg: torch.Tensor | None):
        if grad_og is None and grad_cg is None:
            return None, None, None, None, None
        x_g, w_og_g, w_cg_g = ctx.saved_tensors
        B, T = ctx.B, ctx.T
        bt, R = x_g.shape
        gemm_dtype = ctx.gemm_dtype
        dev = x_g.device

        if bt == 0:
            return (
                torch.empty((B, T, R), device=dev, dtype=ctx.x_dtype)
                if ctx.needs_input_grad[0]
                else None,
                torch.zeros_like(w_og_g, dtype=ctx.w_og_dtype)
                if ctx.needs_input_grad[1]
                else None,
                torch.zeros((w_og_g.size(0),), device=dev, dtype=ctx.b_og_dtype)
                if (ctx.has_b_og and ctx.needs_input_grad[2])
                else None,
                torch.zeros_like(w_cg_g, dtype=ctx.w_cg_dtype)
                if ctx.needs_input_grad[3]
                else None,
                torch.zeros((w_cg_g.size(0),), device=dev, dtype=ctx.b_cg_dtype)
                if (ctx.has_b_cg and ctx.needs_input_grad[4])
                else None,
            )

        with torch.autocast(device_type="cuda", enabled=False):
            dx = None
            dw_og = db_og = None
            dw_cg = db_cg = None
            if grad_og is not None:
                g_og = grad_og.to(gemm_dtype).contiguous().view(bt, w_og_g.size(0))
                if ctx.needs_input_grad[0]:
                    dx = torch.mm(g_og, w_og_g)
                if ctx.needs_input_grad[1]:
                    dw_og = torch.mm(g_og.t(), x_g).to(ctx.w_og_dtype)
                if ctx.has_b_og and ctx.needs_input_grad[2]:
                    db_og = g_og.sum(dim=0, dtype=torch.float32).to(ctx.b_og_dtype)
            if grad_cg is not None:
                g_cg = grad_cg.to(gemm_dtype).contiguous().view(bt, w_cg_g.size(0))
                if ctx.needs_input_grad[0]:
                    if dx is None:
                        dx = torch.mm(g_cg, w_cg_g)
                    else:
                        dx.addmm_(g_cg, w_cg_g)
                if ctx.needs_input_grad[3]:
                    dw_cg = torch.mm(g_cg.t(), x_g).to(ctx.w_cg_dtype)
                if ctx.has_b_cg and ctx.needs_input_grad[4]:
                    db_cg = g_cg.sum(dim=0, dtype=torch.float32).to(ctx.b_cg_dtype)
            d_x = dx.to(ctx.x_dtype).view(B, T, R) if dx is not None else None
        return d_x, dw_og, db_og, dw_cg, db_cg


def _multi_slot_scan_reference(
    time_decay: torch.Tensor,
    write_gate: torch.Tensor,
    read_weights: torch.Tensor,
    value: torch.Tensor,
    initial: torch.Tensor | None = None,
    read_before_write: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch FP32 reference for multi-slot recurrence ``S_t = a_t * S_{t-1} + w_t * v_t``."""
    a = time_decay.float()
    w = write_gate.float()
    r = read_weights.float()
    v = value.float()
    batch_size, seq_len, num_heads, head_dim = v.shape
    num_slots = a.size(-1)

    if initial is None:
        state = torch.zeros(
            batch_size,
            num_heads,
            num_slots,
            head_dim,
            device=v.device,
            dtype=torch.float32,
        )
    else:
        state = initial.float()

    if seq_len == 0:
        return v.new_empty((batch_size, 0, num_heads, head_dim), dtype=torch.float32), state

    outputs = []
    for t in range(seq_len):
        if read_before_write:
            y_t = (r[:, t].unsqueeze(-1) * state).sum(dim=-2)
            state = a[:, t].unsqueeze(-1) * state + w[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
        else:
            state = a[:, t].unsqueeze(-1) * state + w[:, t].unsqueeze(-1) * v[:, t].unsqueeze(-2)
            y_t = (r[:, t].unsqueeze(-1) * state).sum(dim=-2)
        outputs.append(y_t)

    return torch.stack(outputs, dim=1), state


def multi_slot_scan(
    time_decay: torch.Tensor,
    write_gate: torch.Tensor,
    read_weights: torch.Tensor,
    value: torch.Tensor,
    initial: torch.Tensor | None = None,
    read_before_write: bool = True,
    *,
    strict_positive_decay: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute fused FP32 multi-slot recurrence and slot readout.

    Recurrence for each ``(b, h, m, d)``:
        ``S_t[m, d] = time_decay[t, m] * S_{t-1}[m, d] + write_gate[t, m] * value[t, d]``
    Readout:
        - ``read_before_write=True``:  ``y[t, d] = sum_m read_weights[t, m] * S_{t-1}[m, d]``
        - ``read_before_write=False``: ``y[t, d] = sum_m read_weights[t, m] * S_t[m, d]``

    Args:
        time_decay: ``(B, T, H, M)``
        write_gate: ``(B, T, H, M)``
        read_weights: ``(B, T, H, M)``
        value: ``(B, T, H, D)``
        initial: Optional ``(B, H, M, D)`` state ``S_{-1}`` before step 0.
        read_before_write: Whether readout uses ``S_{t-1}`` (True) or ``S_t`` (False).

    Returns:
        ``(outputs, final_state)`` in ``torch.float32`` with shapes
        ``(B, T, H, D)`` and ``(B, H, M, D)``.
    """
    if value.ndim != 4:
        raise ValueError(f"Expected 4D value (B, T, H, D), got {tuple(value.shape)}")
    batch_size, seq_len, num_heads, head_dim = value.shape
    num_slots = time_decay.size(-1)
    expected_gate_shape = (batch_size, seq_len, num_heads, num_slots)
    if (
        time_decay.shape != expected_gate_shape
        or write_gate.shape != expected_gate_shape
        or read_weights.shape != expected_gate_shape
    ):
        raise ValueError(
            f"Expected gate shapes {expected_gate_shape}, got "
            f"time_decay={tuple(time_decay.shape)}, "
            f"write_gate={tuple(write_gate.shape)}, "
            f"read_weights={tuple(read_weights.shape)}"
        )
    if initial is not None and initial.shape != (batch_size, num_heads, num_slots, head_dim):
        raise ValueError(
            f"Expected initial state shape {(batch_size, num_heads, num_slots, head_dim)}, "
            f"got {tuple(initial.shape)}"
        )

    if (
        _HAS_TRITON
        and value.is_cuda
        and batch_size > 0
        and seq_len > 0
        and num_heads > 0
        and num_slots <= 128
        and head_dim <= 128
    ):
        need_grad = torch.is_grad_enabled() and any(
            t is not None and t.requires_grad
            for t in (time_decay, write_gate, read_weights, value, initial)
        )
        use_chunk = False
        clamp_min = False
        if seq_len >= _MULTI_SLOT_CHUNK_MIN_SEQ_LEN:
            if strict_positive_decay:
                use_chunk = True
                clamp_min = True
            else:
                a_chk = time_decay.float()
                if bool(((a_chk > 1e-4) & (a_chk <= 1.0)).all()):
                    use_chunk = True
                    clamp_min = False

        if use_chunk:
            a = time_decay.float().contiguous()
            w = write_gate.float().contiguous()
            r = read_weights.float().contiguous()
            v = value.float().contiguous()
            init = None if initial is None else initial.float().contiguous()
            if need_grad:
                y, final_state = _TritonChunkMultiSlotScan.apply(
                    a,
                    w,
                    r,
                    v,
                    init,
                    bool(read_before_write),
                    clamp_min,
                    _MULTI_SLOT_CHUNK_DOT_PRECISION,
                )
            else:
                y, final_state, _, _ = _triton_chunk_multi_slot_scan_fwd(
                    a,
                    w,
                    r,
                    v,
                    init,
                    read_before_write=bool(read_before_write),
                    clamp_min=clamp_min,
                    dot_precision=_MULTI_SLOT_CHUNK_DOT_PRECISION,
                )
            return y, final_state

        a = time_decay.float().transpose(1, 2).contiguous()
        w = write_gate.float().transpose(1, 2).contiguous()
        r = read_weights.float().transpose(1, 2).contiguous()
        v = value.float().transpose(1, 2).contiguous()
        init = None if initial is None else initial.float().contiguous()
        if need_grad:
            y, final_state = _TritonMultiSlotScan.apply(a, w, r, v, init, bool(read_before_write))
        else:
            y, final_state, _ = _triton_multi_slot_scan_fwd(
                a, w, r, v, init, read_before_write=bool(read_before_write), save_ckpt=False
            )
        return y.transpose(1, 2), final_state

    return _multi_slot_scan_reference(
        time_decay,
        write_gate,
        read_weights,
        value,
        initial=initial,
        read_before_write=bool(read_before_write),
    )


class RMSNorm(nn.Module):
    """Parameter-free or affine RMSNorm strictly over the last dimension.

    Unlike ``GroupNorm`` (which normalizes across the sequence axis when given
    ``(B, C, T)`` or ``(B, T, C)``), normalizing strictly over ``head_dim`` preserves
    causality and guarantees train/inference consistency.
    """

    def __init__(self, dim: int, eps: float = 1e-5, elementwise_affine: bool = False):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        fp32 = x.float()
        normed = fp32 * torch.rsqrt(fp32.square().mean(dim=-1, keepdim=True) + self.eps)
        if self.weight is not None:
            normed = normed * self.weight.float()
        return normed.to(orig_dtype)


def parallel_associative_scan(
    decay: torch.Tensor,
    update: torch.Tensor,
    initial: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute inclusive linear recurrence ``h_t = decay_t * h_{t-1} + update_t`` in FP32.

    Uses a fused Triton FP32 scan on CUDA when available (exact same recurrence with
    O(1) activation memory per step), falling back to a non-inplace Hillis-Steele
    doubling scan in pure PyTorch on CPU/MPS.

    Args:
        decay: ``(B, T, H, D)`` or broadcastable ``(B, T, H, 1)``, in ``[0, 1]``.
        update: ``(B, T, H, D)``.
        initial: Optional ``(B, H, D)`` state before step 0.

    Returns:
        Inclusive states ``h`` of shape ``(B, T, H, D)`` in ``torch.float32``.
    """
    if _HAS_TRITON and update.is_cuda and update.size(-1) <= 1024:
        a = decay.float().transpose(1, 2).contiguous()
        b = update.float().transpose(1, 2).contiguous()
        init = None if initial is None else initial.float().contiguous()
        h = _TritonLinearScan.apply(a, b, init)
        return h.transpose(1, 2)

    a = decay.float()
    b = update.float()
    if initial is not None:
        init = initial.float()
        b0 = a[:, :1] * init.unsqueeze(1) + b[:, :1]
        if b.size(1) == 1:
            return b0
        b = torch.cat((b0, b[:, 1:]), dim=1)

    seq_len = b.size(1)
    if seq_len == 1:
        return b

    # Avoid mutating tensors in-place so autograd works reliably.
    offset = 1
    while offset < seq_len:
        a_prev = a[:, :-offset]
        b_prev = b[:, :-offset]
        a_curr = a[:, offset:]
        b_curr = b[:, offset:]

        a_new = a_curr * a_prev
        b_new = a_curr * b_prev + b_curr

        a = torch.cat((a[:, :offset], a_new), dim=1)
        b = torch.cat((b[:, :offset], b_new), dim=1)
        offset <<= 1
    return b


class CausalSplitProjection(nn.Module):
    """Strictly causal depthwise Conv1d followed by projection to (read_gate, write_gate, time_decay)."""

    def __init__(self, config, layer_id: int = 0):
        super().__init__()
        self.layer_id = int(layer_id)
        self.hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
        self.expansion = getattr(config, "expansion", 1)
        self.mixer_dim = getattr(config, "mixer_dim", None) or self.hidden_size * self.expansion
        self.num_attention_heads = (
            getattr(config, "num_attention_heads", None)
            or getattr(config, "num_groups", None)
            or getattr(config, "num_heads")
        )
        if self.mixer_dim % self.num_attention_heads != 0:
            raise ValueError(
                f"mixer_dim ({self.mixer_dim}) must be divisible by "
                f"num_attention_heads ({self.num_attention_heads})"
            )
        self.head_dim = self.mixer_dim // self.num_attention_heads

        # Use explicit local_kernel_size (e.g. 4); avoid accidentally using legacy kernel_size=129.
        self.local_kernel_size = getattr(config, "local_kernel_size", 4)
        if self.local_kernel_size < 1:
            raise ValueError(f"local_kernel_size must be >= 1, got {self.local_kernel_size}")

        self.num_slots = getattr(config, "num_slots", 1)
        if isinstance(self.num_slots, bool) or not isinstance(self.num_slots, int) or self.num_slots < 1:
            raise ValueError(f"num_slots must be a positive integer, got {self.num_slots!r}")

        self.gate_granularity = getattr(config, "gate_granularity", "head")
        if self.gate_granularity not in ("head", "element"):
            raise ValueError("gate_granularity must be 'head' or 'element'")
        if self.num_slots > 1 and self.gate_granularity != "head":
            raise ValueError("gate_granularity must be 'head' when num_slots > 1")
        self.gate_dim = (
            (self.num_attention_heads * self.num_slots)
            if self.gate_granularity == "head"
            else self.mixer_dim
        )

        raw_decay_lora_rank = getattr(config, "decay_lora_rank", 0)
        if (
            isinstance(raw_decay_lora_rank, bool)
            or not isinstance(raw_decay_lora_rank, int)
            or raw_decay_lora_rank < 0
        ):
            raise ValueError(
                f"decay_lora_rank must be a non-negative integer, got {raw_decay_lora_rank!r}"
            )
        self.decay_lora_rank = raw_decay_lora_rank if self.num_slots > 1 else 0
        self.use_write_strength = (
            bool(getattr(config, "use_write_strength", False)) and self.num_slots > 1
        )
        raw_use_slot_erase = getattr(config, "use_slot_erase", False)
        if not isinstance(raw_use_slot_erase, bool):
            raise ValueError(f"use_slot_erase must be a bool, got {raw_use_slot_erase!r}")
        if raw_use_slot_erase and (self.num_slots == 1 or not self.use_write_strength):
            raise ValueError(
                "use_slot_erase=True requires num_slots > 1 and use_write_strength=True"
            )
        self.use_slot_erase = raw_use_slot_erase

        raw_use_bandsplit_conv = getattr(config, "use_bandsplit_conv", False)
        if not isinstance(raw_use_bandsplit_conv, bool):
            raise ValueError(
                f"use_bandsplit_conv must be a bool, got {raw_use_bandsplit_conv!r}"
            )
        if raw_use_bandsplit_conv and (
            self.num_slots == 1
            or self.local_kernel_size < 2
            or self.num_attention_heads < 2
            or self.num_attention_heads % 2 != 0
        ):
            raise ValueError(
                "use_bandsplit_conv=True requires num_slots > 1, local_kernel_size >= 2, "
                "and an even num_attention_heads >= 2"
            )
        self.use_bandsplit_conv = raw_use_bandsplit_conv

        raw_use_kernel_slot_bias = getattr(config, "use_kernel_slot_bias", False)
        if not isinstance(raw_use_kernel_slot_bias, bool):
            raise ValueError(
                f"use_kernel_slot_bias must be a bool, got {raw_use_kernel_slot_bias!r}"
            )
        if raw_use_kernel_slot_bias and self.num_slots == 1:
            raise ValueError("use_kernel_slot_bias=True requires num_slots > 1")
        self.use_kernel_slot_bias = raw_use_kernel_slot_bias

        raw_use_ca_we = getattr(config, "use_content_aware_write_erase", False)
        if not isinstance(raw_use_ca_we, bool):
            raise ValueError(
                f"use_content_aware_write_erase must be a bool, got {raw_use_ca_we!r}"
            )
        if raw_use_ca_we and (self.num_slots == 1 or not self.use_write_strength):
            raise ValueError(
                "use_content_aware_write_erase=True requires num_slots > 1 and use_write_strength=True"
            )
        self.use_content_aware_write_erase = raw_use_ca_we

        raw_use_dk_se = getattr(config, "use_dual_key_softerase", False)
        if not isinstance(raw_use_dk_se, bool):
            raise ValueError(
                f"use_dual_key_softerase must be a bool, got {raw_use_dk_se!r}"
            )
        if raw_use_dk_se and (
            not self.use_content_aware_write_erase
            or not self.use_slot_erase
            or not self.use_write_strength
            or not self.use_bandsplit_conv
            or self.num_slots == 1
        ):
            raise ValueError(
                "use_dual_key_softerase=True requires use_content_aware_write_erase=True, "
                "use_slot_erase=True, use_write_strength=True, use_bandsplit_conv=True, and num_slots > 1"
            )
        self.use_dual_key_softerase = raw_use_dk_se
        self.zero_erase_layer = self.use_dual_key_softerase and (self.layer_id == 0)

        # Depthwise causal Conv1d (no symmetric padding; we left-pad explicitly).
        self.causalconv = nn.Conv1d(
            in_channels=self.hidden_size,
            out_channels=self.hidden_size,
            kernel_size=self.local_kernel_size,
            padding=0,
            groups=self.hidden_size,
            bias=False,
        )
        if self.num_slots == 1:
            with torch.no_grad():
                self.causalconv.weight.zero_()
                self.causalconv.weight[:, 0, -1] = 1.0
            self.read_conv = None
        else:
            with torch.no_grad():
                self.causalconv.weight.zero_()
                if self.local_kernel_size >= 2:
                    self.causalconv.weight[:, 0, -2] = 0.8
                    self.causalconv.weight[:, 0, -1] = 0.2
                else:
                    self.causalconv.weight[:, 0, -1] = 1.0
            self.read_conv = nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                kernel_size=self.local_kernel_size,
                padding=0,
                groups=self.hidden_size,
                bias=False,
            )
            with torch.no_grad():
                self.read_conv.weight.zero_()
                self.read_conv.weight[:, 0, -1] = 1.0

        if self.use_bandsplit_conv:
            self.causalconv_k2 = nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                kernel_size=2,
                padding=0,
                groups=self.hidden_size,
                bias=False,
            )
            self.read_conv_k2 = nn.Conv1d(
                in_channels=self.hidden_size,
                out_channels=self.hidden_size,
                kernel_size=2,
                padding=0,
                groups=self.hidden_size,
                bias=False,
            )
            with torch.no_grad():
                self.causalconv_k2.weight.copy_(self.causalconv.weight[:, :, -2:])
                self.read_conv_k2.weight.copy_(self.read_conv.weight[:, :, -2:])
        else:
            self.causalconv_k2 = None
            self.read_conv_k2 = None

        if self.use_kernel_slot_bias:
            self.r_bias = nn.Parameter(
                torch.zeros(1, 1, self.num_attention_heads, self.num_slots)
            )
            self.w_bias = nn.Parameter(
                torch.zeros(1, 1, self.num_attention_heads, self.num_slots)
            )
        else:
            self.register_parameter("r_bias", None)
            self.register_parameter("w_bias", None)

        if self.decay_lora_rank > 0:
            self.kernel_proj = nn.Linear(self.hidden_size, 2 * self.gate_dim, bias=False)
            self.decay_down = nn.Linear(self.hidden_size, self.decay_lora_rank, bias=False)
            self.decay_up = nn.Linear(self.decay_lora_rank, self.gate_dim, bias=False)
        else:
            self.kernel_proj = nn.Linear(self.hidden_size, 3 * self.gate_dim, bias=False)
            self.decay_down = None
            self.decay_up = None

        if self.use_write_strength:
            self.write_strength_proj = nn.Linear(
                self.hidden_size, self.num_attention_heads, bias=True
            )
            with torch.no_grad():
                nn.init.zeros_(self.write_strength_proj.weight)
                nn.init.zeros_(self.write_strength_proj.bias)
        else:
            self.write_strength_proj = None

        if self.use_slot_erase and (not self.zero_erase_layer):
            self.erase_proj = nn.Linear(
                self.hidden_size, self.num_attention_heads, bias=True
            )
            with torch.no_grad():
                nn.init.normal_(
                    self.erase_proj.weight,
                    mean=0.0,
                    std=0.05 / math.sqrt(self.hidden_size),
                )
                nn.init.constant_(self.erase_proj.bias, -0.1)
        else:
            self.erase_proj = None

        if self.use_dual_key_softerase:
            self.write_strength_key_proj = nn.Linear(
                self.hidden_size, self.num_attention_heads, bias=False
            )
            with torch.no_grad():
                nn.init.zeros_(self.write_strength_key_proj.weight)
            if self.zero_erase_layer:
                self.erase_key_proj = None
            else:
                self.erase_key_proj = nn.Linear(
                    self.hidden_size, self.num_attention_heads, bias=False
                )
                with torch.no_grad():
                    nn.init.zeros_(self.erase_key_proj.weight)
        else:
            self.write_strength_key_proj = None
            self.erase_key_proj = None

    def _prepare_conv_input(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Build strictly causal padded/cached Conv1d input ``(B, C, T + K - 1)`` and next cache."""
        x = hidden_states.transpose(1, 2)  # (B, C, T)
        k = self.local_kernel_size
        if k > 1:
            if past_key_value is None:
                conv_input = F.pad(x, (k - 1, 0))
            else:
                if past_key_value.shape != (x.size(0), self.hidden_size, k - 1):
                    raise ValueError(
                        f"Expected conv cache shape {(x.size(0), self.hidden_size, k - 1)}, "
                        f"got {tuple(past_key_value.shape)}"
                    )
                conv_input = torch.cat((past_key_value, x), dim=-1)
            next_past = conv_input[:, :, -(k - 1):]
        else:
            conv_input = x
            next_past = x[:, :, :0]

        return conv_input, next_past

    def _project(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
        use_cache: bool = False,
        return_aux: bool = False,
        skip_write_gate: bool = False,
        decay_pre_add: torch.Tensor | None = None,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        read_hidden = None
        wh_proj_k2 = None

        if self.num_slots == 1:
            conv_input, next_past = self._prepare_conv_input(
                hidden_states, past_key_value=past_key_value
            )
            conv_hidden = self.causalconv(conv_input).transpose(1, 2)
            projected = self.kernel_proj(conv_hidden)
            # All 3 gates have equal width (gate_dim), so chunk(3) is exact.
            read_gate, write_gate, time_decay = projected.chunk(3, dim=-1)
            write_hidden = conv_hidden
            wh_proj = conv_hidden
        else:
            use_fused_conv = (
                _HAS_TRITON
                and hidden_states.is_cuda
                and 1 <= self.local_kernel_size <= 8
                and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
                and (past_key_value is None or not past_key_value.requires_grad)
            )
            if self.use_bandsplit_conv:
                amp_dtype = _cuda_autocast_dtype() if hidden_states.is_cuda else None
                conv_out_dtype = amp_dtype if amp_dtype is not None else hidden_states.dtype
                if use_fused_conv:
                    wh_pair, rh_pair, next_past = _fused_quad_causal_conv1d(
                        hidden_states,
                        self.causalconv.weight,
                        self.read_conv.weight,
                        self.causalconv_k2.weight,
                        self.read_conv_k2.weight,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                        out_dtype=conv_out_dtype,
                    )
                else:
                    conv_input, next_past = self._prepare_conv_input(
                        hidden_states, past_key_value=past_key_value
                    )
                    conv_input_k2 = conv_input[:, :, (self.local_kernel_size - 2) :]
                    wh_pair = torch.stack(
                        (
                            self.causalconv(conv_input).transpose(1, 2),
                            self.causalconv_k2(conv_input_k2).transpose(1, 2),
                        ),
                        dim=0,
                    ).to(conv_out_dtype)
                    rh_pair = torch.stack(
                        (
                            self.read_conv(conv_input).transpose(1, 2),
                            self.read_conv_k2(conv_input_k2).transpose(1, 2),
                        ),
                        dim=0,
                    ).to(conv_out_dtype)

                read_hidden = rh_pair[0]
                wh_proj = wh_pair
                bt = batch_size * seq_len
                half_gate = self.gate_dim // 2
                rh_flat = rh_pair.view(2, bt, self.hidden_size)
                wh_flat = wh_pair.view(2, bt, self.hidden_size)

                w_read = (
                    self.kernel_proj.weight[: self.gate_dim]
                    .to(conv_out_dtype)
                    .view(2, half_gate, self.hidden_size)
                )
                read_gate = (
                    torch.bmm(rh_flat, w_read.transpose(1, 2))
                    .transpose(0, 1)
                    .reshape(batch_size, seq_len, self.gate_dim)
                )
                if self.decay_lora_rank > 0:
                    w_write = (
                        self.kernel_proj.weight[self.gate_dim :]
                        .to(conv_out_dtype)
                        .view(2, half_gate, self.hidden_size)
                    )
                    write_gate = (
                        torch.bmm(wh_flat, w_write.transpose(1, 2))
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.gate_dim)
                    )
                    decay_pre = self.decay_down(wh_pair)
                    if decay_pre_add is not None:
                        decay_pre = decay_pre + decay_pre_add.to(decay_pre.dtype).unsqueeze(0)
                    decay_h = torch.tanh(decay_pre).view(
                        2, bt, self.decay_lora_rank
                    )
                    w_du = (
                        self.decay_up.weight.to(decay_h.dtype).view(
                            2, half_gate, self.decay_lora_rank
                        )
                    )
                    time_decay = (
                        torch.bmm(decay_h, w_du.transpose(1, 2))
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.gate_dim)
                    )
                else:
                    w_write = (
                        self.kernel_proj.weight[self.gate_dim : 2 * self.gate_dim]
                        .to(conv_out_dtype)
                        .view(2, half_gate, self.hidden_size)
                    )
                    w_decay = (
                        self.kernel_proj.weight[2 * self.gate_dim :]
                        .to(conv_out_dtype)
                        .view(2, half_gate, self.hidden_size)
                    )
                    write_gate = (
                        torch.bmm(wh_flat, w_write.transpose(1, 2))
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.gate_dim)
                    )
                    time_decay = (
                        torch.bmm(wh_flat, w_decay.transpose(1, 2))
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.gate_dim)
                    )
            else:
                if use_fused_conv:
                    write_hidden, read_hidden, next_past = _fused_dual_causal_conv1d(
                        hidden_states,
                        self.causalconv.weight,
                        self.read_conv.weight,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                    )
                else:
                    conv_input, next_past = self._prepare_conv_input(
                        hidden_states, past_key_value=past_key_value
                    )
                    write_hidden = self.causalconv(conv_input).transpose(1, 2)
                    read_hidden = self.read_conv(conv_input).transpose(1, 2)
                wh_proj = write_hidden
                if self.use_slot_erase and write_hidden.is_cuda:
                    amp_dtype = _cuda_autocast_dtype()
                    if amp_dtype is not None and write_hidden.dtype != amp_dtype:
                        wh_proj = write_hidden.to(amp_dtype)
                w_read = self.kernel_proj.weight[: self.gate_dim]
                if self.decay_lora_rank > 0:
                    w_write = self.kernel_proj.weight[self.gate_dim :]
                    read_gate = F.linear(read_hidden, w_read)
                    write_gate = F.linear(wh_proj, w_write)
                    time_decay = self.decay_up(torch.tanh(self.decay_down(wh_proj)))
                else:
                    w_write_decay = self.kernel_proj.weight[self.gate_dim :]
                    read_gate = F.linear(read_hidden, w_read)
                    write_gate, time_decay = F.linear(wh_proj, w_write_decay).chunk(2, dim=-1)

        gate_last = self.num_slots if self.gate_granularity == "head" else self.head_dim
        read_gate = read_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        write_logits = write_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        time_decay = time_decay.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)

        if self.r_bias is not None and not skip_write_gate:
            read_gate = read_gate + self.r_bias.to(read_gate.dtype)
            write_logits = write_logits + self.w_bias.to(write_logits.dtype)

        beta_logits = None
        if self.use_write_strength:
            if self.use_dual_key_softerase:
                half_heads = self.num_attention_heads // 2
                w_bk = (
                    self.write_strength_key_proj.weight.to(wh_proj.dtype).view(
                        2, half_heads, self.hidden_size
                    )
                )
                beta_key = (
                    torch.bmm(
                        wh_proj.view(2, batch_size * seq_len, self.hidden_size),
                        w_bk.transpose(1, 2),
                    )
                    .transpose(0, 1)
                    .reshape(batch_size, seq_len, self.num_attention_heads)
                )
                beta_logits = self.write_strength_proj(hidden_states) + beta_key
            elif self.use_content_aware_write_erase:
                beta_logits = self.write_strength_proj(hidden_states)
            elif self.use_bandsplit_conv:
                half_heads = self.num_attention_heads // 2
                w_b = (
                    self.write_strength_proj.weight.to(wh_proj.dtype).view(
                        2, half_heads, self.hidden_size
                    )
                )
                beta_logits = (
                    torch.bmm(
                        wh_proj.view(2, batch_size * seq_len, self.hidden_size),
                        w_b.transpose(1, 2),
                    )
                    .transpose(0, 1)
                    .reshape(batch_size, seq_len, self.num_attention_heads)
                    + self.write_strength_proj.bias.to(wh_proj.dtype)
                )
            else:
                beta_logits = self.write_strength_proj(wh_proj)
            if skip_write_gate:
                write_gate = None
            else:
                if return_aux and self.use_slot_erase and not write_logits.is_contiguous():
                    write_logits = write_logits.contiguous()
                write_gate = _fused_centered_l2_beta(write_logits, beta_logits)
        else:
            write_gate = write_logits

        if return_aux:
            if self.erase_proj is not None:
                if self.use_dual_key_softerase:
                    half_heads = self.num_attention_heads // 2
                    w_ek = (
                        self.erase_key_proj.weight.to(wh_proj.dtype).view(
                            2, half_heads, self.hidden_size
                        )
                    )
                    erase_key = (
                        torch.bmm(
                            wh_proj.view(2, batch_size * seq_len, self.hidden_size),
                            w_ek.transpose(1, 2),
                        )
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.num_attention_heads)
                    )
                    erase_logits = self.erase_proj(hidden_states) + erase_key
                elif self.use_content_aware_write_erase:
                    erase_logits = self.erase_proj(hidden_states)
                elif self.use_bandsplit_conv:
                    half_heads = self.num_attention_heads // 2
                    w_e = (
                        self.erase_proj.weight.to(wh_proj.dtype).view(
                            2, half_heads, self.hidden_size
                        )
                    )
                    erase_logits = (
                        torch.bmm(
                            wh_proj.view(2, batch_size * seq_len, self.hidden_size),
                            w_e.transpose(1, 2),
                        )
                        .transpose(0, 1)
                        .reshape(batch_size, seq_len, self.num_attention_heads)
                        + self.erase_proj.bias.to(wh_proj.dtype)
                    )
                else:
                    erase_logits = self.erase_proj(wh_proj)
            else:
                erase_logits = None
            return (
                read_gate,
                write_gate,
                time_decay,
                (next_past if use_cache else None),
                write_logits,
                erase_logits,
                beta_logits,
                read_hidden,
            )

        outputs = (read_gate, write_gate, time_decay)
        if use_cache:
            return outputs, next_past
        return outputs

    def _project_band_fast(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
        use_cache: bool = False,
        dc_proj_short: nn.Linear | None = None,
        decay_pre_add: torch.Tensor | None = None,
    ):
        """Zero-transpose native band-split projection path for Iris-1C-v5..v8."""
        amp_dtype = _cuda_autocast_dtype() if hidden_states.is_cuda else None
        conv_out_dtype = amp_dtype if amp_dtype is not None else hidden_states.dtype

        wh_pair, rh_pair, next_past = _fused_quad_causal_conv1d(
            hidden_states,
            self.causalconv.weight,
            self.read_conv.weight,
            self.causalconv_k2.weight,
            self.read_conv_k2.weight,
            past_key_value=past_key_value,
            use_cache=use_cache,
            out_dtype=conv_out_dtype,
        )

        w_read = self.kernel_proj.weight[: self.gate_dim]
        w_write = self.kernel_proj.weight[self.gate_dim :]
        w_dc = dc_proj_short.weight if dc_proj_short is not None else None
        b_dc = dc_proj_short.bias if dc_proj_short is not None else None

        if self.use_dual_key_softerase:
            w_beta = self.write_strength_key_proj.weight
            w_erase = None if self.zero_erase_layer else self.erase_key_proj.weight
        else:
            w_beta = None if self.use_content_aware_write_erase else self.write_strength_proj.weight
            w_erase = None if self.use_content_aware_write_erase else self.erase_proj.weight
        rg0, rg1, gamma_logits = _FusedBandsplitRHProj.apply(rh_pair, w_read, w_dc, b_dc)
        wh_packed, td_band = _FusedBandsplitWHProj.apply(
            wh_pair,
            w_write,
            self.decay_down.weight,
            self.decay_up.weight,
            w_beta,
            w_erase,
            decay_pre_add,
        )
        return (
            rg0,
            rg1,
            wh_packed,
            td_band,
            gamma_logits,
            (next_past if use_cache else None),
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        return self._project(
            hidden_states,
            past_key_value=past_key_value,
            use_cache=use_cache,
            return_aux=False,
        )


class Mixer(nn.Module):
    """Causal kernel mixer with FP32 gated linear recurrence and per-head RMSNorm."""

    def __init__(self, config, layer_id: int = 0):
        super().__init__()
        if isinstance(layer_id, bool) or not isinstance(layer_id, int) or layer_id < 0:
            raise ValueError(f"layer_id must be a non-negative integer, got {layer_id!r}")
        self.layer_id = layer_id
        self.hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
        self.expansion = getattr(config, "expansion", 1)
        self.mixer_dim = getattr(config, "mixer_dim", None) or self.hidden_size * self.expansion
        self.num_attention_heads = (
            getattr(config, "num_attention_heads", None)
            or getattr(config, "num_groups", None)
            or getattr(config, "num_heads")
        )
        self.head_dim = self.mixer_dim // self.num_attention_heads
        self.num_slots = getattr(config, "num_slots", 1)
        if isinstance(self.num_slots, bool) or not isinstance(self.num_slots, int) or self.num_slots < 1:
            raise ValueError(f"num_slots must be a positive integer, got {self.num_slots!r}")
        self.eps = getattr(config, "layer_norm_epsilon", 1e-5)

        self.readout_mode = getattr(config, "readout_mode", "read_before_write")
        if self.readout_mode not in ("read_before_write", "read_after_write"):
            raise ValueError("readout_mode must be 'read_before_write' or 'read_after_write'")
        self.use_retention_prior = getattr(config, "use_retention_prior", True)
        self.retention_prior_mode = getattr(config, "retention_prior_mode", "uniform")
        if self.retention_prior_mode not in ("uniform", "head_stratified"):
            raise ValueError("retention_prior_mode must be 'uniform' or 'head_stratified'")

        self.use_h47_antijensen_decay = getattr(config, "use_h47_antijensen_decay", False)
        if not isinstance(self.use_h47_antijensen_decay, bool):
            raise ValueError(
                f"use_h47_antijensen_decay must be a bool, got {self.use_h47_antijensen_decay!r}"
            )
        if self.use_h47_antijensen_decay and (
            (not self.use_retention_prior)
            or self.retention_prior_mode != "head_stratified"
            or self.num_slots <= 1
            or self.num_attention_heads < 2
            or (self.num_attention_heads % 2 != 0)
            or (not getattr(config, "use_h47_sparse_coupled_erase", False))
        ):
            raise ValueError(
                "use_h47_antijensen_decay=True requires use_retention_prior=True, "
                "retention_prior_mode='head_stratified', num_slots > 1, even num_attention_heads >= 2, "
                "and use_h47_sparse_coupled_erase=True"
            )

        self.causal_split_projection = CausalSplitProjection(config, layer_id=layer_id)
        self.ctx_proj = nn.Linear(self.hidden_size, self.mixer_dim, bias=False)

        # Multi-scale retention prior:
        #   - 1-slot: tau spans 1 .. 128 tokens across heads, shape (1, 1, H, 1).
        #   - multi-slot uniform: tau spans 1 .. 512 tokens across slots per head, shape (1, 1, H, M).
        #   - multi-slot head_stratified: per-head narrow geometric bands spanning 1 .. 2048 tokens
        #     (or 1 .. 10000 with indestructible H4..H7 floor when use_h47_antijensen_decay=True).
        if self.use_retention_prior:
            if self.num_slots == 1:
                if self.num_attention_heads == 1:
                    scale = torch.zeros(1, dtype=torch.float64)
                else:
                    scale = torch.linspace(0, 1, self.num_attention_heads, dtype=torch.float64)
                tau = 128.0 ** scale
                prior = torch.logit(torch.exp(-1.0 / tau)).float()
                self.retention_prior = nn.Parameter(prior.view(1, 1, self.num_attention_heads, 1))
                self.register_buffer("h47_prior_floor", None)
            elif self.retention_prior_mode == "uniform":
                scale = torch.linspace(0, 1, self.num_slots, dtype=torch.float64)
                tau = 512.0 ** scale
                prior = torch.logit(torch.exp(-1.0 / tau)).float()
                self.retention_prior = nn.Parameter(
                    prior.view(1, 1, 1, self.num_slots)
                    .expand(1, 1, self.num_attention_heads, self.num_slots)
                    .clone()
                )
                self.register_buffer("h47_prior_floor", None)
            else:
                if self.num_attention_heads == 8:
                    if self.use_h47_antijensen_decay:
                        bands = [
                            (1.0, 3.5),
                            (3.5, 14.0),
                            (14.0, 56.0),
                            (56.0, 180.0),
                            (250.0, 750.0),
                            (600.0, 1800.0),
                            (1500.0, 4500.0),
                            (3500.0, 10000.0),
                        ]
                    else:
                        bands = [
                            (1.0, 3.5),
                            (3.5, 14.0),
                            (14.0, 56.0),
                            (56.0, 180.0),
                            (150.0, 420.0),
                            (280.0, 720.0),
                            (500.0, 1200.0),
                            (850.0, 2048.0),
                        ]
                elif self.num_attention_heads == 1:
                    bands = [(1.0, 2048.0)]
                else:
                    max_tau = 10000.0 if self.use_h47_antijensen_decay else 2048.0
                    total_log = math.log(max_tau)
                    log_span = total_log * min(0.75, 1.5 / self.num_attention_heads)
                    span_ratio = math.exp(log_span)
                    bands = []
                    for h in range(self.num_attention_heads):
                        lo = (
                            1.0
                            if h == 0
                            else math.exp(h * (total_log - log_span) / (self.num_attention_heads - 1))
                        )
                        hi = max_tau if h == self.num_attention_heads - 1 else lo * span_ratio
                        bands.append((lo, hi))
                prior = torch.empty(
                    (1, 1, self.num_attention_heads, self.num_slots), dtype=torch.float32
                )
                for h, (lo, hi) in enumerate(bands):
                    taus = torch.exp(
                        torch.linspace(
                            math.log(lo), math.log(hi), self.num_slots, dtype=torch.float64
                        )
                    )
                    prior[0, 0, h] = torch.logit(torch.exp(-1.0 / taus)).float()
                self.retention_prior = nn.Parameter(prior)
                if self.use_h47_antijensen_decay:
                    self.register_buffer(
                        "h47_prior_floor", prior[:, :, self.num_attention_heads // 2 :, :].clone()
                    )
                else:
                    self.register_buffer("h47_prior_floor", None)
        else:
            self.register_parameter("retention_prior", None)
            self.register_buffer("h47_prior_floor", None)

        # Strictly per-token, per-head RMSNorm over head_dim (D); replaces nn.GroupNorm
        # to avoid normalizing across the sequence dimension T (which leaks future tokens).
        if self.num_slots == 1:
            self.group_norm = RMSNorm(self.head_dim, eps=self.eps, elementwise_affine=False)
        else:
            raw_state_norm_eps = getattr(config, "state_norm_eps", 0.25)
            if (
                isinstance(raw_state_norm_eps, bool)
                or not isinstance(raw_state_norm_eps, (int, float))
                or not math.isfinite(raw_state_norm_eps)
                or raw_state_norm_eps <= 0
            ):
                raise ValueError(
                    f"state_norm_eps must be a positive finite number, got {raw_state_norm_eps!r}"
                )
            self.state_norm_eps = float(raw_state_norm_eps)
            self.group_norm = RMSNorm(
                self.head_dim, eps=self.state_norm_eps, elementwise_affine=True
            )

        # Per-channel low-rank output gate (multi-slot only).
        raw_out_gate_rank = getattr(config, "out_gate_rank", 0)
        if (
            isinstance(raw_out_gate_rank, bool)
            or not isinstance(raw_out_gate_rank, int)
            or raw_out_gate_rank < 0
        ):
            raise ValueError(
                f"out_gate_rank must be a non-negative integer, got {raw_out_gate_rank!r}"
            )
        self.out_gate_rank = raw_out_gate_rank if self.num_slots > 1 else 0
        if self.out_gate_rank > 0:
            self.out_gate_down = nn.Linear(self.hidden_size, self.out_gate_rank, bias=False)
            self.out_gate_up = nn.Linear(self.out_gate_rank, self.mixer_dim, bias=True)
        else:
            self.out_gate_down = None
            self.out_gate_up = None

        # Cross-layer value_first residual blended into memory write value on layers >= 1.
        self.use_value_residual = (
            bool(getattr(config, "use_value_residual", False)) and self.num_slots > 1
        )
        raw_value_gate_rank = getattr(config, "value_gate_rank", 32)
        if (
            isinstance(raw_value_gate_rank, bool)
            or not isinstance(raw_value_gate_rank, int)
            or raw_value_gate_rank < (1 if self.use_value_residual else 0)
        ):
            raise ValueError(
                f"value_gate_rank must be a "
                f"{'positive' if self.use_value_residual else 'non-negative'} integer, "
                f"got {raw_value_gate_rank!r}"
            )
        self.value_gate_rank = raw_value_gate_rank
        if self.use_value_residual and self.layer_id > 0:
            self.value_gate_down = nn.Linear(self.hidden_size, self.value_gate_rank, bias=False)
            self.value_gate_up = nn.Linear(self.value_gate_rank, self.mixer_dim, bias=True)
        else:
            self.value_gate_down = None
            self.value_gate_up = None

        # Split content and history output projections (per-head gating happens BEFORE mixing).
        self.out_proj = nn.Linear(self.mixer_dim, self.hidden_size, bias=False)
        self.history_proj = nn.Linear(self.mixer_dim, self.hidden_size, bias=False)

        # Iris-1C-v6 opt-in decoupled residual stream scales (default False -> None for v3/v4/v5 compatibility).
        raw_use_decoupled_res = getattr(config, "use_decoupled_residual_stream", False)
        if not isinstance(raw_use_decoupled_res, bool):
            raise ValueError(
                f"use_decoupled_residual_stream must be a bool, got {raw_use_decoupled_res!r}"
            )
        self.use_decoupled_residual_stream = raw_use_decoupled_res
        if self.use_decoupled_residual_stream:
            self.res_hist_scale = nn.Parameter(torch.ones(1))
            self.res_out_scale = nn.Parameter(torch.ones(1))
        else:
            self.register_parameter("res_hist_scale", None)
            self.register_parameter("res_out_scale", None)

        # Iris-1C-v5 opt-in pure-Iris enhancements (all default False for v3/v4 compatibility).
        raw_use_h47_coupled = getattr(config, "use_h47_sparse_coupled_erase", False)
        if not isinstance(raw_use_h47_coupled, bool):
            raise ValueError(
                f"use_h47_sparse_coupled_erase must be a bool, got {raw_use_h47_coupled!r}"
            )
        if raw_use_h47_coupled and (
            not self.causal_split_projection.use_slot_erase
            or self.num_slots == 1
            or not self.causal_split_projection.use_write_strength
            or self.num_attention_heads < 2
            or self.num_attention_heads % 2 != 0
        ):
            raise ValueError(
                "use_h47_sparse_coupled_erase=True requires use_slot_erase=True, num_slots > 1, "
                "use_write_strength=True, and an even num_attention_heads >= 2"
            )
        self.use_h47_sparse_coupled_erase = raw_use_h47_coupled
        if self.use_h47_sparse_coupled_erase and (not self.causal_split_projection.zero_erase_layer):
            self.replenish_scale_h47 = nn.Parameter(
                torch.full((1, 1, self.num_attention_heads // 2, 1), -1.0)
            )
        else:
            self.register_parameter("replenish_scale_h47", None)

        raw_use_short_dc_scan = getattr(config, "use_short_dc_scan", False)
        if not isinstance(raw_use_short_dc_scan, bool):
            raise ValueError(
                f"use_short_dc_scan must be a bool, got {raw_use_short_dc_scan!r}"
            )
        if raw_use_short_dc_scan and (
            self.num_slots == 1
            or not self.causal_split_projection.use_write_strength
            or self.num_attention_heads < 2
            or self.num_attention_heads % 2 != 0
        ):
            raise ValueError(
                "use_short_dc_scan=True requires num_slots > 1, use_write_strength=True, "
                "and an even num_attention_heads >= 2"
            )
        self.use_short_dc_scan = raw_use_short_dc_scan
        if self.use_short_dc_scan:
            self.dc_proj_short = nn.Linear(
                self.hidden_size, self.num_attention_heads // 2, bias=True
            )
            with torch.no_grad():
                nn.init.zeros_(self.dc_proj_short.weight)
                nn.init.zeros_(self.dc_proj_short.bias)
        else:
            self.dc_proj_short = None

        raw_use_state_aware_og = getattr(config, "use_state_aware_out_gate", False)
        if not isinstance(raw_use_state_aware_og, bool):
            raise ValueError(
                f"use_state_aware_out_gate must be a bool, got {raw_use_state_aware_og!r}"
            )
        if raw_use_state_aware_og and (
            self.num_slots == 1
            or self.out_gate_rank == 0
            or self.out_gate_rank % self.num_attention_heads != 0
        ):
            raise ValueError(
                "use_state_aware_out_gate=True requires num_slots > 1, out_gate_rank > 0, "
                "and out_gate_rank divisible by num_attention_heads"
            )
        self.use_state_aware_out_gate = raw_use_state_aware_og
        if self.use_state_aware_out_gate:
            self.state_energy_proj = nn.Linear(
                self.num_attention_heads, self.out_gate_rank, bias=False
            )
            with torch.no_grad():
                nn.init.zeros_(self.state_energy_proj.weight)
            self.state_gate_w = nn.Parameter(
                torch.zeros(
                    self.num_attention_heads,
                    self.head_dim,
                    self.out_gate_rank // self.num_attention_heads,
                )
            )
        else:
            self.state_energy_proj = None
            self.register_parameter("state_gate_w", None)

        # Iris-1C-v7 opt-in state-coordinated content norm & gate (default False for v3..v6 compatibility).
        raw_use_coord_cg = getattr(config, "use_coord_content_gate", False)
        if not isinstance(raw_use_coord_cg, bool):
            raise ValueError(
                f"use_coord_content_gate must be a bool, got {raw_use_coord_cg!r}"
            )
        raw_cg_mode = getattr(config, "coord_content_gate_mode", "head")
        if raw_cg_mode not in ("head", "channel"):
            raise ValueError(
                f"coord_content_gate_mode must be 'head' or 'channel', got {raw_cg_mode!r}"
            )
        if raw_use_coord_cg and (
            not self.use_state_aware_out_gate
            or self.num_slots == 1
            or self.out_gate_rank == 0
        ):
            raise ValueError(
                "use_coord_content_gate=True requires use_state_aware_out_gate=True, "
                "num_slots > 1, and out_gate_rank > 0"
            )
        self.use_coord_content_gate = raw_use_coord_cg
        self.coord_content_gate_mode = raw_cg_mode
        if self.use_coord_content_gate:
            self.content_norm_weight = nn.Parameter(torch.ones(self.head_dim))
            cg_out_dim = (
                self.num_attention_heads if self.coord_content_gate_mode == "head" else self.mixer_dim
            )
            self.content_gate_up = nn.Linear(self.out_gate_rank, cg_out_dim, bias=True)
            with torch.no_grad():
                nn.init.orthogonal_(self.content_gate_up.weight, gain=0.1)
                nn.init.constant_(self.content_gate_up.bias, 0.5)
        else:
            self.register_parameter("content_norm_weight", None)
            self.content_gate_up = None

        # Iris-1C-v8 & v9 opt-in pure-Iris enhancements (all default False for backward compatibility).
        for flag_name in (
            "use_h47_steep_shifted_erase",
            "use_agree_sym_skips",
            "use_cross_layer_control_bus",
            "use_ec_cumulative_bus",
            "use_leaky_silu_slot",
            "use_prev_og_to_decay_vg",
            "use_h47_leaky_silu_slot",
            "use_normed_dynamic_ec_bus",
        ):
            val = getattr(config, flag_name, False)
            if not isinstance(val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {val!r}")

        self.use_h47_steep_shifted_erase = getattr(config, "use_h47_steep_shifted_erase", False)
        self.use_agree_sym_skips = getattr(config, "use_agree_sym_skips", False)
        self.use_cross_layer_control_bus = getattr(config, "use_cross_layer_control_bus", False)
        self.use_ec_cumulative_bus = getattr(config, "use_ec_cumulative_bus", False)
        self.use_leaky_silu_slot = getattr(config, "use_leaky_silu_slot", False)
        self.use_prev_og_to_decay_vg = getattr(config, "use_prev_og_to_decay_vg", False)
        self.use_h47_leaky_silu_slot = getattr(config, "use_h47_leaky_silu_slot", False)
        self.use_normed_dynamic_ec_bus = getattr(config, "use_normed_dynamic_ec_bus", False)

        if self.use_h47_steep_shifted_erase and (
            not self.causal_split_projection.use_dual_key_softerase
            or not self.use_h47_sparse_coupled_erase
        ):
            raise ValueError(
                "use_h47_steep_shifted_erase=True requires use_dual_key_softerase=True "
                "and use_h47_sparse_coupled_erase=True"
            )
        if self.use_leaky_silu_slot and (
            not self.use_h47_sparse_coupled_erase or self.num_slots == 1
        ):
            raise ValueError(
                "use_leaky_silu_slot=True requires use_h47_sparse_coupled_erase=True and num_slots > 1"
            )
        if self.use_agree_sym_skips and (
            not self.use_coord_content_gate
            or self.coord_content_gate_mode != "head"
            or not self.use_state_aware_out_gate
            or self.num_slots == 1
            or self.out_gate_rank == 0
        ):
            raise ValueError(
                "use_agree_sym_skips=True requires use_coord_content_gate=True "
                "(coord_content_gate_mode='head'), use_state_aware_out_gate=True, "
                "num_slots > 1, and out_gate_rank > 0"
            )
        if self.use_cross_layer_control_bus and (
            not self.use_agree_sym_skips
            or not self.causal_split_projection.use_bandsplit_conv
            or self.causal_split_projection.decay_lora_rank == 0
            or not self.use_value_residual
            or not self.causal_split_projection.use_dual_key_softerase
        ):
            raise ValueError(
                "use_cross_layer_control_bus=True requires use_agree_sym_skips=True, "
                "use_bandsplit_conv=True, decay_lora_rank > 0, use_value_residual=True, "
                "and use_dual_key_softerase=True"
            )
        if self.use_ec_cumulative_bus and (not self.use_cross_layer_control_bus):
            raise ValueError("use_ec_cumulative_bus=True requires use_cross_layer_control_bus=True")
        if self.use_normed_dynamic_ec_bus and (
            not self.use_ec_cumulative_bus or not self.use_cross_layer_control_bus
        ):
            raise ValueError(
                "use_normed_dynamic_ec_bus=True requires use_ec_cumulative_bus=True "
                "and use_cross_layer_control_bus=True"
            )
        if self.use_prev_og_to_decay_vg and (not self.use_cross_layer_control_bus):
            raise ValueError(
                "use_prev_og_to_decay_vg=True requires use_cross_layer_control_bus=True"
            )
        if self.use_h47_leaky_silu_slot and (
            not self.use_h47_sparse_coupled_erase
            or self.num_slots == 1
            or self.use_leaky_silu_slot
        ):
            raise ValueError(
                "use_h47_leaky_silu_slot=True requires use_h47_sparse_coupled_erase=True, "
                "num_slots > 1, and use_leaky_silu_slot=False"
            )

        H = self.num_attention_heads
        if self.use_agree_sym_skips:
            self.agree_energy_proj = nn.Linear(H, self.out_gate_rank, bias=False)
            self.cg_direct_skip = nn.Linear(2 * H, H, bias=False)
            self.og_direct_skip = nn.Linear(2 * H, H, bias=False)
            with torch.no_grad():
                nn.init.zeros_(self.agree_energy_proj.weight)
                nn.init.zeros_(self.cg_direct_skip.weight)
                nn.init.zeros_(self.og_direct_skip.weight)
        else:
            self.agree_energy_proj = None
            self.cg_direct_skip = None
            self.og_direct_skip = None

        if self.use_normed_dynamic_ec_bus and self.layer_id < (config.num_hidden_layers - 1):
            self.ec_bus_ln = nn.LayerNorm(2 * H, eps=1e-5)
        else:
            self.ec_bus_ln = None

        if self.use_cross_layer_control_bus and self.layer_id > 0:
            ec_in_dim = (4 * H) if self.use_ec_cumulative_bus else (2 * H)
            if self.use_ec_cumulative_bus and self.layer_id >= 2:
                self.ec_bus_alpha = nn.Parameter(torch.zeros(2 * H))
                if self.use_normed_dynamic_ec_bus:
                    self.ec_alpha_proj = nn.Linear(2 * H, 2 * H, bias=False)
                else:
                    self.ec_alpha_proj = None
            else:
                self.register_parameter("ec_bus_alpha", None)
                self.ec_alpha_proj = None
            self.prev_ec_beta_proj = nn.Linear(ec_in_dim, H, bias=False)
            self.prev_ec_erase_proj = nn.Linear(ec_in_dim, H, bias=False)
            self.prev_ec_og_proj = nn.Linear(ec_in_dim, self.out_gate_rank, bias=False)
            self.prev_ec_decay_proj = nn.Linear(
                ec_in_dim, self.causal_split_projection.decay_lora_rank, bias=False
            )
            self.prev_ec_vg_proj = nn.Linear(ec_in_dim, self.value_gate_rank, bias=False)
            self.prev_ec_og_skip = nn.Linear(ec_in_dim, H, bias=False)
            self.prev_ec_cg_skip = nn.Linear(ec_in_dim, H, bias=False)
            self.prev_og_highway_proj = nn.Linear(self.out_gate_rank, self.out_gate_rank, bias=False)
            self.prev_og_beta_proj = nn.Linear(self.out_gate_rank, H, bias=False)
            self.prev_og_erase_proj = nn.Linear(self.out_gate_rank, H, bias=False)
            if self.use_prev_og_to_decay_vg:
                self.prev_og_decay_proj = nn.Linear(
                    self.out_gate_rank, self.causal_split_projection.decay_lora_rank, bias=False
                )
                self.prev_og_vg_proj = nn.Linear(
                    self.out_gate_rank, self.value_gate_rank, bias=False
                )
            else:
                self.prev_og_decay_proj = None
                self.prev_og_vg_proj = None
            with torch.no_grad():
                for mod in (
                    self.prev_ec_beta_proj,
                    self.prev_ec_erase_proj,
                    self.prev_ec_og_proj,
                    self.prev_ec_decay_proj,
                    self.prev_ec_vg_proj,
                    self.prev_ec_og_skip,
                    self.prev_ec_cg_skip,
                    self.prev_og_highway_proj,
                    self.prev_og_beta_proj,
                    self.prev_og_erase_proj,
                    self.prev_og_decay_proj,
                    self.prev_og_vg_proj,
                    self.ec_alpha_proj,
                ):
                    if mod is not None:
                        nn.init.zeros_(mod.weight)
        else:
            self.register_parameter("ec_bus_alpha", None)
            self.ec_alpha_proj = None
            self.prev_ec_beta_proj = None
            self.prev_ec_erase_proj = None
            self.prev_ec_og_proj = None
            self.prev_ec_decay_proj = None
            self.prev_ec_vg_proj = None
            self.prev_ec_og_skip = None
            self.prev_ec_cg_skip = None
            self.prev_og_highway_proj = None
            self.prev_og_beta_proj = None
            self.prev_og_erase_proj = None
            self.prev_og_decay_proj = None
            self.prev_og_vg_proj = None

    def _combine_history_out(
        self, hist_out: torch.Tensor, ctx_out: torch.Tensor
    ) -> torch.Tensor:
        if self.res_hist_scale is not None:
            hist_out = self.res_hist_scale.to(hist_out.dtype) * hist_out
        if self.res_out_scale is not None:
            ctx_out = self.res_out_scale.to(ctx_out.dtype) * ctx_out
        return hist_out + ctx_out

    def _v8_state_aware_readout(
        self,
        u: torch.Tensor,
        ctx: torch.Tensor,
        norm_states: torch.Tensor,
        e_hit: torch.Tensor,
        og_u: torch.Tensor,
        ec_in: torch.Tensor | None,
        prev_og_in: torch.Tensor | None,
        ec_og_add: torch.Tensor | None = None,
        ec_oc_skip: torch.Tensor | None = None,
        og_hw: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        st_feat = _fused_grouped_head_proj(norm_states, self.state_gate_w)
        norm_ctx, c_hc = _fused_content_norm_agree(
            ctx, norm_states, self.content_norm_weight, self.group_norm.eps
        )
        ec_cat = torch.cat((e_hit.to(c_hc.dtype), c_hc), dim=-1)
        can_fuse_cur = (
            _HAS_TRITON
            and ec_cat.is_cuda
            and _linear_is_plain_no_bias(self.state_energy_proj)
            and _linear_is_plain_no_bias(self.agree_energy_proj)
            and _linear_is_plain_no_bias(self.og_direct_skip)
            and _linear_is_plain_no_bias(self.cg_direct_skip)
            and _linear_has_no_hooks(self.out_gate_up)
            and _linear_has_no_hooks(self.content_gate_up)
        )
        if can_fuse_cur:
            cur_ec_og, cur_oc_skip = _FusedCurEcProj.apply(
                ec_cat,
                self.state_energy_proj.weight,
                self.agree_energy_proj.weight,
                self.og_direct_skip.weight,
                self.cg_direct_skip.weight,
            )
            if ec_og_add is None and ec_in is not None:
                ec_og_add = self.prev_ec_og_proj(ec_in)
            if og_hw is None and prev_og_in is not None:
                og_hw = self.prev_og_highway_proj(prev_og_in)
            og_mid = _fused_add_v8_silu(og_u, st_feat, cur_ec_og, ec_og_add, og_hw)
            og_logits, cg_up = _FusedOgCgUpProj.apply(
                og_mid,
                self.out_gate_up.weight,
                self.out_gate_up.bias,
                self.content_gate_up.weight,
                self.content_gate_up.bias,
            )
            if ec_oc_skip is None and ec_in is not None:
                ec_oc_skip = torch.cat(
                    (self.prev_ec_og_skip(ec_in), self.prev_ec_cg_skip(ec_in)), dim=-1
                )
            og_s, cg_logits = _fused_skip_combine(cg_up, cur_oc_skip, ec_oc_skip)
        else:
            og_pre = og_u + self.state_energy_proj(e_hit) + st_feat + self.agree_energy_proj(c_hc)
            if ec_og_add is not None:
                og_pre = og_pre + ec_og_add
            elif ec_in is not None:
                og_pre = og_pre + self.prev_ec_og_proj(ec_in)
            if og_hw is not None:
                og_pre = og_pre + og_hw
            elif prev_og_in is not None:
                og_pre = og_pre + self.prev_og_highway_proj(prev_og_in)
            og_mid = F.silu(og_pre)
            og_logits = self.out_gate_up(og_mid)
            cg_logits = self.content_gate_up(og_mid)
            og_s = self.og_direct_skip(ec_cat)
            cg_s = self.cg_direct_skip(ec_cat)
            if ec_oc_skip is not None:
                H = self.num_attention_heads
                og_s = og_s + ec_oc_skip[..., :H]
                cg_s = cg_s + ec_oc_skip[..., H:]
            elif ec_in is not None:
                og_s = og_s + self.prev_ec_og_skip(ec_in)
                cg_s = cg_s + self.prev_ec_cg_skip(ec_in)
            cg_logits = cg_logits + cg_s
        mixed = _fused_history_out_proj_v8(
            og_logits,
            og_s,
            norm_states,
            norm_ctx,
            cg_logits,
            self.history_proj,
            self.out_proj,
            self.res_hist_scale,
            self.res_out_scale,
        )
        return mixed, ec_cat, og_mid

    @staticmethod
    def _pack_forward_return(
        mixed: torch.Tensor,
        cache,
        next_value_first: torch.Tensor | None,
        bus_state,
        use_cache: bool,
        return_value_first: bool,
        return_bus_state: bool,
        ctx_cur: torch.Tensor | None = None,
        return_ctx: bool = False,
    ):
        if not return_bus_state:
            if use_cache and return_value_first:
                out = (mixed, cache, next_value_first)
            elif use_cache:
                out = (mixed, cache)
            elif return_value_first:
                out = (mixed, next_value_first)
            else:
                out = mixed
        else:
            if use_cache and return_value_first:
                out = (mixed, cache, next_value_first, bus_state)
            elif use_cache:
                out = (mixed, cache, bus_state)
            elif return_value_first:
                out = (mixed, next_value_first, bus_state)
            else:
                out = (mixed, bus_state)
        if not return_ctx:
            return out
        if isinstance(out, tuple):
            return out + (ctx_cur,)
        return (out, ctx_cur)

    def forward(
        self,
        ctx: torch.Tensor,
        past_key_value: tuple[torch.Tensor, ...] | None = None,
        use_cache: bool = False,
        value_first: torch.Tensor | None = None,
        return_value_first: bool = False,
        prev_ec: torch.Tensor | None = None,
        prev_ec_bus: torch.Tensor | None = None,
        prev_og: torch.Tensor | None = None,
        return_bus_state: bool = False,
        prev_ec_in: torch.Tensor | None = None,
        return_ctx: bool = False,
    ):
        """Run mixer over ``(B, T, C)``.

        Cache format when ``use_cache=True``:
          - ``use_short_dc_scan=False``: 2-tuple ``(conv_past, states_past)``
          - ``use_short_dc_scan=True``:  3-tuple ``(conv_past, states_past, dc_states_past)``
          where:
          - ``conv_past``: ``(B, C, K - 1)`` input history before causal depthwise conv.
          - ``states_past``: FP32 ``(B, H, D)`` when ``num_slots == 1``, or
            FP32 ``(B, H, M, D)`` when ``num_slots > 1`` (state after final token's write).
          - ``dc_states_past``: FP32 ``(B, H // 2, D)`` short-head 1-slot DC baseline state.
        """
        if ctx.ndim != 3:
            raise ValueError(f"Expected 3D input (B, T, C), got {tuple(ctx.shape)}")
        batch_size, seq_len, channels = ctx.shape
        if seq_len < 1 or channels != self.hidden_size:
            raise ValueError(
                f"Expected nonempty (B, T, {self.hidden_size}), got {tuple(ctx.shape)}"
            )
        if past_key_value is not None and not use_cache:
            raise ValueError("past_key_value requires use_cache=True")

        conv_past = states_past = dc_states_past = None
        if past_key_value is not None:
            if self.use_short_dc_scan:
                if not isinstance(past_key_value, (tuple, list)) or len(past_key_value) != 3:
                    raise ValueError(
                        "past_key_value must be (conv_past, states_past, dc_states_past) "
                        "when use_short_dc_scan=True"
                    )
                conv_past, states_past, dc_states_past = past_key_value
                expected_dc_shape = (batch_size, self.num_attention_heads // 2, self.head_dim)
                if dc_states_past.shape != expected_dc_shape:
                    raise ValueError(
                        f"Expected dc recurrent state shape {expected_dc_shape}, "
                        f"got {tuple(dc_states_past.shape)}"
                    )
                if dc_states_past.device != ctx.device:
                    raise ValueError("Cache tensors and input must be on the same device")
                dc_states_past = dc_states_past.float()
            else:
                if not isinstance(past_key_value, (tuple, list)) or len(past_key_value) != 2:
                    raise ValueError("past_key_value must be (conv_past, states_past)")
                conv_past, states_past = past_key_value
            expected_state_shape = (
                (batch_size, self.num_attention_heads, self.head_dim)
                if self.num_slots == 1
                else (batch_size, self.num_attention_heads, self.num_slots, self.head_dim)
            )
            if states_past.shape != expected_state_shape:
                raise ValueError(
                    f"Expected recurrent state shape {expected_state_shape}, "
                    f"got {tuple(states_past.shape)}"
                )
            if states_past.device != ctx.device or conv_past.device != ctx.device:
                raise ValueError("Cache tensors and input must be on the same device")
            states_past = states_past.float()

        u = ctx
        csp = self.causal_split_projection
        ec_in = None
        prev_og_in = None
        if self.use_cross_layer_control_bus and self.layer_id > 0:
            if prev_ec_in is not None:
                ec_in = prev_ec_in
            elif prev_ec is not None:
                if self.use_ec_cumulative_bus:
                    bus_t = prev_ec_bus if prev_ec_bus is not None else prev_ec
                    ec_in = torch.cat((prev_ec, bus_t), dim=-1)
                else:
                    ec_in = prev_ec
            if prev_og is not None:
                prev_og_in = prev_og

        use_v5_band_fast = (
            _HAS_TRITON
            and u.is_cuda
            and self.num_slots > 1
            and self.num_slots <= 128
            and self.head_dim <= 128
            and csp.use_bandsplit_conv
            and csp.decay_lora_rank > 0
            and csp.use_write_strength
            and csp.use_slot_erase
            and _linear_has_no_hooks(csp.write_strength_proj)
            and (csp.zero_erase_layer or _linear_has_no_hooks(csp.erase_proj))
            and (
                not csp.use_dual_key_softerase
                or (
                    _linear_is_plain_no_bias(csp.write_strength_key_proj)
                    and (csp.zero_erase_layer or _linear_is_plain_no_bias(csp.erase_key_proj))
                )
            )
            and u.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and (conv_past is None or not conv_past.requires_grad)
            and 1 <= csp.local_kernel_size <= 8
            and (self.retention_prior is None or self.retention_prior.is_cuda)
            and (
                not self.use_short_dc_scan
                or (self.use_state_aware_out_gate and self.group_norm.weight is not None)
            )
        )

        if use_v5_band_fast:
            need_vg = (
                self.use_value_residual
                and self.layer_id > 0
                and value_first is not None
            )
            ec_vg_add = None
            ec_be_add = None
            ec_og_add = None
            ec_oc_skip = None
            og_hw = None
            og_be_add = None
            og_decay_add = None
            og_vg_add = None

            if (
                ec_in is not None
                and self.use_cross_layer_control_bus
                and self.layer_id > 0
                and (not csp.zero_erase_layer)
                and _linear_is_plain_no_bias(self.prev_ec_decay_proj)
                and (not need_vg or _linear_is_plain_no_bias(self.prev_ec_vg_proj))
                and _linear_is_plain_no_bias(self.prev_ec_beta_proj)
                and _linear_is_plain_no_bias(self.prev_ec_erase_proj)
                and _linear_is_plain_no_bias(self.prev_ec_og_proj)
                and _linear_is_plain_no_bias(self.prev_ec_og_skip)
                and _linear_is_plain_no_bias(self.prev_ec_cg_skip)
            ):
                decay_pre_add, ec_vg_add, ec_be_add, ec_og_add, ec_oc_skip = (
                    _FusedEcInProj.apply(
                        ec_in,
                        self.prev_ec_decay_proj.weight,
                        self.prev_ec_vg_proj.weight if need_vg else None,
                        self.prev_ec_beta_proj.weight,
                        self.prev_ec_erase_proj.weight,
                        self.prev_ec_og_proj.weight,
                        self.prev_ec_og_skip.weight,
                        self.prev_ec_cg_skip.weight,
                    )
                )
            else:
                decay_pre_add = self.prev_ec_decay_proj(ec_in) if ec_in is not None else None

            if (
                prev_og_in is not None
                and self.use_cross_layer_control_bus
                and self.layer_id > 0
                and (not csp.zero_erase_layer)
                and _linear_is_plain_no_bias(self.prev_og_highway_proj)
                and _linear_is_plain_no_bias(self.prev_og_beta_proj)
                and _linear_is_plain_no_bias(self.prev_og_erase_proj)
                and (
                    not self.use_prev_og_to_decay_vg
                    or (
                        _linear_is_plain_no_bias(self.prev_og_decay_proj)
                        and (not need_vg or _linear_is_plain_no_bias(self.prev_og_vg_proj))
                    )
                )
            ):
                og_hw, og_be_add, og_decay_add, og_vg_add = _FusedPrevOgProj.apply(
                    prev_og_in,
                    self.prev_og_highway_proj.weight,
                    self.prev_og_beta_proj.weight,
                    self.prev_og_erase_proj.weight,
                    self.prev_og_decay_proj.weight if self.use_prev_og_to_decay_vg else None,
                    (
                        self.prev_og_vg_proj.weight
                        if (self.use_prev_og_to_decay_vg and need_vg)
                        else None
                    ),
                )
            elif (
                prev_og_in is not None
                and self.use_cross_layer_control_bus
                and self.layer_id > 0
                and self.use_prev_og_to_decay_vg
            ):
                og_decay_add = self.prev_og_decay_proj(prev_og_in)
                if need_vg:
                    og_vg_add = self.prev_og_vg_proj(prev_og_in)

            if og_decay_add is not None:
                if decay_pre_add is not None:
                    decay_pre_add = _fused_add_strided(decay_pre_add, og_decay_add)
                else:
                    decay_pre_add = og_decay_add

            rg0, rg1, wh_packed, td_band, gamma_logits, next_conv_past = csp._project_band_fast(
                u,
                past_key_value=conv_past,
                use_cache=use_cache,
                dc_proj_short=(self.dc_proj_short if self.use_short_dc_scan else None),
                decay_pre_add=decay_pre_add,
            )
            need_og_down = self.out_gate_down is not None
            need_ca_beta = csp.use_content_aware_write_erase
            need_ca_erase = csp.use_content_aware_write_erase and (not csp.zero_erase_layer)
            can_fuse_uproj = (
                _USE_FUSED_MIXER_UPROJ
                and _linear_is_plain_no_bias(self.ctx_proj)
                and (not need_og_down or _linear_is_plain_no_bias(self.out_gate_down))
                and (not need_vg or _linear_is_plain_no_bias(self.value_gate_down))
            )
            if can_fuse_uproj:
                ctx_flat, og_down_out, vg_down_out, be_u = _FusedMixerUProj.apply(
                    u,
                    self.ctx_proj.weight,
                    self.out_gate_down.weight if need_og_down else None,
                    self.value_gate_down.weight if need_vg else None,
                    csp.write_strength_proj.weight if need_ca_beta else None,
                    csp.erase_proj.weight if need_ca_erase else None,
                )
                ctx = ctx_flat.reshape(
                    batch_size, seq_len, self.num_attention_heads, self.head_dim
                )
            else:
                ctx = self.ctx_proj(u).reshape(
                    batch_size, seq_len, self.num_attention_heads, self.head_dim
                )
                og_down_out = None
                vg_down_out = None
                if need_ca_beta and need_ca_erase:
                    be_u = torch.cat(
                        (
                            F.linear(u, csp.write_strength_proj.weight),
                            F.linear(u, csp.erase_proj.weight),
                        ),
                        dim=-1,
                    )
                elif need_ca_beta:
                    be_u = F.linear(u, csp.write_strength_proj.weight)
                else:
                    be_u = None

            if (
                be_u is not None
                and self.use_cross_layer_control_bus
                and self.layer_id > 0
                and (not csp.zero_erase_layer)
                and (ec_in is not None or prev_og_in is not None)
            ):
                if ec_be_add is not None and og_be_add is not None:
                    be_u = _fused_add_strided(be_u, ec_be_add, og_be_add)
                elif ec_be_add is not None and prev_og_in is None:
                    be_u = _fused_add_strided(be_u, ec_be_add)
                elif og_be_add is not None and ec_in is None:
                    be_u = _fused_add_strided(be_u, og_be_add)
                else:
                    beta_add = None
                    erase_add = None
                    if ec_in is not None:
                        beta_add = self.prev_ec_beta_proj(ec_in)
                        erase_add = self.prev_ec_erase_proj(ec_in)
                    if prev_og_in is not None:
                        b_og = self.prev_og_beta_proj(prev_og_in)
                        e_og = self.prev_og_erase_proj(prev_og_in)
                        beta_add = b_og if beta_add is None else (beta_add + b_og)
                        erase_add = e_og if erase_add is None else (erase_add + e_og)
                    be_u = be_u + torch.cat((beta_add, erase_add), dim=-1).to(be_u.dtype)

            if self.use_value_residual:
                if self.layer_id == 0 or value_first is None:
                    next_value_first = ctx
                    write_val = ctx.float()
                else:
                    if value_first.shape != ctx.shape:
                        raise ValueError(
                            f"Expected value_first shape {tuple(ctx.shape)}, got {tuple(value_first.shape)}"
                        )
                    next_value_first = value_first
                    vg_pre = vg_down_out if vg_down_out is not None else self.value_gate_down(u)
                    if ec_vg_add is None and ec_in is not None:
                        ec_vg_add = self.prev_ec_vg_proj(ec_in)
                    if (
                        og_vg_add is None
                        and self.use_prev_og_to_decay_vg
                        and prev_og_in is not None
                    ):
                        og_vg_add = self.prev_og_vg_proj(prev_og_in)
                    if ec_vg_add is not None and og_vg_add is not None:
                        vg_act = _fused_add2_tanh(vg_pre, ec_vg_add, og_vg_add)
                    elif ec_vg_add is not None:
                        vg_act = _fused_add2_tanh(vg_pre, ec_vg_add)
                    elif og_vg_add is not None:
                        vg_act = _fused_add2_tanh(vg_pre, og_vg_add)
                    else:
                        vg_act = torch.tanh(vg_pre)
                    v_gate_logits = self.value_gate_up(vg_act)
                    write_val = _fused_value_residual(ctx, value_first, v_gate_logits)
            else:
                next_value_first = value_first
                write_val = ctx.float()

            has_wh_be = (not csp.use_content_aware_write_erase) or csp.use_dual_key_softerase
            if has_wh_be:
                half_gate = csp.gate_dim // 2
                off_beta = half_gate + csp.decay_lora_rank
                off_erase = 0 if csp.zero_erase_layer else (off_beta + self.num_attention_heads // 2)
            else:
                off_beta = 0
                off_erase = 0
            coupled_h47_eff = self.use_h47_sparse_coupled_erase and (not csp.zero_erase_layer)
            read_weights, write_gate, time_decay, a_dc, b_dc = (
                _FusedReadWriteDecayPrepBand.apply(
                    rg0,
                    rg1,
                    wh_packed,
                    td_band,
                    self.retention_prior,
                    csp.write_strength_proj.bias,
                    None if csp.zero_erase_layer else csp.erase_proj.bias,
                    self.replenish_scale_h47 if coupled_h47_eff else None,
                    csp.r_bias,
                    csp.w_bias,
                    self.num_attention_heads,
                    self.num_slots,
                    off_beta,
                    off_erase,
                    coupled_h47_eff,
                    self.use_short_dc_scan,
                    be_u,
                    csp.use_dual_key_softerase,
                    csp.use_dual_key_softerase and (not csp.zero_erase_layer),
                    csp.zero_erase_layer,
                    self.use_h47_steep_shifted_erase,
                    self.use_leaky_silu_slot,
                    self.use_h47_leaky_silu_slot,
                    self.use_h47_antijensen_decay,
                    self.h47_prior_floor,
                )
            )

            next_dc_states_past = None
            bus_state = None
            if self.use_short_dc_scan:
                norm_states, e_hit, final_state, final_dc_state = (
                    _fused_scan_short_dc_rmsnorm_energy(
                        time_decay,
                        write_gate,
                        read_weights,
                        write_val,
                        a_dc,
                        b_dc,
                        gamma_logits,
                        self.group_norm.weight,
                        states_past,
                        dc_states_past,
                        self.group_norm.eps,
                        read_before_write=(self.readout_mode == "read_before_write"),
                        out_dtype=ctx.dtype,
                        energy_dtype=ctx.dtype,
                    )
                )
                if use_cache:
                    next_dc_states_past = final_dc_state.detach().clone()

                og_u = og_down_out if og_down_out is not None else self.out_gate_down(u)
                if self.use_agree_sym_skips:
                    mixed, ec_cat, og_mid = self._v8_state_aware_readout(
                        u,
                        ctx,
                        norm_states,
                        e_hit,
                        og_u,
                        ec_in,
                        prev_og_in,
                        ec_og_add=ec_og_add,
                        ec_oc_skip=ec_oc_skip,
                        og_hw=og_hw,
                    )
                    if return_bus_state:
                        bus_state = (ec_cat, og_mid)
                else:
                    st_feat = _fused_grouped_head_proj(norm_states, self.state_gate_w)
                    og_mid = _fused_add3_silu(og_u, self.state_energy_proj(e_hit), st_feat)
                    og_logits = self.out_gate_up(og_mid)
                    if self.use_coord_content_gate:
                        cg_logits = self.content_gate_up(og_mid)
                        mixed = _fused_history_out_proj_coord(
                            og_logits,
                            norm_states,
                            ctx,
                            cg_logits,
                            self.content_norm_weight,
                            self.group_norm.eps,
                            self.history_proj,
                            self.out_proj,
                            self.res_hist_scale,
                            self.res_out_scale,
                            is_head_gate=(self.coord_content_gate_mode == "head"),
                        )
                    else:
                        mixed = _fused_history_out_proj(
                            og_logits,
                            norm_states,
                            ctx,
                            self.history_proj,
                            self.out_proj,
                            self.res_hist_scale,
                            self.res_out_scale,
                        )
            else:
                states, final_state = multi_slot_scan(
                    time_decay,
                    write_gate,
                    read_weights,
                    write_val,
                    initial=states_past,
                    read_before_write=(self.readout_mode == "read_before_write"),
                    strict_positive_decay=True,
                )
                if self.use_state_aware_out_gate:
                    norm_states, e_hit = _fused_soft_rmsnorm_with_energy(
                        states,
                        self.group_norm.weight,
                        self.group_norm.eps,
                        out_dtype=ctx.dtype,
                        energy_dtype=ctx.dtype,
                    )
                    og_u = og_down_out if og_down_out is not None else self.out_gate_down(u)
                    if self.use_agree_sym_skips:
                        mixed, ec_cat, og_mid = self._v8_state_aware_readout(
                            u,
                            ctx,
                            norm_states,
                            e_hit,
                            og_u,
                            ec_in,
                            prev_og_in,
                            ec_og_add=ec_og_add,
                            ec_oc_skip=ec_oc_skip,
                            og_hw=og_hw,
                        )
                        if return_bus_state:
                            bus_state = (ec_cat, og_mid)
                    else:
                        st_feat = _fused_grouped_head_proj(norm_states, self.state_gate_w)
                        og_mid = _fused_add3_silu(og_u, self.state_energy_proj(e_hit), st_feat)
                        og_logits = self.out_gate_up(og_mid)
                        if self.use_coord_content_gate:
                            cg_logits = self.content_gate_up(og_mid)
                            mixed = _fused_history_out_proj_coord(
                                og_logits,
                                norm_states,
                                ctx,
                                cg_logits,
                                self.content_norm_weight,
                                self.group_norm.eps,
                                self.history_proj,
                                self.out_proj,
                                self.res_hist_scale,
                                self.res_out_scale,
                                is_head_gate=(self.coord_content_gate_mode == "head"),
                            )
                        else:
                            mixed = _fused_history_out_proj(
                                og_logits,
                                norm_states,
                                ctx,
                                self.history_proj,
                                self.out_proj,
                                self.res_hist_scale,
                                self.res_out_scale,
                            )
                elif self.out_gate_down is not None:
                    og_u = og_down_out if og_down_out is not None else self.out_gate_down(u)
                    og_logits = self.out_gate_up(F.silu(og_u))
                    gated_states = _fused_soft_rmsnorm_outgate(
                        states, self.group_norm.weight, og_logits, self.group_norm.eps
                    )
                    mixed = self._combine_history_out(
                        self.history_proj(gated_states),
                        self.out_proj(F.silu(ctx).flatten(-2)),
                    )
                else:
                    norm_states = self.group_norm(states).to(ctx.dtype)
                    mixed = self._combine_history_out(
                        self.history_proj(norm_states.flatten(-2)),
                        self.out_proj(F.silu(ctx).flatten(-2)),
                    )

            cache = None
            if use_cache:
                next_states_past = final_state.detach().clone()
                if self.use_short_dc_scan:
                    cache = (next_conv_past.detach().clone(), next_states_past, next_dc_states_past)
                else:
                    cache = (next_conv_past.detach().clone(), next_states_past)
            return self._pack_forward_return(
                mixed,
                cache,
                next_value_first,
                bus_state,
                use_cache,
                return_value_first,
                return_bus_state,
                ctx_cur=ctx,
                return_ctx=return_ctx,
            )

        write_logits = None
        erase_logits = None
        beta_logits = None
        read_hidden = None
        need_aux = (
            self.causal_split_projection.use_slot_erase
            or self.use_h47_sparse_coupled_erase
            or self.use_short_dc_scan
        )
        if need_aux:
            decay_pre_add = self.prev_ec_decay_proj(ec_in) if ec_in is not None else None
            if (
                self.use_cross_layer_control_bus
                and self.layer_id > 0
                and self.use_prev_og_to_decay_vg
                and prev_og_in is not None
            ):
                og_dec = self.prev_og_decay_proj(prev_og_in)
                decay_pre_add = og_dec if decay_pre_add is None else (decay_pre_add + og_dec)
            (
                read_gate,
                write_gate,
                time_decay,
                next_conv_past,
                write_logits,
                erase_logits,
                beta_logits,
                read_hidden,
            ) = self.causal_split_projection._project(
                u,
                past_key_value=conv_past,
                use_cache=use_cache,
                return_aux=True,
                skip_write_gate=self.use_h47_sparse_coupled_erase,
                decay_pre_add=decay_pre_add,
            )
            if self.use_cross_layer_control_bus and self.layer_id > 0:
                if ec_in is not None:
                    beta_logits = beta_logits + self.prev_ec_beta_proj(ec_in).to(beta_logits.dtype)
                    if erase_logits is not None:
                        erase_logits = erase_logits + self.prev_ec_erase_proj(ec_in).to(erase_logits.dtype)
                if prev_og_in is not None:
                    beta_logits = beta_logits + self.prev_og_beta_proj(prev_og_in).to(beta_logits.dtype)
                    if erase_logits is not None:
                        erase_logits = erase_logits + self.prev_og_erase_proj(prev_og_in).to(erase_logits.dtype)
        else:
            proj_out = self.causal_split_projection(
                u, past_key_value=conv_past, use_cache=use_cache
            )
            if use_cache:
                (read_gate, write_gate, time_decay), next_conv_past = proj_out
            else:
                read_gate, write_gate, time_decay = proj_out

        ctx = self.ctx_proj(u).reshape(
            batch_size, seq_len, self.num_attention_heads, self.head_dim
        )

        if self.num_slots == 1:
            next_value_first = value_first
            # Compute gated recurrence strictly in FP32 to avoid BF16/FP16 precision loss on decays near 1.
            decay_input = time_decay.float()
            if self.retention_prior is not None:
                decay_input = decay_input + self.retention_prior.float()
            time_decay = torch.sigmoid(decay_input)  # in (0, 1)
            write_gate = torch.sigmoid(write_gate.float())
            write_update = write_gate * ctx.float()

            inclusive_states = parallel_associative_scan(
                time_decay, write_update, initial=states_past
            )  # (B, T, H, D) FP32

            if self.readout_mode == "read_before_write":
                init_state = (
                    torch.zeros(
                        batch_size,
                        self.num_attention_heads,
                        self.head_dim,
                        device=ctx.device,
                        dtype=torch.float32,
                    )
                    if states_past is None
                    else states_past
                )
                if seq_len == 1:
                    states = init_state.unsqueeze(1)
                else:
                    states = torch.cat((init_state.unsqueeze(1), inclusive_states[:, :-1]), dim=1)
            else:
                states = inclusive_states

            # Normalize strictly over head_dim, gate per-head/dim, then project to model width.
            norm_states = self.group_norm(states).to(ctx.dtype)
            read_gate = torch.sigmoid(read_gate).to(ctx.dtype)
            mixed = self._combine_history_out(
                self.history_proj((read_gate * norm_states).flatten(-2)),
                self.out_proj(F.silu(ctx).flatten(-2)),
            )

            if use_cache:
                next_states_past = inclusive_states[:, -1].detach().clone()
                cache = (next_conv_past.detach().clone(), next_states_past)
                return (mixed, cache, next_value_first) if return_value_first else (mixed, cache)

            return (mixed, next_value_first) if return_value_first else mixed

        # Cross-layer value residual (only affects memory write_val; ctx stays untouched for out_proj).
        if self.use_value_residual:
            if self.layer_id == 0 or value_first is None:
                next_value_first = ctx
                write_val = ctx.float()
            else:
                if value_first.shape != ctx.shape:
                    raise ValueError(
                        f"Expected value_first shape {tuple(ctx.shape)}, got {tuple(value_first.shape)}"
                    )
                next_value_first = value_first
                vg_pre = self.value_gate_down(u)
                if ec_in is not None:
                    vg_pre = vg_pre + self.prev_ec_vg_proj(ec_in).to(vg_pre.dtype)
                if (
                    self.use_cross_layer_control_bus
                    and self.layer_id > 0
                    and self.use_prev_og_to_decay_vg
                    and prev_og_in is not None
                ):
                    vg_pre = vg_pre + self.prev_og_vg_proj(prev_og_in).to(vg_pre.dtype)
                v_gate_logits = self.value_gate_up(torch.tanh(vg_pre))
                write_val = _fused_value_residual(ctx, value_first, v_gate_logits)
        else:
            next_value_first = value_first
            write_val = ctx.float()

        # Multi-slot addressing with pure per-slot decay (strictly FP32).
        read_strength = None
        if self.use_h47_sparse_coupled_erase:
            read_weights, write_gate, time_decay = _fused_read_write_decay_h47_coupled_prep(
                read_gate,
                write_logits,
                time_decay,
                self.retention_prior,
                beta_logits,
                erase_logits,
                self.replenish_scale_h47,
                r_bias=self.causal_split_projection.r_bias,
                w_bias=self.causal_split_projection.w_bias,
                use_softerase=(
                    self.causal_split_projection.use_dual_key_softerase
                    and (not self.causal_split_projection.zero_erase_layer)
                ),
                zero_erase=self.causal_split_projection.zero_erase_layer,
                use_h47_steep_shifted=self.use_h47_steep_shifted_erase,
                use_leaky_silu_slot=self.use_leaky_silu_slot,
                use_h47_leaky_silu_slot=self.use_h47_leaky_silu_slot,
                use_h47_antijensen_decay=self.use_h47_antijensen_decay,
                h47_prior_floor=self.h47_prior_floor,
            )
        elif self.causal_split_projection.use_write_strength:
            # write_gate from CausalSplitProjection is already FP32 zero-mean beta * w_dir.
            write_gate = write_gate.float()
            if self.causal_split_projection.use_slot_erase:
                read_weights, time_decay = _fused_read_decay_erase_prep(
                    read_gate, time_decay, self.retention_prior, write_logits, erase_logits
                )
            else:
                read_weights, time_decay = _fused_read_decay_prep(
                    read_gate, time_decay, self.retention_prior
                )
        else:
            # Legacy 1C-v2 soft-unit-ball write addressing + uncentered read direction & strength.
            slot_scale = float(self.num_slots)
            write_logits = write_gate.float()
            write_gate = write_logits * torch.rsqrt(
                write_logits.square().sum(dim=-1, keepdim=True) + slot_scale
            )
            read_logits = read_gate.float()
            read_weights = F.normalize(read_logits, dim=-1, eps=1e-5)
            read_rms_sq = read_logits.square().mean(dim=-1, keepdim=True)
            read_strength = torch.sqrt((read_rms_sq + 1e-8) / (read_rms_sq + 1.0))

            # Pure per-slot multi-scale decay (no blurry (1 - write_gate) truncation).
            decay_input = time_decay.float()
            if self.retention_prior is not None:
                decay_input = decay_input + self.retention_prior.float()
            time_decay = torch.sigmoid(decay_input)

        states, final_state = multi_slot_scan(
            time_decay,
            write_gate,
            read_weights,
            write_val,
            initial=states_past,
            read_before_write=(self.readout_mode == "read_before_write"),
            strict_positive_decay=True,
        )  # states: (B, T, H, D) FP32, final_state: (B, H, M, D) FP32

        next_dc_states_past = None
        if self.use_short_dc_scan:
            gamma_logits = self.dc_proj_short(read_hidden)
            states, final_dc_state = _fused_short_dc_scan_sub(
                states,
                time_decay,
                beta_logits,
                write_val,
                gamma_logits,
                dc_init=dc_states_past,
                read_before_write=(self.readout_mode == "read_before_write"),
            )
            if use_cache:
                next_dc_states_past = final_dc_state.detach().clone()

        bus_state = None
        if self.use_state_aware_out_gate:
            norm_states, e_hit = _fused_soft_rmsnorm_with_energy(
                states,
                self.group_norm.weight,
                self.group_norm.eps,
                out_dtype=ctx.dtype,
                energy_dtype=ctx.dtype,
            )
            if self.use_agree_sym_skips:
                mixed, ec_cat, og_mid = self._v8_state_aware_readout(
                    u, ctx, norm_states, e_hit, self.out_gate_down(u), ec_in, prev_og_in
                )
                if return_bus_state:
                    bus_state = (ec_cat, og_mid)
            else:
                st_feat = _fused_grouped_head_proj(norm_states, self.state_gate_w)
                og_mid = F.silu(self.out_gate_down(u) + self.state_energy_proj(e_hit) + st_feat)
                og_logits = self.out_gate_up(og_mid)
                if self.use_coord_content_gate:
                    cg_logits = self.content_gate_up(og_mid)
                    mixed = _fused_history_out_proj_coord(
                        og_logits,
                        norm_states,
                        ctx,
                        cg_logits,
                        self.content_norm_weight,
                        self.group_norm.eps,
                        self.history_proj,
                        self.out_proj,
                        self.res_hist_scale,
                        self.res_out_scale,
                        is_head_gate=(self.coord_content_gate_mode == "head"),
                    )
                else:
                    gated_states = _fused_sigmoid_mul(og_logits, norm_states.flatten(-2))
                    mixed = self._combine_history_out(
                        self.history_proj(gated_states),
                        self.out_proj(F.silu(ctx).flatten(-2)),
                    )
        elif self.out_gate_down is not None:
            og_logits = self.out_gate_up(F.silu(self.out_gate_down(u)))
            if (
                _HAS_TRITON
                and states.is_cuda
                and self.group_norm.weight is not None
                and self.head_dim <= 1024
                and og_logits.dtype == ctx.dtype
                and og_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
            ):
                gated_states = _fused_soft_rmsnorm_outgate(
                    states, self.group_norm.weight, og_logits, self.group_norm.eps
                )
                mixed = self._combine_history_out(
                    self.history_proj(gated_states),
                    self.out_proj(F.silu(ctx).flatten(-2)),
                )
            else:
                norm_states = self.group_norm(states).to(ctx.dtype)
                out_gate = (
                    torch.sigmoid(og_logits)
                    .reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim)
                    .to(ctx.dtype)
                )
                read_gate = out_gate
                mixed = self._combine_history_out(
                    self.history_proj((read_gate * norm_states).flatten(-2)),
                    self.out_proj(F.silu(ctx).flatten(-2)),
                )
        else:
            norm_states = self.group_norm(states).to(ctx.dtype)
            if read_strength is not None:
                read_gate = read_strength.to(ctx.dtype)
            else:
                read_gate = 1.0
            mixed = self._combine_history_out(
                self.history_proj((read_gate * norm_states).flatten(-2)),
                self.out_proj(F.silu(ctx).flatten(-2)),
            )

        cache = None
        if use_cache:
            next_states_past = final_state.detach().clone()
            if self.use_short_dc_scan:
                cache = (next_conv_past.detach().clone(), next_states_past, next_dc_states_past)
            else:
                cache = (next_conv_past.detach().clone(), next_states_past)
        return self._pack_forward_return(
            mixed,
            cache,
            next_value_first,
            bus_state,
            use_cache,
            return_value_first,
            return_bus_state,
            ctx_cur=ctx,
            return_ctx=return_ctx,
        )
