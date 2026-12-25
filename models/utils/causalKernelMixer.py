"""Causal kernel mixer with strictly causal conv, FP32 scan, and per-head RMSNorm."""

import math

import torch
from torch import nn
from torch.nn import functional as F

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
_MULTI_SLOT_CHUNK_DOT_PRECISION = "ieee"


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
        bh = tl.program_id(0)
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
        bh = tl.program_id(0)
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
    def _chunk_log2_cumsum_kernel(
        a_ptr,
        g_ptr,
        T_pad,
        H,
        M,
        NT,
        CLAMP_MIN: tl.constexpr,
        BT: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        c = pid % NT
        bh = (pid // NT).to(tl.int64)
        b = bh // H
        h = bh % H
        offs_m = tl.arange(0, BLOCK_M)
        mask_m = offs_m < M

        stride_at = H * M
        a_base = (b * T_pad * H + c * BT * H + h) * M + offs_m
        g_base = (bh * T_pad + c * BT) * M + offs_m
        acc = tl.zeros([BLOCK_M], dtype=tl.float32)
        for s in range(BT):
            a_s = tl.load(a_ptr + a_base + s * stride_at, mask=mask_m, other=1.0).to(tl.float32)
            if CLAMP_MIN:
                a_s = tl.minimum(tl.maximum(a_s, 1e-6), 1.0)
            acc = acc + tl.log2(a_s)
            tl.store(g_ptr + g_base + s * M, acc, mask=mask_m)

    @triton.jit
    def _chunk_fwd_h_kernel(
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
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_H: tl.constexpr,
        BD_H: tl.constexpr,
    ):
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

        stride_wt = H * M
        stride_vt = H * D
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        ckpt_base = h_ckpt_ptr + ((bh * NT) * M) * D
        init_base = init_ptr + (bh * M) * D
        final_base = final_ptr + (bh * M) * D

        if HAS_INIT:
            h = tl.load(init_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            h = tl.zeros([BM_H, BD_H], dtype=tl.float32)

        for c in range(NT):
            tl.store(ckpt_base + c * stride_md + offs_md, h, mask=mask_md)
            t_off = c * BT
            g_end = tl.load(
                g_base + (t_off + BT - 1) * M + offs_m, mask=mask_m, other=0.0
            ).to(tl.float32)
            offs_wtm = (t_off + offs_t)[:, None] * stride_wt + offs_m[None, :]
            offs_gtm = (t_off + offs_t)[:, None] * M + offs_m[None, :]
            offs_vtd = (t_off + offs_t)[:, None] * stride_vt + offs_d[None, :]
            w_c = tl.load(w_base + offs_wtm, mask=mask_m[None, :], other=0.0).to(tl.float32)
            g_c = tl.load(g_base + offs_gtm, mask=mask_m[None, :], other=0.0).to(tl.float32)
            v_c = tl.load(v_base + offs_vtd, mask=mask_d[None, :], other=0.0).to(tl.float32)

            w_scaled = w_c * tl.exp2(g_end[None, :] - g_c)
            h = h * tl.exp2(g_end)[:, None] + _chunk_dot(tl.trans(w_scaled), v_c, DOT_PREC)

        tl.store(final_base + offs_md, h, mask=mask_md)

    @triton.jit
    def _chunk_A_offdiag_kernel(
        w_ptr,
        r_ptr,
        g_ptr,
        A_ptr,
        T_pad,
        H,
        M,
        NT,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_A: tl.constexpr,
    ):
        """Compute the 3 off-diagonal lower-triangular blocks of A_c (64x64):
        32x32 block [32:64, 0:32], 16x16 block [16:32, 0:16], and 16x16 block [48:64, 32:48].
        All exponents are strictly <= 0.
        """
        pid = tl.program_id(0)
        c = pid % NT
        bh = (pid // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        stride_t = H * M
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        A_base = A_ptr + (bh * NT + c) * (BT * BT)
        c_start = c * BT

        offs_32 = tl.arange(0, 32)
        offs_16 = tl.arange(0, 16)

        A_32 = tl.zeros([32, 32], dtype=tl.float32)
        A_10 = tl.zeros([16, 16], dtype=tl.float32)
        A_32b = tl.zeros([16, 16], dtype=tl.float32)

        g_shift: tl.constexpr = 1 if READ_BEFORE_WRITE else 0

        for m_start in range(0, M, BM_A):
            offs_m = m_start + tl.arange(0, BM_A)
            mask_m = offs_m < M

            # Block 1: rows 32..63, cols 0..31, ref = 31
            g_ref31 = tl.load(g_base + (c_start + 31) * M + offs_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            r_hi = tl.load(
                r_base + (c_start + 32 + offs_32)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_rhi = tl.load(
                g_base + (c_start + 32 - g_shift + offs_32)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            w_lo = tl.load(
                w_base + (c_start + offs_32)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_wlo = tl.load(
                g_base + (c_start + offs_32)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            A_32 = A_32 + _chunk_dot(
                r_hi * tl.exp2(g_rhi - g_ref31[None, :]),
                tl.trans(w_lo * tl.exp2(g_ref31[None, :] - g_wlo)),
                DOT_PREC,
            )

            # Block 2: rows 16..31, cols 0..15, ref = 15
            g_ref15 = tl.load(g_base + (c_start + 15) * M + offs_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            r_1 = tl.load(
                r_base + (c_start + 16 + offs_16)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_r1 = tl.load(
                g_base + (c_start + 16 - g_shift + offs_16)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            w_0 = tl.load(
                w_base + (c_start + offs_16)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_w0 = tl.load(
                g_base + (c_start + offs_16)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            A_10 = A_10 + _chunk_dot(
                r_1 * tl.exp2(g_r1 - g_ref15[None, :]),
                tl.trans(w_0 * tl.exp2(g_ref15[None, :] - g_w0)),
                DOT_PREC,
            )

            # Block 3: rows 48..63, cols 32..47, ref = 47
            g_ref47 = tl.load(g_base + (c_start + 47) * M + offs_m, mask=mask_m, other=0.0).to(
                tl.float32
            )
            r_3 = tl.load(
                r_base + (c_start + 48 + offs_16)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_r3 = tl.load(
                g_base + (c_start + 48 - g_shift + offs_16)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            w_2 = tl.load(
                w_base + (c_start + 32 + offs_16)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_w2 = tl.load(
                g_base + (c_start + 32 + offs_16)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            A_32b = A_32b + _chunk_dot(
                r_3 * tl.exp2(g_r3 - g_ref47[None, :]),
                tl.trans(w_2 * tl.exp2(g_ref47[None, :] - g_w2)),
                DOT_PREC,
            )

        tl.store(A_base + (32 + offs_32)[:, None] * BT + offs_32[None, :], A_32)
        tl.store(A_base + (16 + offs_16)[:, None] * BT + offs_16[None, :], A_10)
        tl.store(A_base + (48 + offs_16)[:, None] * BT + (32 + offs_16)[None, :], A_32b)

    @triton.jit
    def _chunk_A_diag_kernel(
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
        BM_A: tl.constexpr,
    ):
        """Compute one 16x16 diagonal causal block p of A_c with coalesced row stores."""
        pid = tl.program_id(0)
        num_sub: tl.constexpr = BT // BS
        p = pid % num_sub
        rem = pid // num_sub
        c = rem % NT
        bh = (rem // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        stride_t = H * M
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        A_base = A_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        p_start = p * BS
        offs_j = tl.arange(0, BS)
        i_start: tl.constexpr = 1 if READ_BEFORE_WRITE else 0

        for m_start in range(0, M, BM_A):
            offs_m = m_start + tl.arange(0, BM_A)
            mask_m = offs_m < M
            w_p = tl.load(
                w_base + (c_start + p_start + offs_j)[:, None] * stride_t + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            g_p = tl.load(
                g_base + (c_start + p_start + offs_j)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)

            for i_rel in range(i_start, BS):
                t_i = c_start + p_start + i_rel
                r_i = tl.load(r_base + t_i * stride_t + offs_m, mask=mask_m, other=0.0).to(
                    tl.float32
                )
                if READ_BEFORE_WRITE:
                    g_read_i = tl.load(
                        g_base + (t_i - 1) * M + offs_m, mask=mask_m, other=0.0
                    ).to(tl.float32)
                    causal = i_rel > offs_j
                else:
                    g_read_i = tl.load(g_base + t_i * M + offs_m, mask=mask_m, other=0.0).to(
                        tl.float32
                    )
                    causal = i_rel >= offs_j

                diff = tl.where(causal[:, None], g_read_i[None, :] - g_p, -1e9)
                w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
                a_row = tl.sum(w_p * r_i[None, :] * w_exp, axis=1)

                row_ptr = A_base + (p_start + i_rel) * BT + (p_start + offs_j)
                if m_start == 0:
                    tl.store(row_ptr, a_row)
                else:
                    prev = tl.load(row_ptr).to(tl.float32)
                    tl.store(row_ptr, prev + a_row)

    @triton.jit
    def _chunk_fwd_o_gemm_kernel(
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
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_O: tl.constexpr,
        BD_O: tl.constexpr,
    ):
        """Compute y_c = (r_c * exp2(g_read_c)) @ H_c + A_c @ v_c using large BT=64 GEMMs."""
        id_ = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_d = id_ * BD_O + tl.arange(0, BD_O)
        mask_d = offs_d < D

        stride_rt = H * M
        stride_vt = H * D
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        y_base = y_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D
        A_base = A_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        o_c = tl.zeros([BT, BD_O], dtype=tl.float32)

        # 1. Inter-chunk GEMM: (r_c * exp2(g_read_c)) @ H_c
        for m_start in range(0, M, BM_O):
            offs_m = m_start + tl.arange(0, BM_O)
            mask_m = offs_m < M
            mask_md = mask_m[:, None] & mask_d[None, :]
            r_c = tl.load(
                r_base + (c_start + offs_t)[:, None] * stride_rt + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)
            if READ_BEFORE_WRITE:
                t_loc_read = offs_t - 1
                mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                g_read_c = tl.load(
                    g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                    mask=mask_read,
                    other=0.0,
                ).to(tl.float32)
            else:
                g_read_c = tl.load(
                    g_base + (c_start + offs_t)[:, None] * M + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
            h_c = tl.load(
                h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
            ).to(tl.float32)
            o_c = o_c + _chunk_dot(r_c * tl.exp2(g_read_c), h_c, DOT_PREC)

        # 2. Intra-chunk GEMM: A_c @ v_c ([64, 64] @ [64, BD_O])
        A_c = tl.load(A_base + offs_t[:, None] * BT + offs_t[None, :]).to(tl.float32)
        v_c = tl.load(
            v_base + (c_start + offs_t)[:, None] * stride_vt + offs_d[None, :],
            mask=mask_d[None, :],
            other=0.0,
        ).to(tl.float32)
        o_c = o_c + _chunk_dot(A_c, v_c, DOT_PREC)

        tl.store(
            y_base + (c_start + offs_t)[:, None] * stride_vt + offs_d[None, :],
            o_c,
            mask=mask_d[None, :],
        )

    @triton.jit
    def _chunk_bwd_dh_kernel(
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
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_H: tl.constexpr,
        BD_H: tl.constexpr,
    ):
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

        stride_rt = H * M
        stride_vt = H * D
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        dh_ckpt_base = dh_ckpt_ptr + ((bh * NT) * M) * D
        grad_final_base = grad_final_ptr + (bh * M) * D
        grad_init_base = grad_init_ptr + (bh * M) * D

        if HAS_GRAD_FINAL:
            dh = tl.load(grad_final_base + offs_md, mask=mask_md, other=0.0).to(tl.float32)
        else:
            dh = tl.zeros([BM_H, BD_H], dtype=tl.float32)

        for rev_c in range(NT):
            c = NT - 1 - rev_c
            tl.store(dh_ckpt_base + c * stride_md + offs_md, dh, mask=mask_md)
            t_off = c * BT
            g_end = tl.load(
                g_base + (t_off + BT - 1) * M + offs_m, mask=mask_m, other=0.0
            ).to(tl.float32)
            dh = dh * tl.exp2(g_end)[:, None]

            if HAS_GRAD_Y:
                r_c = tl.load(
                    r_base + (t_off + offs_t)[:, None] * stride_rt + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                if READ_BEFORE_WRITE:
                    t_loc_read = offs_t - 1
                    mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
                    g_read_c = tl.load(
                        g_base + (t_off + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                        mask=mask_read,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    g_read_c = tl.load(
                        g_base + (t_off + offs_t)[:, None] * M + offs_m[None, :],
                        mask=mask_m[None, :],
                        other=0.0,
                    ).to(tl.float32)
                dy_c = tl.load(
                    dy_base + (t_off + offs_t)[:, None] * stride_vt + offs_d[None, :],
                    mask=mask_d[None, :],
                    other=0.0,
                ).to(tl.float32)

                r_scaled = r_c * tl.exp2(g_read_c)
                dh = dh + _chunk_dot(tl.trans(r_scaled), dy_c, DOT_PREC)

        if HAS_INIT:
            tl.store(grad_init_base + offs_md, dh, mask=mask_md)

    @triton.jit
    def _chunk_bwd_dA_kernel(
        dy_ptr,
        v_ptr,
        dA_ptr,
        T_pad,
        H,
        D,
        NT,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BD_O: tl.constexpr,
    ):
        """Compute the 3 lower-triangular 32x32 tiles of dA_c = dy_c @ v_c^T ONCE
        for both bwd_dr and bwd_dw (skips strictly upper-triangular tile (0, 1)).
        """
        pid = tl.program_id(0)
        tile_id = pid % 3
        rem = pid // 3
        c = rem % NT
        bh = (rem // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        # Map tile_id in {0, 1, 2} -> (row_tile, col_tile) in {(0, 0), (1, 0), (1, 1)}
        row_off = tl.where(tile_id == 0, 0, 32)
        col_off = tl.where(tile_id == 2, 32, 0)

        stride_vt = H * D
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        dA_base = dA_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        offs_32 = tl.arange(0, 32)
        acc = tl.zeros([32, 32], dtype=tl.float32)

        for d_start in range(0, D, BD_O):
            offs_d = d_start + tl.arange(0, BD_O)
            mask_d = offs_d < D
            dy_t = tl.load(
                dy_base + (c_start + row_off + offs_32)[:, None] * stride_vt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            v_t = tl.load(
                v_base + (c_start + col_off + offs_32)[:, None] * stride_vt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            acc = acc + _chunk_dot(dy_t, tl.trans(v_t), DOT_PREC)

        tl.store(
            dA_base + (row_off + offs_32)[:, None] * BT + (col_off + offs_32)[None, :],
            acc,
        )

    @triton.jit
    def _chunk_bwd_dr_inter_kernel(
        g_ptr,
        h_ckpt_ptr,
        dy_ptr,
        dr_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_O: tl.constexpr,
        BD_O: tl.constexpr,
    ):
        """Inter-chunk contribution to dr: (dy_c @ H_c^T) * exp2(g_read_c)."""
        im = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_m = im * BM_O + tl.arange(0, BM_O)
        mask_m = offs_m < M

        stride_mt = H * M
        stride_dt = H * D
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        dr_base = dr_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        h_base = h_ckpt_ptr + ((bh * NT + c) * M) * D
        c_start = c * BT

        acc = tl.zeros([BT, BM_O], dtype=tl.float32)
        for d_start in range(0, D, BD_O):
            offs_d = d_start + tl.arange(0, BD_O)
            mask_d = offs_d < D
            mask_md = mask_m[:, None] & mask_d[None, :]
            dy_c = tl.load(
                dy_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            h_c = tl.load(
                h_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
            ).to(tl.float32)
            acc = acc + _chunk_dot(dy_c, tl.trans(h_c), DOT_PREC)

        if READ_BEFORE_WRITE:
            t_loc_read = offs_t - 1
            mask_read = (t_loc_read >= 0)[:, None] & mask_m[None, :]
            g_read_c = tl.load(
                g_base + (c_start + tl.maximum(t_loc_read, 0))[:, None] * M + offs_m[None, :],
                mask=mask_read,
                other=0.0,
            ).to(tl.float32)
        else:
            g_read_c = tl.load(
                g_base + (c_start + offs_t)[:, None] * M + offs_m[None, :],
                mask=mask_m[None, :],
                other=0.0,
            ).to(tl.float32)

        tl.store(
            dr_base + (c_start + offs_t)[:, None] * stride_mt + offs_m[None, :],
            acc * tl.exp2(g_read_c),
            mask=mask_m[None, :],
        )

    @triton.jit
    def _chunk_bwd_dr_intra_kernel(
        w_ptr,
        g_ptr,
        dA_ptr,
        dr_ptr,
        T_pad,
        H,
        M,
        NT,
        NUM_M_TILES,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM_O: tl.constexpr,
    ):
        """Intra-chunk contribution to dr using precomputed dA_c = dy_c @ v_c^T."""
        pid = tl.program_id(0)
        num_sub: tl.constexpr = BT // BS
        im = pid % NUM_M_TILES
        rem = pid // NUM_M_TILES
        p = rem % num_sub
        rem = rem // num_sub
        c = rem % NT
        bh = (rem // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_i = tl.arange(0, BS)
        offs_m = im * BM_O + tl.arange(0, BM_O)
        mask_m = offs_m < M

        stride_mt = H * M
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        dr_base = dr_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        dA_base = dA_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        p_start = p * BS

        offs_pm_str = (c_start + p_start + offs_i)[:, None] * stride_mt + offs_m[None, :]
        dr_p = tl.load(dr_base + offs_pm_str, mask=mask_m[None, :], other=0.0).to(tl.float32)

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

        # Off-diagonal sub-blocks q = 0 .. p - 1
        if p > 0:
            g_ref = tl.load(
                g_base + (c_start + p_start - 1) * M + offs_m, mask=mask_m, other=0.0
            ).to(tl.float32)
            acc_off = tl.zeros([BS, BM_O], dtype=tl.float32)
            for q in range(p):
                q_start = q * BS
                dA_pq = tl.load(
                    dA_base + (p_start + offs_i)[:, None] * BT + (q_start + offs_i)[None, :]
                ).to(tl.float32)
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
                w_q_s = w_q * tl.exp2(g_ref[None, :] - g_q)
                acc_off = acc_off + _chunk_dot(dA_pq, w_q_s, DOT_PREC)
            dr_p = dr_p + acc_off * tl.exp2(g_read_p - g_ref[None, :])

        # Diagonal sub-block q = p
        j_limit: tl.constexpr = (BS - 1) if READ_BEFORE_WRITE else BS
        for j_rel in range(j_limit):
            t_j = c_start + p_start + j_rel
            w_j = tl.load(w_base + t_j * stride_mt + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            g_j = tl.load(g_base + t_j * M + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            p_col = tl.load(dA_base + (p_start + offs_i) * BT + (p_start + j_rel)).to(tl.float32)
            if READ_BEFORE_WRITE:
                causal = offs_i > j_rel
            else:
                causal = offs_i >= j_rel
            diff = tl.where(causal[:, None], g_read_p - g_j[None, :], -1e9)
            w_exp = tl.where(causal[:, None], tl.exp2(diff), 0.0)
            dr_p = dr_p + (p_col[:, None] * w_exp) * w_j[None, :]

        tl.store(dr_base + offs_pm_str, dr_p, mask=mask_m[None, :])

    @triton.jit
    def _chunk_bwd_dw_inter_kernel(
        v_ptr,
        g_ptr,
        dh_ckpt_ptr,
        dw_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_O: tl.constexpr,
        BD_O: tl.constexpr,
    ):
        """Inter-chunk contribution to dw: (v_c @ dH_{c+1}^T) * exp2(g_end - g_c)."""
        im = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_m = im * BM_O + tl.arange(0, BM_O)
        mask_m = offs_m < M

        stride_mt = H * M
        stride_dt = H * D
        v_base = v_ptr + (b * T_pad * H + h_idx) * D
        dw_base = dw_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        dh_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D
        c_start = c * BT

        acc = tl.zeros([BT, BM_O], dtype=tl.float32)
        for d_start in range(0, D, BD_O):
            offs_d = d_start + tl.arange(0, BD_O)
            mask_d = offs_d < D
            mask_md = mask_m[:, None] & mask_d[None, :]
            v_c = tl.load(
                v_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            dh_c = tl.load(
                dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
            ).to(tl.float32)
            acc = acc + _chunk_dot(v_c, tl.trans(dh_c), DOT_PREC)

        g_end = tl.load(g_base + (c_start + BT - 1) * M + offs_m, mask=mask_m, other=0.0).to(
            tl.float32
        )
        g_c = tl.load(
            g_base + (c_start + offs_t)[:, None] * M + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)

        tl.store(
            dw_base + (c_start + offs_t)[:, None] * stride_mt + offs_m[None, :],
            acc * tl.exp2(g_end[None, :] - g_c),
            mask=mask_m[None, :],
        )

    @triton.jit
    def _chunk_bwd_dw_intra_kernel(
        r_ptr,
        g_ptr,
        dA_ptr,
        dw_ptr,
        T_pad,
        H,
        M,
        NT,
        NUM_M_TILES,
        READ_BEFORE_WRITE: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BS: tl.constexpr,
        BM_O: tl.constexpr,
    ):
        """Intra-chunk contribution to dw using precomputed dA_c = dy_c @ v_c^T."""
        pid = tl.program_id(0)
        num_sub: tl.constexpr = BT // BS
        im = pid % NUM_M_TILES
        rem = pid // NUM_M_TILES
        q = rem % num_sub
        rem = rem // num_sub
        c = rem % NT
        bh = (rem // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_j = tl.arange(0, BS)
        offs_m = im * BM_O + tl.arange(0, BM_O)
        mask_m = offs_m < M

        stride_mt = H * M
        r_base = r_ptr + (b * T_pad * H + h_idx) * M
        dw_base = dw_ptr + (b * T_pad * H + h_idx) * M
        g_base = g_ptr + (bh * T_pad) * M
        dA_base = dA_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        q_start = q * BS

        offs_qm_str = (c_start + q_start + offs_j)[:, None] * stride_mt + offs_m[None, :]
        dw_q = tl.load(dw_base + offs_qm_str, mask=mask_m[None, :], other=0.0).to(tl.float32)
        g_q = tl.load(
            g_base + (c_start + q_start + offs_j)[:, None] * M + offs_m[None, :],
            mask=mask_m[None, :],
            other=0.0,
        ).to(tl.float32)

        # Off-diagonal sub-blocks p = q + 1 .. num_sub - 1
        if q < num_sub - 1:
            g_ref = tl.load(
                g_base + (c_start + q_start + BS - 1) * M + offs_m, mask=mask_m, other=0.0
            ).to(tl.float32)
            acc_off = tl.zeros([BS, BM_O], dtype=tl.float32)
            g_shift: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
            for p in range(q + 1, num_sub):
                p_start = p * BS
                dA_pq = tl.load(
                    dA_base + (p_start + offs_j)[:, None] * BT + (q_start + offs_j)[None, :]
                ).to(tl.float32)
                r_p = tl.load(
                    r_base + (c_start + p_start + offs_j)[:, None] * stride_mt + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                g_read_p = tl.load(
                    g_base + (c_start + p_start - g_shift + offs_j)[:, None] * M + offs_m[None, :],
                    mask=mask_m[None, :],
                    other=0.0,
                ).to(tl.float32)
                r_p_s = r_p * tl.exp2(g_read_p - g_ref[None, :])
                acc_off = acc_off + _chunk_dot(tl.trans(dA_pq), r_p_s, DOT_PREC)
            dw_q = dw_q + acc_off * tl.exp2(g_ref[None, :] - g_q)

        # Diagonal sub-block p = q
        i_start: tl.constexpr = 1 if READ_BEFORE_WRITE else 0
        for i_rel in range(i_start, BS):
            t_i = c_start + q_start + i_rel
            r_i = tl.load(r_base + t_i * stride_mt + offs_m, mask=mask_m, other=0.0).to(tl.float32)
            if READ_BEFORE_WRITE:
                g_read_i = tl.load(
                    g_base + (t_i - 1) * M + offs_m, mask=mask_m, other=0.0
                ).to(tl.float32)
                causal = i_rel > offs_j
            else:
                g_read_i = tl.load(g_base + t_i * M + offs_m, mask=mask_m, other=0.0).to(
                    tl.float32
                )
                causal = i_rel >= offs_j
            q_col = tl.load(dA_base + (q_start + i_rel) * BT + (q_start + offs_j)).to(tl.float32)
            diff = tl.where(causal[:, None], g_read_i[None, :] - g_q, -1e9)
            exp_diff = tl.where(causal[:, None], tl.exp2(diff), 0.0)
            dw_q = dw_q + (q_col[:, None] * exp_diff) * r_i[None, :]

        tl.store(dw_base + offs_qm_str, dw_q, mask=mask_m[None, :])

    @triton.jit
    def _chunk_bwd_dv_gemm_kernel(
        w_ptr,
        g_ptr,
        dh_ckpt_ptr,
        A_ptr,
        dy_ptr,
        dv_ptr,
        T_pad,
        H,
        M,
        D,
        NT,
        HAS_GRAD_Y: tl.constexpr,
        DOT_PREC: tl.constexpr,
        BT: tl.constexpr,
        BM_O: tl.constexpr,
        BD_O: tl.constexpr,
    ):
        """Compute dv_c = (w_c * exp2(g_end - g_c)) @ dH_{c+1} + A_c^T @ dy_c using BT=64 GEMMs."""
        id_ = tl.program_id(0)
        c = tl.program_id(1)
        bh = tl.program_id(2).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_t = tl.arange(0, BT)
        offs_d = id_ * BD_O + tl.arange(0, BD_O)
        mask_d = offs_d < D

        stride_mt = H * M
        stride_dt = H * D
        w_base = w_ptr + (b * T_pad * H + h_idx) * M
        dy_base = dy_ptr + (b * T_pad * H + h_idx) * D
        dv_base = dv_ptr + (b * T_pad * H + h_idx) * D
        g_base = g_ptr + (bh * T_pad) * M
        dh_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D
        A_base = A_ptr + (bh * NT + c) * (BT * BT)

        c_start = c * BT
        dv_c = tl.zeros([BT, BD_O], dtype=tl.float32)

        # 1. Inter-chunk GEMM: (w_c * exp2(g_end - g_c)) @ dH_{c+1}
        for m_start in range(0, M, BM_O):
            offs_m = m_start + tl.arange(0, BM_O)
            mask_m = offs_m < M
            mask_md = mask_m[:, None] & mask_d[None, :]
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
                g_base + (c_start + BT - 1) * M + offs_m, mask=mask_m, other=0.0
            ).to(tl.float32)
            dh_c = tl.load(
                dh_base + offs_m[:, None] * D + offs_d[None, :], mask=mask_md, other=0.0
            ).to(tl.float32)
            dv_c = dv_c + _chunk_dot(w_c * tl.exp2(g_end[None, :] - g_c), dh_c, DOT_PREC)

        # 2. Intra-chunk GEMM: A_c^T @ dy_c ([64, 64] @ [64, BD_O])
        if HAS_GRAD_Y:
            A_c = tl.load(A_base + offs_t[:, None] * BT + offs_t[None, :]).to(tl.float32)
            dy_c = tl.load(
                dy_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
                mask=mask_d[None, :],
                other=0.0,
            ).to(tl.float32)
            dv_c = dv_c + _chunk_dot(tl.trans(A_c), dy_c, DOT_PREC)

        tl.store(
            dv_base + (c_start + offs_t)[:, None] * stride_dt + offs_d[None, :],
            dv_c,
            mask=mask_d[None, :],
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
        NUM_M_TILES,
        HAS_GRAD_Y: tl.constexpr,
        READ_BEFORE_WRITE: tl.constexpr,
        CLAMP_MIN: tl.constexpr,
        BT: tl.constexpr,
        BM_O: tl.constexpr,
        BD_DA: tl.constexpr,
    ):
        pid = tl.program_id(0)
        im = pid % NUM_M_TILES
        rem = pid // NUM_M_TILES
        c = rem % NT
        bh = (rem // NT).to(tl.int64)
        b = bh // H
        h_idx = bh % H

        offs_m = im * BM_O + tl.arange(0, BM_O)
        mask_m = offs_m < M

        if c + 1 < NT:
            h_next_base = h_ckpt_ptr + ((bh * NT + c + 1) * M) * D
        else:
            h_next_base = final_ptr + (bh * M) * D
        dh_next_base = dh_ckpt_ptr + ((bh * NT + c) * M) * D

        acc = tl.zeros([BM_O], dtype=tl.float64)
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
                rdr = tl.zeros([BM_O], dtype=tl.float64)

            if READ_BEFORE_WRITE:
                acc = acc - w_s * dw_s
                da_s = acc.to(tl.float32) / a_s
                acc = acc + rdr
            else:
                acc = acc + rdr - w_s * dw_s
                da_s = acc.to(tl.float32) / a_s

            tl.store(da_ptr + off, da_s, mask=mask_m)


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
            if ctx.has_init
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
            HAS_INIT=ctx.has_init,
            HAS_GRAD_Y=has_grad_y,
            HAS_GRAD_FINAL=has_grad_final,
            READ_BEFORE_WRITE=ctx.read_before_write,
            BLOCK_M=block_m,
            BLOCK_D=block_d,
            num_warps=num_warps,
        )
        return grad_a, grad_w, grad_r, grad_v, (grad_init if ctx.has_init else None), None


def _resolve_chunk_dot_precision(device: torch.device, requested: str) -> str:
    """Ensure SM < 8.0 GPUs (e.g., V100 SM70) never receive unsupported TF32 dot modes."""
    major, _ = torch.cuda.get_device_capability(device)
    if requested in ("tf32", "tf32x3") and major < 8:
        return "ieee"
    return requested


def _chunk_multi_slot_tile_config(
    num_slots: int, head_dim: int, device: torch.device
) -> tuple[int, int, int, int, int, int, int, int]:
    """Select SM70/SM80-safe, high-occupancy tile sizes for chunkwise kernels.

    Returns ``(block_m_full, bm_h, bd_h, bm_a, bm_o, bd_o, bd_da, num_warps)``:
      - Stage 1/3 (``h``/``dh``): ``(bm_h, bd_h) = (32, 32)`` (or ``16`` when dim <= 16)
        over a 3D grid ``(cdiv(M, bm_h), cdiv(D, bd_h), B * H)`` for 4x CTA parallelism
        and 4x lower SRAM/register usage.
      - Stage 2/4 GEMMs & intra kernels: ``bm_o = bd_o = 32`` (or ``16`` when dim <= 16)
        keeps ``n_regs <= 64`` and SRAM <= 32 KB on BOTH SM70 (V100 96 KB/SM) and SM80+
        (A800/A100 164 KB/SM) while giving high CTA count and SM occupancy.
      - ``bm_a`` for ``A_c`` off-diag/diag: ``32`` on SM < 8.0, ``min(64, block_m_full)`` on SM >= 8.0.
    """
    major, _ = torch.cuda.get_device_capability(device)
    block_m_full = max(16, triton.next_power_of_2(num_slots))
    block_d_full = max(16, triton.next_power_of_2(head_dim))

    bm_h = 32 if num_slots > 16 else 16
    bd_h = 32 if head_dim > 16 else 16

    bm_a = min(32 if major < 8 else 64, block_m_full)
    bm_o = min(32, block_m_full)
    bd_o = min(32, block_d_full)
    bd_da = min(32, block_d_full)
    num_warps = 4
    return block_m_full, bm_h, bd_h, bm_a, bm_o, bd_o, bd_da, num_warps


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


def _compute_chunk_log2_cumsum(
    a_pad: torch.Tensor, clamp_min: bool, bt: int, block_m: int
) -> torch.Tensor:
    B, T_pad, H, M = a_pad.shape
    NT = T_pad // bt
    g = torch.empty((B * H, T_pad, M), device=a_pad.device, dtype=torch.float32)
    _chunk_log2_cumsum_kernel[(NT * B * H,)](
        a_pad,
        g,
        T_pad,
        H,
        M,
        NT,
        CLAMP_MIN=bool(clamp_min),
        BT=bt,
        BLOCK_M=block_m,
        num_warps=4,
    )
    return g


def _compute_chunk_A_matrix(
    w_pad: torch.Tensor,
    r_pad: torch.Tensor,
    g: torch.Tensor,
    read_before_write: bool,
    dot_prec: str,
    bt: int,
    bs: int,
    bm_a: int,
    num_warps: int,
) -> torch.Tensor:
    B, T_pad, H, M = w_pad.shape
    NT = T_pad // bt
    num_sub = bt // bs
    A = torch.zeros((B * H, NT, bt, bt), device=w_pad.device, dtype=torch.float32)
    _chunk_A_offdiag_kernel[(NT * B * H,)](
        w_pad,
        r_pad,
        g,
        A,
        T_pad,
        H,
        M,
        NT,
        READ_BEFORE_WRITE=bool(read_before_write),
        DOT_PREC=dot_prec,
        BT=bt,
        BM_A=bm_a,
        num_warps=num_warps,
    )
    _chunk_A_diag_kernel[(num_sub * NT * B * H,)](
        w_pad,
        r_pad,
        g,
        A,
        T_pad,
        H,
        M,
        NT,
        READ_BEFORE_WRITE=bool(read_before_write),
        BT=bt,
        BS=bs,
        BM_A=bm_a,
        num_warps=num_warps,
    )
    return A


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
    # Native (B, T, H, M/D) contiguous inputs
    B, T, H, M = a.shape
    D = v.shape[-1]
    bt = _MULTI_SLOT_CHUNK_BT
    bs = _MULTI_SLOT_CHUNK_BS
    a_pad, w_pad, r_pad, v_pad, T_pad = _pad_chunk_inputs(a, w, r, v, bt)
    NT = T_pad // bt
    has_init = initial is not None
    dot_prec = _resolve_chunk_dot_precision(v.device, dot_precision)
    block_m_full, bm_h, bd_h, bm_a, bm_o, bd_o, _, num_warps = _chunk_multi_slot_tile_config(
        M, D, v.device
    )

    g = _compute_chunk_log2_cumsum(a_pad, clamp_min=clamp_min, bt=bt, block_m=block_m_full)

    h_ckpt = torch.empty((B * H, NT, M, D), device=v.device, dtype=torch.float32)
    final_state = torch.empty((B, H, M, D), device=v.device, dtype=torch.float32)
    y_pad = torch.empty((B, T_pad, H, D), device=v.device, dtype=torch.float32)
    dummy = v.new_empty(1)

    _chunk_fwd_h_kernel[(triton.cdiv(M, bm_h), triton.cdiv(D, bd_h), B * H)](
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
        DOT_PREC=dot_prec,
        BT=bt,
        BM_H=bm_h,
        BD_H=bd_h,
        num_warps=num_warps,
    )

    A = _compute_chunk_A_matrix(
        w_pad,
        r_pad,
        g,
        read_before_write=bool(read_before_write),
        dot_prec=dot_prec,
        bt=bt,
        bs=bs,
        bm_a=bm_a,
        num_warps=num_warps,
    )

    _chunk_fwd_o_gemm_kernel[(triton.cdiv(D, bd_o), NT, B * H)](
        r_pad,
        v_pad,
        g,
        h_ckpt,
        A,
        y_pad,
        T_pad,
        H,
        M,
        D,
        NT,
        READ_BEFORE_WRITE=bool(read_before_write),
        DOT_PREC=dot_prec,
        BT=bt,
        BM_O=bm_o,
        BD_O=bd_o,
        num_warps=num_warps,
    )
    del A

    y = y_pad if T_pad == T else y_pad[:, :T, :, :]
    return y, final_state, h_ckpt, (a_pad, w_pad, r_pad, v_pad)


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
        B, T_pad, H, M = a_pad.shape
        D = v_pad.shape[-1]
        T = ctx.T
        bt = _MULTI_SLOT_CHUNK_BT
        bs = _MULTI_SLOT_CHUNK_BS
        NT = T_pad // bt
        num_sub = bt // bs
        block_m_full, bm_h, bd_h, bm_a, bm_o, bd_o, bd_da, num_warps = (
            _chunk_multi_slot_tile_config(M, D, v_pad.device)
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

        g = _compute_chunk_log2_cumsum(
            a_pad, clamp_min=ctx.clamp_min, bt=bt, block_m=block_m_full
        )

        dh_ckpt = torch.empty((B * H, NT, M, D), device=v_pad.device, dtype=torch.float32)
        grad_init = (
            torch.empty((B, H, M, D), device=v_pad.device, dtype=torch.float32)
            if ctx.has_init
            else dummy
        )
        _chunk_bwd_dh_kernel[(triton.cdiv(M, bm_h), triton.cdiv(D, bd_h), B * H)](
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
            HAS_INIT=ctx.has_init,
            HAS_GRAD_Y=has_grad_y,
            HAS_GRAD_FINAL=has_grad_final,
            READ_BEFORE_WRITE=ctx.read_before_write,
            DOT_PREC=ctx.dot_precision,
            BT=bt,
            BM_H=bm_h,
            BD_H=bd_h,
            num_warps=num_warps,
        )

        num_m_tiles = triton.cdiv(M, bm_o)
        num_d_tiles = triton.cdiv(D, bd_o)

        grad_w_pad = torch.empty_like(w_pad)
        _chunk_bwd_dw_inter_kernel[(num_m_tiles, NT, B * H)](
            v_pad,
            g,
            dh_ckpt,
            grad_w_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            DOT_PREC=ctx.dot_precision,
            BT=bt,
            BM_O=bm_o,
            BD_O=bd_o,
            num_warps=num_warps,
        )

        if has_grad_y:
            # Compute dA_c = dy_c @ v_c^T ONCE (lower-triangular 3x 32x32 tiles) for both dr & dw.
            dA = torch.empty((B * H, NT, bt, bt), device=v_pad.device, dtype=torch.float32)
            _chunk_bwd_dA_kernel[(3 * NT * B * H,)](
                gy_pad,
                v_pad,
                dA,
                T_pad,
                H,
                D,
                NT,
                DOT_PREC=ctx.dot_precision,
                BT=bt,
                BD_O=bd_o,
                num_warps=num_warps,
            )

            grad_r_pad = torch.empty_like(r_pad)
            _chunk_bwd_dr_inter_kernel[(num_m_tiles, NT, B * H)](
                g,
                h_ckpt,
                gy_pad,
                grad_r_pad,
                T_pad,
                H,
                M,
                D,
                NT,
                READ_BEFORE_WRITE=ctx.read_before_write,
                DOT_PREC=ctx.dot_precision,
                BT=bt,
                BM_O=bm_o,
                BD_O=bd_o,
                num_warps=num_warps,
            )
            _chunk_bwd_dr_intra_kernel[(num_m_tiles * num_sub * NT * B * H,)](
                w_pad,
                g,
                dA,
                grad_r_pad,
                T_pad,
                H,
                M,
                NT,
                num_m_tiles,
                READ_BEFORE_WRITE=ctx.read_before_write,
                DOT_PREC=ctx.dot_precision,
                BT=bt,
                BS=bs,
                BM_O=bm_o,
                num_warps=num_warps,
            )
            _chunk_bwd_dw_intra_kernel[(num_m_tiles * num_sub * NT * B * H,)](
                r_pad,
                g,
                dA,
                grad_w_pad,
                T_pad,
                H,
                M,
                NT,
                num_m_tiles,
                READ_BEFORE_WRITE=ctx.read_before_write,
                DOT_PREC=ctx.dot_precision,
                BT=bt,
                BS=bs,
                BM_O=bm_o,
                num_warps=num_warps,
            )
            del dA

            # Recompute A_c transiently for dv = inter + A_c^T @ dy_c (avoids saving A across layers).
            A = _compute_chunk_A_matrix(
                w_pad,
                r_pad,
                g,
                read_before_write=ctx.read_before_write,
                dot_prec=ctx.dot_precision,
                bt=bt,
                bs=bs,
                bm_a=bm_a,
                num_warps=num_warps,
            )
        else:
            grad_r_pad = torch.zeros_like(r_pad)
            A = dummy

        grad_v_pad = torch.empty_like(v_pad)
        _chunk_bwd_dv_gemm_kernel[(num_d_tiles, NT, B * H)](
            w_pad,
            g,
            dh_ckpt,
            A,
            gy_pad,
            grad_v_pad,
            T_pad,
            H,
            M,
            D,
            NT,
            HAS_GRAD_Y=has_grad_y,
            DOT_PREC=ctx.dot_precision,
            BT=bt,
            BM_O=bm_o,
            BD_O=bd_o,
            num_warps=num_warps,
        )
        if has_grad_y:
            del A

        grad_a_pad = torch.empty_like(a_pad)
        _chunk_bwd_da_kernel[(num_m_tiles * NT * B * H,)](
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
            num_m_tiles,
            HAS_GRAD_Y=has_grad_y,
            READ_BEFORE_WRITE=ctx.read_before_write,
            CLAMP_MIN=ctx.clamp_min,
            BT=bt,
            BM_O=bm_o,
            BD_DA=bd_da,
            num_warps=num_warps,
        )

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

        return (
            grad_a,
            grad_w,
            grad_r,
            grad_v,
            (grad_init if ctx.has_init else None),
            None,
            None,
            None,
        )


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

    def __init__(self, config):
        super().__init__()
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

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        conv_input, next_past = self._prepare_conv_input(
            hidden_states, past_key_value=past_key_value
        )

        if self.num_slots == 1:
            conv_hidden = self.causalconv(conv_input).transpose(1, 2)
            projected = self.kernel_proj(conv_hidden)
            # All 3 gates have equal width (gate_dim), so chunk(3) is exact.
            read_gate, write_gate, time_decay = projected.chunk(3, dim=-1)
        else:
            write_hidden = self.causalconv(conv_input).transpose(1, 2)
            read_hidden = self.read_conv(conv_input).transpose(1, 2)
            w_read = self.kernel_proj.weight[:self.gate_dim]
            if self.decay_lora_rank > 0:
                w_write = self.kernel_proj.weight[self.gate_dim:]
                read_gate = F.linear(read_hidden, w_read)
                write_gate = F.linear(write_hidden, w_write)
                time_decay = self.decay_up(torch.tanh(self.decay_down(write_hidden)))
            else:
                w_write_decay = self.kernel_proj.weight[self.gate_dim:]
                read_gate = F.linear(read_hidden, w_read)
                write_gate, time_decay = F.linear(write_hidden, w_write_decay).chunk(2, dim=-1)

        gate_last = self.num_slots if self.gate_granularity == "head" else self.head_dim
        read_gate = read_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        write_gate = write_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        time_decay = time_decay.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)

        if self.use_write_strength:
            wg_fp32 = write_gate.float()
            wg_centered = wg_fp32 - wg_fp32.mean(dim=-1, keepdim=True)
            w_dir = F.normalize(wg_centered, dim=-1, eps=1e-5)
            beta = torch.sigmoid(self.write_strength_proj(write_hidden).float()).unsqueeze(-1)
            write_gate = beta * w_dir

        outputs = (read_gate, write_gate, time_decay)
        if use_cache:
            return outputs, next_past
        return outputs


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

        self.causal_split_projection = CausalSplitProjection(config)
        self.ctx_proj = nn.Linear(self.hidden_size, self.mixer_dim, bias=False)

        # Multi-scale retention prior:
        #   - 1-slot: tau spans 1 .. 128 tokens across heads, shape (1, 1, H, 1).
        #   - multi-slot: tau spans 1 .. 512 tokens across slots per head, shape (1, 1, H, M).
        if self.use_retention_prior:
            if self.num_slots == 1:
                if self.num_attention_heads == 1:
                    scale = torch.zeros(1, dtype=torch.float64)
                else:
                    scale = torch.linspace(0, 1, self.num_attention_heads, dtype=torch.float64)
                tau = 128.0 ** scale
                prior = torch.logit(torch.exp(-1.0 / tau)).float()
                self.retention_prior = nn.Parameter(prior.view(1, 1, self.num_attention_heads, 1))
            else:
                scale = torch.linspace(0, 1, self.num_slots, dtype=torch.float64)
                tau = 512.0 ** scale
                prior = torch.logit(torch.exp(-1.0 / tau)).float()
                self.retention_prior = nn.Parameter(
                    prior.view(1, 1, 1, self.num_slots)
                    .expand(1, 1, self.num_attention_heads, self.num_slots)
                    .clone()
                )
        else:
            self.register_parameter("retention_prior", None)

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

    def forward(
        self,
        ctx: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
        value_first: torch.Tensor | None = None,
        return_value_first: bool = False,
    ):
        """Run mixer over ``(B, T, C)``.

        Cache format when ``use_cache=True`` is ``(conv_past, states_past)``:
          - ``conv_past``: ``(B, C, K - 1)`` input history before causal depthwise conv.
          - ``states_past``: FP32 ``(B, H, D)`` when ``num_slots == 1``, or
            FP32 ``(B, H, M, D)`` when ``num_slots > 1`` (state after final token's write).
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

        conv_past = states_past = None
        if past_key_value is not None:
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
            mixed = (
                self.history_proj((read_gate * norm_states).flatten(-2))
                + self.out_proj(F.silu(ctx).flatten(-2))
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
                write_val = ctx
            else:
                if value_first.shape != ctx.shape:
                    raise ValueError(
                        f"Expected value_first shape {tuple(ctx.shape)}, got {tuple(value_first.shape)}"
                    )
                next_value_first = value_first
                v_gate = torch.sigmoid(
                    self.value_gate_up(torch.tanh(self.value_gate_down(u)))
                ).reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim).to(ctx.dtype)
                write_val = ctx + (value_first.to(ctx.dtype) - ctx) * v_gate
        else:
            next_value_first = value_first
            write_val = ctx

        # Multi-slot addressing with pure per-slot decay (strictly FP32).
        read_strength = None
        if self.causal_split_projection.use_write_strength:
            # write_gate from CausalSplitProjection is already FP32 zero-mean beta * w_dir.
            write_gate = write_gate.float()
            read_logits = read_gate.float()
            read_centered = read_logits - read_logits.mean(dim=-1, keepdim=True)
            read_weights = F.normalize(read_centered, dim=-1, eps=1e-5)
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
            write_val.float(),
            initial=states_past,
            read_before_write=(self.readout_mode == "read_before_write"),
            strict_positive_decay=True,
        )  # states: (B, T, H, D) FP32, final_state: (B, H, M, D) FP32

        norm_states = self.group_norm(states).to(ctx.dtype)
        if self.out_gate_down is not None:
            out_gate = torch.sigmoid(
                self.out_gate_up(F.silu(self.out_gate_down(u)))
            ).reshape(batch_size, seq_len, self.num_attention_heads, self.head_dim).to(ctx.dtype)
            read_gate = out_gate
        elif read_strength is not None:
            read_gate = read_strength.to(ctx.dtype)
        else:
            read_gate = 1.0
        mixed = (
            self.history_proj((read_gate * norm_states).flatten(-2))
            + self.out_proj(F.silu(ctx).flatten(-2))
        )

        if use_cache:
            next_states_past = final_state.detach().clone()
            cache = (next_conv_past.detach().clone(), next_states_past)
            return (mixed, cache, next_value_first) if return_value_first else (mixed, cache)

        return (mixed, next_value_first) if return_value_first else mixed
