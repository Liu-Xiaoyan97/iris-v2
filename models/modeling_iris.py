"""Iris causal language model with GPT-2 tokenizer configuration."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_USE_FUSED_RESIDUAL_LN: bool = True
_USE_FUSED_CHUNKED_CE: bool = True
_CE_NEG_INF: float = float("-inf")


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


if _HAS_TRITON:
    @triton.jit
    def _ce_online_softmax_fwd_kernel(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        lse_ptr,
        loss_ptr,
        N,
        V,
        STRIDE_V,
        IGNORE_INDEX: tl.constexpr,
        NEG_INF: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Zero-spill online-softmax FP32 cross-entropy forward directly from BF16/FP16/FP32 logits."""
        row = tl.program_id(0).to(tl.int64)
        target = tl.load(targets_ptr + row).to(tl.int64)
        if target == IGNORE_INDEX:
            tl.store(lse_ptr + row, 0.0)
            tl.store(loss_ptr + row, 0.0)
        else:
            row_ptr = logits_ptr + row * STRIDE_V
            offs_0 = tl.arange(0, BLOCK_V)
            mask_0 = offs_0 < V
            x0 = tl.load(row_ptr + offs_0, mask=mask_0, other=NEG_INF).to(tl.float32)
            if HAS_BIAS:
                b0 = tl.load(bias_ptr + offs_0, mask=mask_0, other=0.0).to(tl.float32)
                x0 = tl.where(mask_0, x0 + b0, NEG_INF)
            m = tl.max(x0, axis=0)
            diff0 = tl.where(mask_0, x0 - m, NEG_INF)
            d = tl.sum(tl.exp(diff0), axis=0)
            for v_start in range(BLOCK_V, V, BLOCK_V):
                offs_v = v_start + tl.arange(0, BLOCK_V)
                mask_v = offs_v < V
                x = tl.load(row_ptr + offs_v, mask=mask_v, other=NEG_INF).to(tl.float32)
                if HAS_BIAS:
                    bv = tl.load(bias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
                    x = tl.where(mask_v, x + bv, NEG_INF)
                block_m = tl.max(x, axis=0)
                m_new = tl.maximum(m, block_m)
                alpha = tl.exp(tl.where(m == m_new, 0.0, m - m_new))
                diff = tl.where(mask_v, x - m_new, NEG_INF)
                d = d * alpha + tl.sum(tl.exp(diff), axis=0)
                m = m_new
            lse = m + tl.log(d)
            valid_tgt = (target >= 0) & (target < V)
            x_tgt = tl.load(row_ptr + target, mask=valid_tgt, other=0.0).to(tl.float32)
            if HAS_BIAS:
                x_tgt = x_tgt + tl.load(bias_ptr + target, mask=valid_tgt, other=0.0).to(tl.float32)
            loss = lse - x_tgt
            tl.store(lse_ptr + row, lse)
            tl.store(loss_ptr + row, loss)

    @triton.jit
    def _ce_online_softmax_bwd_kernel(
        logits_ptr,
        bias_ptr,
        targets_ptr,
        lse_ptr,
        grad_scale_ptr,
        N,
        V,
        STRIDE_V,
        IGNORE_INDEX: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        """Zero-spill, zero-atomic in-place CE backward writing d_logits in logits' native dtype."""
        row = tl.program_id(0).to(tl.int64)
        row_ptr = logits_ptr + row * STRIDE_V
        target = tl.load(targets_ptr + row).to(tl.int64)
        if target == IGNORE_INDEX:
            zeros = tl.zeros([BLOCK_V], dtype=tl.float32)
            for v_start in range(0, STRIDE_V, BLOCK_V):
                offs_v = v_start + tl.arange(0, BLOCK_V)
                mask_store = offs_v < STRIDE_V
                tl.store(row_ptr + offs_v, zeros, mask=mask_store)
        else:
            lse = tl.load(lse_ptr + row).to(tl.float32)
            gscale = tl.load(grad_scale_ptr).to(tl.float32)
            for v_start in range(0, STRIDE_V, BLOCK_V):
                offs_v = v_start + tl.arange(0, BLOCK_V)
                mask_v = offs_v < V
                mask_store = offs_v < STRIDE_V
                x = tl.load(row_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
                if HAS_BIAS:
                    bv = tl.load(bias_ptr + offs_v, mask=mask_v, other=0.0).to(tl.float32)
                    x = x + bv
                p = tl.exp(x - lse)
                dx = tl.where(
                    mask_v, tl.where(offs_v.to(tl.int64) == target, p - 1.0, p) * gscale, 0.0
                )
                tl.store(row_ptr + offs_v, dx, mask=mask_store)

    @triton.jit
    def _residual_layernorm_fwd_kernel(
        x_ptr,
        delta_ptr,
        w_ptr,
        b_ptr,
        sx_ptr,
        sd_ptr,
        x_next_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        N_rows,
        C,
        eps,
        HAS_DELTA: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SX: tl.constexpr,
        HAS_SD: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill single-pass fused (Scaled) Residual + LayerNorm (and standalone LayerNorm) forward."""
        pid = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        inv_c = 1.0 / C

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_SX:
            sx = tl.load(sx_ptr).to(tl.float32)
        if HAS_SD:
            sd = tl.load(sd_ptr).to(tl.float32)

        row_base = pid * ROWS_PER_BLOCK
        for k in range(ROWS_PER_BLOCK):
            r = row_base + k
            if r < N_rows:
                row_off = r * C + offs_c
                s = tl.load(x_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                if HAS_DELTA:
                    if HAS_SX:
                        s = s * sx
                    d = tl.load(delta_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    if HAS_SD:
                        d = d * sd
                    s = s + d
                    tl.store(x_next_ptr + row_off, s, mask=mask_c)
                    s = s.to(x_next_ptr.dtype.element_ty).to(tl.float32)

                mean = tl.sum(tl.where(mask_c, s, 0.0), axis=0) * inv_c
                xc = tl.where(mask_c, s - mean, 0.0)
                var = tl.sum(xc * xc, axis=0) * inv_c
                rstd = tl.rsqrt(var + eps)
                y = xc * rstd
                if HAS_WEIGHT:
                    y = y * w
                if HAS_BIAS:
                    y = y + b

                tl.store(y_ptr + row_off, y, mask=mask_c)
                tl.store(mean_ptr + r, mean)
                tl.store(rstd_ptr + r, rstd)

    @triton.jit
    def _residual_layernorm_bwd_kernel(
        s_ptr,
        x_ptr,
        delta_ptr,
        w_ptr,
        sx_ptr,
        sd_ptr,
        mean_ptr,
        rstd_ptr,
        dy_ptr,
        dx_next_ptr,
        dx_ptr,
        ddelta_ptr,
        part_dw_ptr,
        part_db_ptr,
        part_dsx_ptr,
        part_dsd_ptr,
        N_rows,
        C,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DX_NEXT: tl.constexpr,
        WRITE_DDELTA: tl.constexpr,
        HAS_SX: tl.constexpr,
        HAS_SD: tl.constexpr,
        COMPUTE_DSX: tl.constexpr,
        COMPUTE_DSD: tl.constexpr,
        RECONSTRUCT_S: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Deterministic zero-spill, zero-atomic backward for (Scaled) Residual + LayerNorm."""
        pid = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        inv_c = 1.0 / C

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
            acc_dw = tl.zeros([BLOCK_C], dtype=tl.float32)
        if HAS_BIAS:
            acc_db = tl.zeros([BLOCK_C], dtype=tl.float32)
        if HAS_SX:
            sx = tl.load(sx_ptr).to(tl.float32)
        if HAS_SD:
            sd = tl.load(sd_ptr).to(tl.float32)
        if COMPUTE_DSX:
            acc_dsx = 0.0
        if COMPUTE_DSD:
            acc_dsd = 0.0

        row_base = pid * ROWS_PER_BLOCK
        for k in range(ROWS_PER_BLOCK):
            r = row_base + k
            if r < N_rows:
                row_off = r * C + offs_c
                if RECONSTRUCT_S:
                    x_row = tl.load(x_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    d_row = tl.load(delta_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    if HAS_SX:
                        s = x_row * sx
                    else:
                        s = x_row
                    if HAS_SD:
                        s = s + d_row * sd
                    else:
                        s = s + d_row
                    s = s.to(s_ptr.dtype.element_ty).to(tl.float32)
                else:
                    s = tl.load(s_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)

                dy = tl.load(dy_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                mean = tl.load(mean_ptr + r).to(tl.float32)
                rstd = tl.load(rstd_ptr + r).to(tl.float32)
                x_hat = tl.where(mask_c, (s - mean) * rstd, 0.0)
                if HAS_WEIGHT:
                    acc_dw += tl.where(mask_c, dy * x_hat, 0.0)
                    dx_hat = tl.where(mask_c, dy * w, 0.0)
                else:
                    dx_hat = tl.where(mask_c, dy, 0.0)
                if HAS_BIAS:
                    acc_db += tl.where(mask_c, dy, 0.0)

                c1 = tl.sum(dx_hat, axis=0) * inv_c
                c2 = tl.sum(dx_hat * x_hat, axis=0) * inv_c
                d_total = rstd * (dx_hat - c1 - x_hat * c2)
                if HAS_DX_NEXT:
                    dx_next = tl.load(dx_next_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    d_total = d_total + dx_next

                if COMPUTE_DSX:
                    if not RECONSTRUCT_S:
                        x_row = tl.load(x_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    acc_dsx += tl.sum(tl.where(mask_c, d_total * x_row, 0.0), axis=0)
                if COMPUTE_DSD:
                    if not RECONSTRUCT_S:
                        d_row = tl.load(delta_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                    acc_dsd += tl.sum(tl.where(mask_c, d_total * d_row, 0.0), axis=0)

                if HAS_SX:
                    dx_val = d_total * sx
                else:
                    dx_val = d_total
                tl.store(dx_ptr + row_off, dx_val, mask=mask_c)
                if WRITE_DDELTA:
                    if HAS_SD:
                        dd_val = d_total * sd
                    else:
                        dd_val = d_total
                    tl.store(ddelta_ptr + row_off, dd_val, mask=mask_c)

        if HAS_WEIGHT:
            tl.store(part_dw_ptr + pid * C + offs_c, acc_dw, mask=mask_c)
        if HAS_BIAS:
            tl.store(part_db_ptr + pid * C + offs_c, acc_db, mask=mask_c)
        if COMPUTE_DSX:
            tl.store(part_dsx_ptr + pid, acc_dsx)
        if COMPUTE_DSD:
            tl.store(part_dsd_ptr + pid, acc_dsd)

    @triton.jit
    def _rownorm_unit_fwd_kernel(
        w_ptr,
        scale_ptr,
        out_ptr,
        rms_out_ptr,
        V,
        C: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill 1-pass tied lm_head row-RMS normalization for unit_inv_sqrt_c mode."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]
        inv_c: tl.constexpr = 1.0 / C

        scale = tl.load(scale_ptr).to(tl.float32)
        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.sqrt(tl.sum(w * w, axis=1) * inv_c + EPS)
        out = w * (scale / rms)[:, None]
        tl.store(rms_out_ptr + offs_r, rms, mask=mask_r)
        tl.store(out_ptr + offs_rc, out, mask=mask_rc)

    @triton.jit
    def _rownorm_unit_bwd_kernel(
        w_ptr,
        dy_ptr,
        rms_ptr,
        scale_ptr,
        dw_ptr,
        part_dot_ptr,
        V,
        C: tl.constexpr,
        WRITE_DW: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill 1-pass backward for unit_inv_sqrt_c tied lm_head row-RMS norm (0 atomics)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]
        inv_c: tl.constexpr = 1.0 / C

        scale = tl.load(scale_ptr).to(tl.float32)
        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.load(rms_ptr + offs_r, mask=mask_r, other=1.0).to(tl.float32)

        inv_r = 1.0 / rms
        dot = tl.sum(dy * w, axis=1)
        dot_over_r = tl.where(mask_r, dot * inv_r, 0.0)
        tl.store(part_dot_ptr + pid, tl.sum(dot_over_r, axis=0))

        if WRITE_DW:
            coeff = (dot * inv_r * inv_r * inv_c)[:, None]
            dw = (scale * inv_r)[:, None] * (dy - coeff * w)
            tl.store(dw_ptr + offs_rc, dw, mask=mask_rc)

    @triton.jit
    def _rownorm_rms_fwd_kernel(
        w_ptr,
        rms_out_ptr,
        V,
        C: tl.constexpr,
        EPS: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill Pass-1 per-row RMS computation for mean_rms tied lm_head norm."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]
        inv_c: tl.constexpr = 1.0 / C

        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.sqrt(tl.sum(w * w, axis=1) * inv_c + EPS)
        tl.store(rms_out_ptr + offs_r, rms, mask=mask_r)

    @triton.jit
    def _rownorm_apply_scale_fwd_kernel(
        w_ptr,
        rms_ptr,
        scale_ptr,
        out_ptr,
        V,
        C: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill Pass-2 row scaling for mean_rms tied lm_head norm (zero CPU sync)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]

        scale = tl.load(scale_ptr).to(tl.float32)
        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.load(rms_ptr + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        out = w * (scale / rms)[:, None]
        tl.store(out_ptr + offs_rc, out, mask=mask_rc)

    @triton.jit
    def _rownorm_mean_bwd_dot_kernel(
        w_ptr,
        dy_ptr,
        rms_ptr,
        dot_over_r_ptr,
        V,
        C: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill Pass-1 backward for mean_rms: compute d_v = <dy_v, w_v> / rms_v."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]

        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.load(rms_ptr + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        d_v = tl.sum(dy * w, axis=1) / rms
        tl.store(dot_over_r_ptr + offs_r, d_v, mask=mask_r)

    @triton.jit
    def _rownorm_mean_bwd_dw_kernel(
        w_ptr,
        dy_ptr,
        rms_ptr,
        dot_over_r_ptr,
        exp_s_ptr,
        mean_rms_ptr,
        sum_d_ptr,
        dw_ptr,
        V,
        C: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill Pass-2 backward for mean_rms: exact tangent + mean_rms radial coupling."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < V
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]
        inv_c: tl.constexpr = 1.0 / C

        exp_s = tl.load(exp_s_ptr).to(tl.float32)
        mean_rms = tl.load(mean_rms_ptr).to(tl.float32)
        mean_d = tl.load(sum_d_ptr).to(tl.float32) / V

        w = tl.load(w_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        rms = tl.load(rms_ptr + offs_r, mask=mask_r, other=1.0).to(tl.float32)
        d_v = tl.load(dot_over_r_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

        inv_r = 1.0 / rms
        w_coeff = (mean_d - mean_rms * d_v * inv_r) * inv_c
        dw = (exp_s * inv_r)[:, None] * (mean_rms * dy + w_coeff[:, None] * w)
        tl.store(dw_ptr + offs_rc, dw, mask=mask_rc)

    @triton.jit
    def _grouped_gate_res_ln_fwd_kernel(
        x_ptr,
        delta_ptr,
        g_ptr,
        w_ptr,
        b_ptr,
        sx_ptr,
        sd_ptr,
        x_next_ptr,
        y_ptr,
        mean_ptr,
        rstd_ptr,
        N_rows,
        C: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        eps,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_SX: tl.constexpr,
        HAS_SD: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill 1-pass fused (sx*x + sd*2*sigmoid(g_h)*delta) + LayerNorm forward."""
        pid = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        mask_c = offs_c < C
        head_idx = offs_c // HEAD_DIM
        inv_c: tl.constexpr = 1.0 / C

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_BIAS:
            b = tl.load(b_ptr + offs_c, mask=mask_c, other=0.0).to(tl.float32)
        if HAS_SX:
            sx = tl.load(sx_ptr).to(tl.float32)
        if HAS_SD:
            sd = tl.load(sd_ptr).to(tl.float32)

        row_base = pid * ROWS_PER_BLOCK
        for k in range(ROWS_PER_BLOCK):
            r = row_base + k
            if r < N_rows:
                row_off = r * C + offs_c
                s = tl.load(x_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                if HAS_SX:
                    s = s * sx
                d = tl.load(delta_ptr + row_off, mask=mask_c, other=0.0).to(tl.float32)
                g_val = tl.load(g_ptr + r * H + head_idx, mask=mask_c, other=0.0).to(tl.float32)
                fg = 2.0 * tl.sigmoid(g_val)
                if HAS_SD:
                    d = d * (sd * fg)
                else:
                    d = d * fg
                s = s + d
                tl.store(x_next_ptr + row_off, s, mask=mask_c)
                s = s.to(x_next_ptr.dtype.element_ty).to(tl.float32)

                mean = tl.sum(tl.where(mask_c, s, 0.0), axis=0) * inv_c
                xc = tl.where(mask_c, s - mean, 0.0)
                var = tl.sum(xc * xc, axis=0) * inv_c
                rstd = tl.rsqrt(var + eps)
                y = xc * rstd
                if HAS_WEIGHT:
                    y = y * w
                if HAS_BIAS:
                    y = y + b

                tl.store(y_ptr + row_off, y, mask=mask_c)
                tl.store(mean_ptr + r, mean)
                tl.store(rstd_ptr + r, rstd)

    @triton.jit
    def _grouped_gate_res_ln_bwd_kernel(
        x_ptr,
        delta_ptr,
        g_ptr,
        w_ptr,
        sx_ptr,
        sd_ptr,
        mean_ptr,
        rstd_ptr,
        dy_ptr,
        dx_next_ptr,
        dx_ptr,
        ddelta_ptr,
        dg_ptr,
        part_dw_ptr,
        part_db_ptr,
        part_dsx_ptr,
        part_dsd_ptr,
        N_rows,
        C: tl.constexpr,
        H: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        X_NEXT_DTYPE_CODE: tl.constexpr,
        HAS_WEIGHT: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_DX_NEXT: tl.constexpr,
        HAS_SX: tl.constexpr,
        HAS_SD: tl.constexpr,
        COMPUTE_DSX: tl.constexpr,
        COMPUTE_DSD: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward for grouped-gate Residual + LayerNorm (C == BLOCK_C == H*HEAD_DIM)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_c = tl.arange(0, BLOCK_C)
        offs_h = tl.arange(0, H)
        head_idx = offs_c // HEAD_DIM
        inv_c: tl.constexpr = 1.0 / C

        if HAS_WEIGHT:
            w = tl.load(w_ptr + offs_c).to(tl.float32)
            acc_dw = tl.zeros([BLOCK_C], dtype=tl.float32)
        if HAS_BIAS:
            acc_db = tl.zeros([BLOCK_C], dtype=tl.float32)
        if HAS_SX:
            sx = tl.load(sx_ptr).to(tl.float32)
        if HAS_SD:
            sd = tl.load(sd_ptr).to(tl.float32)
        if COMPUTE_DSX:
            acc_dsx = 0.0
        if COMPUTE_DSD:
            acc_dsd = 0.0

        row_base = pid * ROWS_PER_BLOCK
        for k in range(ROWS_PER_BLOCK):
            r = row_base + k
            if r < N_rows:
                row_off = r * C + offs_c
                x_row = tl.load(x_ptr + row_off).to(tl.float32)
                d_row = tl.load(delta_ptr + row_off).to(tl.float32)
                fg = 2.0 * tl.sigmoid(tl.load(g_ptr + r * H + head_idx).to(tl.float32))

                s = x_row * sx if HAS_SX else x_row
                s = s + (d_row * (sd * fg) if HAS_SD else d_row * fg)
                if X_NEXT_DTYPE_CODE == 1:
                    s = s.to(tl.bfloat16).to(tl.float32)
                elif X_NEXT_DTYPE_CODE == 2:
                    s = s.to(tl.float16).to(tl.float32)

                dy = tl.load(dy_ptr + row_off).to(tl.float32)
                mean = tl.load(mean_ptr + r).to(tl.float32)
                rstd = tl.load(rstd_ptr + r).to(tl.float32)
                x_hat = (s - mean) * rstd
                if HAS_WEIGHT:
                    acc_dw += dy * x_hat
                    dx_hat = dy * w
                else:
                    dx_hat = dy
                if HAS_BIAS:
                    acc_db += dy

                c1 = tl.sum(dx_hat, axis=0) * inv_c
                c2 = tl.sum(dx_hat * x_hat, axis=0) * inv_c
                d_total = rstd * (dx_hat - c1 - x_hat * c2)
                if HAS_DX_NEXT:
                    d_total = d_total + tl.load(dx_next_ptr + row_off).to(tl.float32)

                if COMPUTE_DSX:
                    acc_dsx += tl.sum(d_total * x_row, axis=0)
                dx_val = d_total * sx if HAS_SX else d_total
                tl.store(dx_ptr + row_off, dx_val)

                dt_fg = d_total * fg
                if COMPUTE_DSD:
                    acc_dsd += tl.sum(dt_fg * d_row, axis=0)
                dd_val = dt_fg * sd if HAS_SD else dt_fg
                tl.store(ddelta_ptr + row_off, dd_val)

                d_g_elem = dd_val * d_row * (1.0 - 0.5 * fg)
                dg_h = tl.sum(tl.reshape(d_g_elem, (H, HEAD_DIM)), axis=1)
                tl.store(dg_ptr + r * H + offs_h, dg_h)

        if HAS_WEIGHT:
            tl.store(part_dw_ptr + pid * C + offs_c, acc_dw)
        if HAS_BIAS:
            tl.store(part_db_ptr + pid * C + offs_c, acc_db)
        if COMPUTE_DSX:
            tl.store(part_dsx_ptr + pid, acc_dsx)
        if COMPUTE_DSD:
            tl.store(part_dsd_ptr + pid, acc_dsd)

    @triton.jit
    def _ec_log_ln_fwd_kernel(
        ec_ptr,
        w_ptr,
        b_ptr,
        out_ptr,
        mean_ptr,
        rstd_ptr,
        N_rows,
        E: tl.constexpr,
        HALF_E: tl.constexpr,
        eps,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill 1-pass fused log1p(clamp(e_hit, 0)) + cat(c_hc) + LayerNorm forward."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_e = tl.arange(0, BLOCK_E)
        mask_r = offs_r < N_rows
        mask_e = offs_e < E
        mask_re = mask_r[:, None] & mask_e[None, :]
        offs_re = offs_r[:, None] * E + offs_e[None, :]
        inv_e: tl.constexpr = 1.0 / E

        w = tl.load(w_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        b = tl.load(b_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        raw = tl.load(ec_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
        is_ehit = offs_e[None, :] < HALF_E
        v = tl.where(is_ehit, tl.log(1.0 + tl.maximum(raw, 0.0)), raw)
        v = tl.where(mask_re, v, 0.0)

        mean = tl.sum(v, axis=1) * inv_e
        vc = tl.where(mask_re, v - mean[:, None], 0.0)
        var = tl.sum(vc * vc, axis=1) * inv_e
        rstd = tl.rsqrt(var + eps)
        y = (vc * rstd[:, None]) * w[None, :] + b[None, :]

        tl.store(out_ptr + offs_re, y, mask=mask_re)
        tl.store(mean_ptr + offs_r, mean, mask=mask_r)
        tl.store(rstd_ptr + offs_r, rstd, mask=mask_r)

    @triton.jit
    def _ec_log_ln_bwd_kernel(
        ec_ptr,
        w_ptr,
        mean_ptr,
        rstd_ptr,
        dy_ptr,
        dec_ptr,
        part_dw_ptr,
        part_db_ptr,
        N_rows,
        E: tl.constexpr,
        HALF_E: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward for fused ec log1p + LayerNorm."""
        pid = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        is_ehit = offs_e[None, :] < HALF_E
        inv_e: tl.constexpr = 1.0 / E

        w = tl.load(w_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        acc_dw = tl.zeros([BLOCK_E], dtype=tl.float32)
        acc_db = tl.zeros([BLOCK_E], dtype=tl.float32)

        row_start = pid * ROWS_PER_BLOCK
        for off in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_start + off + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < N_rows
            mask_re = mask_r[:, None] & mask_e[None, :]
            offs_re = offs_r[:, None] * E + offs_e[None, :]

            raw = tl.load(ec_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            dy = tl.load(dy_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            mean = tl.load(mean_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
            rstd = tl.load(rstd_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)

            clamped = tl.maximum(raw, 0.0)
            v = tl.where(is_ehit, tl.log(1.0 + clamped), raw)
            v_hat = tl.where(mask_re, (v - mean[:, None]) * rstd[:, None], 0.0)

            acc_dw += tl.sum(tl.where(mask_re, dy * v_hat, 0.0), axis=0)
            acc_db += tl.sum(tl.where(mask_re, dy, 0.0), axis=0)

            dx_hat = tl.where(mask_re, dy * w[None, :], 0.0)
            c1 = tl.sum(dx_hat, axis=1) * inv_e
            c2 = tl.sum(dx_hat * v_hat, axis=1) * inv_e
            dv = rstd[:, None] * (dx_hat - c1[:, None] - v_hat * c2[:, None])
            d_raw = tl.where(is_ehit, tl.where(raw > 0.0, dv / (1.0 + clamped), 0.0), dv)
            tl.store(dec_ptr + offs_re, d_raw, mask=mask_re)

        tl.store(part_dw_ptr + pid * E + offs_e, acc_dw, mask=mask_e)
        tl.store(part_db_ptr + pid * E + offs_e, acc_db, mask=mask_e)

    @triton.jit
    def _dyn_ec_bus_fwd_kernel(
        prev_bus_ptr,
        ec_norm_ptr,
        alpha_base_ptr,
        alpha_dyn_ptr,
        next_bus_ptr,
        next_ec_in_ptr,
        N_rows,
        E: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill 1-pass dynamic ec_bus EMA: a=sig(base+dyn), next_bus=a*ec+(1-a)*prev, pack [ec, next_bus]."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_e = tl.arange(0, BLOCK_E)
        mask_r = offs_r < N_rows
        mask_e = offs_e < E
        mask_re = mask_r[:, None] & mask_e[None, :]
        offs_re = offs_r[:, None] * E + offs_e[None, :]

        ab = tl.load(alpha_base_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        ad = tl.load(alpha_dyn_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
        pb = tl.load(prev_bus_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
        ce = tl.load(ec_norm_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)

        a = tl.sigmoid(ab[None, :] + ad)
        nb = a * ce + (1.0 - a) * pb

        tl.store(next_bus_ptr + offs_re, nb, mask=mask_re)
        offs_2e_0 = offs_r[:, None] * (2 * E) + offs_e[None, :]
        offs_2e_1 = offs_2e_0 + E
        tl.store(next_ec_in_ptr + offs_2e_0, ce, mask=mask_re)
        tl.store(next_ec_in_ptr + offs_2e_1, nb, mask=mask_re)

    @triton.jit
    def _dyn_ec_bus_bwd_kernel(
        prev_bus_ptr,
        ec_norm_ptr,
        alpha_base_ptr,
        alpha_dyn_ptr,
        gnb_ptr,
        gecin_ptr,
        dpb_ptr,
        dce_ptr,
        dad_ptr,
        part_dab_ptr,
        N_rows,
        E: tl.constexpr,
        HAS_GNB: tl.constexpr,
        HAS_GECIN: tl.constexpr,
        ROWS_PER_BLOCK: tl.constexpr,
        STEP_ROWS: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Zero-spill, zero-atomic backward for dynamic ec_bus EMA + pack."""
        pid = tl.program_id(0).to(tl.int64)
        offs_e = tl.arange(0, BLOCK_E)
        mask_e = offs_e < E
        ab = tl.load(alpha_base_ptr + offs_e, mask=mask_e, other=0.0).to(tl.float32)
        acc_dab = tl.zeros([BLOCK_E], dtype=tl.float32)

        row_start = pid * ROWS_PER_BLOCK
        for off in range(0, ROWS_PER_BLOCK, STEP_ROWS):
            offs_r = row_start + off + tl.arange(0, STEP_ROWS)
            mask_r = offs_r < N_rows
            mask_re = mask_r[:, None] & mask_e[None, :]
            offs_re = offs_r[:, None] * E + offs_e[None, :]

            pb = tl.load(prev_bus_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            ce = tl.load(ec_norm_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            ad = tl.load(alpha_dyn_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            a = tl.sigmoid(ab[None, :] + ad)

            g_nb = tl.zeros([STEP_ROWS, BLOCK_E], dtype=tl.float32)
            g_ce_dir = tl.zeros([STEP_ROWS, BLOCK_E], dtype=tl.float32)
            if HAS_GNB:
                g_nb = g_nb + tl.load(gnb_ptr + offs_re, mask=mask_re, other=0.0).to(tl.float32)
            if HAS_GECIN:
                offs_2e_0 = offs_r[:, None] * (2 * E) + offs_e[None, :]
                offs_2e_1 = offs_2e_0 + E
                g_ce_dir = tl.load(gecin_ptr + offs_2e_0, mask=mask_re, other=0.0).to(tl.float32)
                g_nb = g_nb + tl.load(gecin_ptr + offs_2e_1, mask=mask_re, other=0.0).to(tl.float32)

            d_pb = g_nb * (1.0 - a)
            d_ce = g_ce_dir + g_nb * a
            d_logit = g_nb * (ce - pb) * a * (1.0 - a)

            tl.store(dpb_ptr + offs_re, d_pb, mask=mask_re)
            tl.store(dce_ptr + offs_re, d_ce, mask=mask_re)
            tl.store(dad_ptr + offs_re, d_logit, mask=mask_re)
            acc_dab += tl.sum(tl.where(mask_re, d_logit, 0.0), axis=0)

        tl.store(part_dab_ptr + pid * E + offs_e, acc_dab, mask=mask_e)

    @triton.jit
    def _dyn_temp_scale_fwd_kernel(
        x_ptr,
        t_ptr,
        out_ptr,
        N_rows,
        C: tl.constexpr,
        BOUND,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill 1-pass token-dependent dynamic logit scale: out = x * exp(BOUND * tanh(t))."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < N_rows
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]

        t_raw = tl.load(t_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        th = 2.0 * tl.sigmoid(2.0 * t_raw) - 1.0
        tau = tl.exp(BOUND * th)
        x = tl.load(x_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        tl.store(out_ptr + offs_rc, x * tau[:, None], mask=mask_rc)

    @triton.jit
    def _dyn_temp_scale_bwd_kernel(
        x_ptr,
        t_ptr,
        dy_ptr,
        dx_ptr,
        dt_ptr,
        N_rows,
        C: tl.constexpr,
        BOUND,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        """Zero-spill, zero-atomic 1-pass backward for dynamic logit temperature scale."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_c = tl.arange(0, BLOCK_C)
        mask_r = offs_r < N_rows
        mask_c = offs_c < C
        mask_rc = mask_r[:, None] & mask_c[None, :]
        offs_rc = offs_r[:, None] * C + offs_c[None, :]

        t_raw = tl.load(t_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        th = 2.0 * tl.sigmoid(2.0 * t_raw) - 1.0
        tau = tl.exp(BOUND * th)
        x = tl.load(x_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rc, mask=mask_rc, other=0.0).to(tl.float32)

        tl.store(dx_ptr + offs_rc, dy * tau[:, None], mask=mask_rc)
        dot = tl.sum(tl.where(mask_rc, dy * x, 0.0), axis=1)
        dt = dot * tau * BOUND * (1.0 - th * th)
        tl.store(dt_ptr + offs_r, dt, mask=mask_r)

    @triton.jit
    def _dual_anchor_blend_fwd_kernel(
        v0_ptr,
        vp_ptr,
        g_ptr,
        out_ptr,
        N_rows,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill 1-pass dual-anchor value residual blend: out = v0 + tanh(g) * (vp - v0)."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < N_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]

        g = tl.load(g_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        th = 2.0 * tl.sigmoid(2.0 * g) - 1.0
        v0 = tl.load(v0_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        vp = tl.load(vp_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        out = v0 + th[:, None] * (vp - v0)
        tl.store(out_ptr + offs_rd, out, mask=mask_rd)

    @triton.jit
    def _dual_anchor_blend_bwd_kernel(
        v0_ptr,
        vp_ptr,
        g_ptr,
        dy_ptr,
        dv0_ptr,
        dvp_ptr,
        dg_ptr,
        N_rows,
        D: tl.constexpr,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Zero-spill, zero-atomic 1-pass backward for dual-anchor value residual blend."""
        pid = tl.program_id(0).to(tl.int64)
        offs_r = pid * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_d = tl.arange(0, BLOCK_D)
        mask_r = offs_r < N_rows
        mask_d = offs_d < D
        mask_rd = mask_r[:, None] & mask_d[None, :]
        offs_rd = offs_r[:, None] * D + offs_d[None, :]

        g = tl.load(g_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        th = 2.0 * tl.sigmoid(2.0 * g) - 1.0
        v0 = tl.load(v0_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        vp = tl.load(vp_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)
        dy = tl.load(dy_ptr + offs_rd, mask=mask_rd, other=0.0).to(tl.float32)

        tl.store(dv0_ptr + offs_rd, dy * (1.0 - th[:, None]), mask=mask_rd)
        tl.store(dvp_ptr + offs_rd, dy * th[:, None], mask=mask_rd)
        dot = tl.sum(tl.where(mask_rd, dy * (vp - v0), 0.0), axis=1)
        dg = dot * (1.0 - th * th)
        tl.store(dg_ptr + offs_r, dg, mask=mask_r)


def _ln_fwd_block_cfg(block_c: int) -> tuple[int, int]:
    if block_c <= 1024:
        return 4, 4
    if block_c <= 2048:
        return 2, 8
    return 1, 8


def _ln_bwd_block_cfg(n_rows: int, block_c: int) -> tuple[int, int]:
    num_warps = 4 if block_c <= 1024 else 8
    if n_rows >= 16384:
        rows_per_block = 64
    elif n_rows >= 2048:
        rows_per_block = 32
    elif n_rows >= 256:
        rows_per_block = 16
    else:
        rows_per_block = 4
    return rows_per_block, num_warps


class _FusedLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
    ) -> torch.Tensor:
        x_c = x.contiguous()
        C = x_c.size(-1)
        n_rows = x_c.numel() // C
        y_dtype = torch.float32 if _is_cuda_autocast_enabled() else x_c.dtype

        has_weight = weight is not None
        has_bias = bias is not None
        dummy = x_c.new_empty(1)
        w_c = weight.contiguous() if has_weight else dummy
        b_c = bias.contiguous() if has_bias else dummy

        y = torch.empty(x_c.shape, device=x_c.device, dtype=y_dtype)
        mean = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)

        block_c = max(16, triton.next_power_of_2(C))
        if n_rows > 0:
            rows_per_block, nw = _ln_fwd_block_cfg(block_c)
            _residual_layernorm_fwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                x_c,
                dummy,
                w_c,
                b_c,
                dummy,
                dummy,
                dummy,
                y,
                mean,
                rstd,
                n_rows,
                C,
                float(eps),
                HAS_DELTA=False,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                HAS_SX=False,
                HAS_SD=False,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=block_c,
                num_warps=nw,
            )

        ctx.has_weight = has_weight
        ctx.has_bias = has_bias
        ctx.block_c = block_c
        ctx.w_dtype = weight.dtype if has_weight else torch.float32
        ctx.b_dtype = bias.dtype if has_bias else torch.float32
        ctx.save_for_backward(x_c, w_c, mean, rstd)
        return y

    @staticmethod
    def backward(ctx, grad_y: torch.Tensor | None):
        if grad_y is None:
            return None, None, None, None
        x_c, w_c, mean, rstd = ctx.saved_tensors
        C = x_c.size(-1)
        n_rows = x_c.numel() // C
        dy_c = grad_y.contiguous()
        dx = torch.empty_like(x_c)
        dummy = x_c.new_empty(1)

        if n_rows > 0:
            rows_per_block, nw = _ln_bwd_block_cfg(n_rows, ctx.block_c)
            num_blocks = triton.cdiv(n_rows, rows_per_block)
            part_dw = (
                torch.empty((num_blocks, C), device=x_c.device, dtype=torch.float32)
                if ctx.has_weight
                else dummy
            )
            part_db = (
                torch.empty((num_blocks, C), device=x_c.device, dtype=torch.float32)
                if ctx.has_bias
                else dummy
            )
            _residual_layernorm_bwd_kernel[(num_blocks,)](
                x_c,
                dummy,
                dummy,
                w_c,
                dummy,
                dummy,
                mean,
                rstd,
                dy_c,
                dummy,
                dx,
                dummy,
                part_dw,
                part_db,
                dummy,
                dummy,
                n_rows,
                C,
                HAS_WEIGHT=ctx.has_weight,
                HAS_BIAS=ctx.has_bias,
                HAS_DX_NEXT=False,
                WRITE_DDELTA=False,
                HAS_SX=False,
                HAS_SD=False,
                COMPUTE_DSX=False,
                COMPUTE_DSD=False,
                RECONSTRUCT_S=False,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=ctx.block_c,
                num_warps=nw,
            )
            dw = part_dw.sum(dim=0).to(ctx.w_dtype) if ctx.has_weight else None
            db = part_db.sum(dim=0).to(ctx.b_dtype) if ctx.has_bias else None
        else:
            dw = torch.zeros((C,), device=x_c.device, dtype=ctx.w_dtype) if ctx.has_weight else None
            db = torch.zeros((C,), device=x_c.device, dtype=ctx.b_dtype) if ctx.has_bias else None

        return dx, dw, db, None


class _FusedResidualLayerNorm(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        delta: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        sx: torch.Tensor | None = None,
        sd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        d_c = delta.contiguous()
        C = x_c.size(-1)
        n_rows = x_c.numel() // C
        x_next_dtype = torch.promote_types(x_c.dtype, d_c.dtype)
        y_dtype = torch.float32 if _is_cuda_autocast_enabled() else x_next_dtype

        has_weight = weight is not None
        has_bias = bias is not None
        has_sx = sx is not None
        has_sd = sd is not None
        dummy = x_c.new_empty(1)
        w_c = weight.contiguous() if has_weight else dummy
        b_c = bias.contiguous() if has_bias else dummy
        sx_c = sx.contiguous().reshape(1) if has_sx else dummy
        sd_c = sd.contiguous().reshape(1) if has_sd else dummy

        x_next = torch.empty(x_c.shape, device=x_c.device, dtype=x_next_dtype)
        y = torch.empty(x_c.shape, device=x_c.device, dtype=y_dtype)
        mean = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)

        block_c = max(16, triton.next_power_of_2(C))
        if n_rows > 0:
            rows_per_block, nw = _ln_fwd_block_cfg(block_c)
            _residual_layernorm_fwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                x_c,
                d_c,
                w_c,
                b_c,
                sx_c,
                sd_c,
                x_next,
                y,
                mean,
                rstd,
                n_rows,
                C,
                float(eps),
                HAS_DELTA=True,
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                HAS_SX=has_sx,
                HAS_SD=has_sd,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=block_c,
                num_warps=nw,
            )

        save_x = has_sx and sx.requires_grad
        save_d = has_sd and sd.requires_grad
        reconstruct_s = save_x and save_d

        ctx.set_materialize_grads(False)
        ctx.orig_shape = x_c.shape
        ctx.has_weight = has_weight
        ctx.has_bias = has_bias
        ctx.has_sx = has_sx
        ctx.has_sd = has_sd
        ctx.save_x = save_x
        ctx.save_d = save_d
        ctx.reconstruct_s = reconstruct_s
        ctx.block_c = block_c
        ctx.x_dtype = x_c.dtype
        ctx.delta_dtype = d_c.dtype
        ctx.x_next_dtype = x_next_dtype
        ctx.w_dtype = weight.dtype if has_weight else torch.float32
        ctx.b_dtype = bias.dtype if has_bias else torch.float32
        ctx.sx_dtype = sx.dtype if has_sx else torch.float32
        ctx.sd_dtype = sd.dtype if has_sd else torch.float32
        ctx.sx_shape = sx.shape if has_sx else ()
        ctx.sd_shape = sd.shape if has_sd else ()

        # Save minimal activation set:
        # - v3/v4/v5 (sx=sd=None): x_next only (identical to baseline LN input)
        # - mixer res (sx only): x_next + x (x is already held by prev ResLN -> 0 extra VRAM)
        # - ffn res (sx & sd): x + delta (reconstructs x_next in-register -> 0 x_next read & frees last-layer x_next)
        s_saved = torch.empty((1,), device=x_c.device, dtype=x_next_dtype) if reconstruct_s else x_next
        x_saved = x_c if save_x else dummy
        d_saved = d_c if save_d else dummy
        ctx.save_for_backward(s_saved, x_saved, d_saved, w_c, sx_c, sd_c, mean, rstd)
        return x_next, y

    @staticmethod
    def backward(ctx, grad_x_next: torch.Tensor | None, grad_y: torch.Tensor | None):
        if grad_x_next is None and grad_y is None:
            return None, None, None, None, None, None, None

        s_saved, x_saved, d_saved, w_c, sx_c, sd_c, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        C = orig_shape[-1]
        n_rows = 1
        for dim in orig_shape[:-1]:
            n_rows *= dim
        device = s_saved.device

        compute_dsx = ctx.save_x and ctx.needs_input_grad[5]
        compute_dsd = ctx.save_d and ctx.needs_input_grad[6]

        if grad_y is None:
            if n_rows == 0:
                dx = torch.empty(orig_shape, device=device, dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None
                ddelta = torch.empty(orig_shape, device=device, dtype=ctx.delta_dtype) if ctx.needs_input_grad[1] else None
                dsx = torch.zeros(ctx.sx_shape, device=device, dtype=ctx.sx_dtype) if compute_dsx else None
                dsd = torch.zeros(ctx.sd_shape, device=device, dtype=ctx.sd_dtype) if compute_dsd else None
                return dx, ddelta, None, None, None, dsx, dsd

            if ctx.has_sx:
                dx = (grad_x_next.float() * sx_c.float()).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            else:
                dx = grad_x_next.to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            if ctx.has_sd:
                ddelta = (grad_x_next.float() * sd_c.float()).to(ctx.delta_dtype) if ctx.needs_input_grad[1] else None
            elif (not ctx.has_sx) and (ctx.delta_dtype == ctx.x_dtype) and dx is not None:
                ddelta = dx if ctx.needs_input_grad[1] else None
            else:
                ddelta = grad_x_next.to(ctx.delta_dtype) if ctx.needs_input_grad[1] else None
            dsx = (
                (grad_x_next.float() * x_saved.float())
                .sum(dtype=torch.float32)
                .reshape(ctx.sx_shape)
                .to(ctx.sx_dtype)
                if compute_dsx
                else None
            )
            dsd = (
                (grad_x_next.float() * d_saved.float())
                .sum(dtype=torch.float32)
                .reshape(ctx.sd_shape)
                .to(ctx.sd_dtype)
                if compute_dsd
                else None
            )
            return dx, ddelta, None, None, None, dsx, dsd

        has_dx_next = grad_x_next is not None
        dummy = s_saved.new_empty(1)
        dy_c = grad_y.contiguous()
        dx_next_c = grad_x_next.contiguous() if has_dx_next else dummy

        dx = torch.empty(orig_shape, device=device, dtype=ctx.x_dtype)
        write_ddelta = (ctx.delta_dtype != ctx.x_dtype) or ctx.has_sx or ctx.has_sd
        ddelta = (
            torch.empty(orig_shape, device=device, dtype=ctx.delta_dtype)
            if write_ddelta
            else dx
        )

        if n_rows > 0:
            rows_per_block, nw = _ln_bwd_block_cfg(n_rows, ctx.block_c)
            num_blocks = triton.cdiv(n_rows, rows_per_block)
            part_dw = (
                torch.empty((num_blocks, C), device=device, dtype=torch.float32)
                if ctx.has_weight
                else dummy
            )
            part_db = (
                torch.empty((num_blocks, C), device=device, dtype=torch.float32)
                if ctx.has_bias
                else dummy
            )
            part_dsx = (
                torch.empty((num_blocks,), device=device, dtype=torch.float32)
                if compute_dsx
                else dummy
            )
            part_dsd = (
                torch.empty((num_blocks,), device=device, dtype=torch.float32)
                if compute_dsd
                else dummy
            )
            _residual_layernorm_bwd_kernel[(num_blocks,)](
                s_saved,
                x_saved,
                d_saved,
                w_c,
                sx_c,
                sd_c,
                mean,
                rstd,
                dy_c,
                dx_next_c,
                dx,
                ddelta if write_ddelta else dummy,
                part_dw,
                part_db,
                part_dsx,
                part_dsd,
                n_rows,
                C,
                HAS_WEIGHT=ctx.has_weight,
                HAS_BIAS=ctx.has_bias,
                HAS_DX_NEXT=has_dx_next,
                WRITE_DDELTA=write_ddelta,
                HAS_SX=ctx.has_sx,
                HAS_SD=ctx.has_sd,
                COMPUTE_DSX=compute_dsx,
                COMPUTE_DSD=compute_dsd,
                RECONSTRUCT_S=ctx.reconstruct_s,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=ctx.block_c,
                num_warps=nw,
            )
            dw = part_dw.sum(dim=0).to(ctx.w_dtype) if ctx.has_weight else None
            db = part_db.sum(dim=0).to(ctx.b_dtype) if ctx.has_bias else None
            dsx = (
                part_dsx.sum(dtype=torch.float32).reshape(ctx.sx_shape).to(ctx.sx_dtype)
                if compute_dsx
                else None
            )
            dsd = (
                part_dsd.sum(dtype=torch.float32).reshape(ctx.sd_shape).to(ctx.sd_dtype)
                if compute_dsd
                else None
            )
        else:
            dw = torch.zeros((C,), device=device, dtype=ctx.w_dtype) if ctx.has_weight else None
            db = torch.zeros((C,), device=device, dtype=ctx.b_dtype) if ctx.has_bias else None
            dsx = torch.zeros(ctx.sx_shape, device=device, dtype=ctx.sx_dtype) if compute_dsx else None
            dsd = torch.zeros(ctx.sd_shape, device=device, dtype=ctx.sd_dtype) if compute_dsd else None

        return dx, ddelta, dw, db, None, dsx, dsd


def _ln_is_fusable(ln: nn.Module, x: torch.Tensor) -> bool:
    return (
        _USE_FUSED_RESIDUAL_LN
        and _HAS_TRITON
        and isinstance(ln, nn.LayerNorm)
        and x.is_cuda
        and len(ln.normalized_shape) == 1
        and ln.normalized_shape[0] == x.size(-1)
        and x.size(-1) <= 4096
        and not ln._forward_hooks
        and not ln._forward_pre_hooks
        and not ln._backward_hooks
        and not ln._backward_pre_hooks
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (ln.weight is None or ln.weight.is_cuda)
        and (ln.bias is None or ln.bias.is_cuda)
    )


def _fused_layernorm(
    x: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and x.size(-1) <= 4096
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (weight is None or weight.is_cuda)
        and (bias is None or bias.is_cuda)
    ):
        return _FusedLayerNorm.apply(x, weight, bias, float(eps))
    return F.layer_norm(x, (x.size(-1),), weight, bias, eps)


def _scaled_residual_add(
    x: torch.Tensor,
    delta: torch.Tensor,
    sx: torch.Tensor | None,
    sd: torch.Tensor | None,
) -> torch.Tensor:
    x_term = sx.to(x.dtype) * x if sx is not None else x
    d_term = sd.to(delta.dtype) * delta if sd is not None else delta
    return x_term + d_term


def _fused_residual_layernorm(
    x: torch.Tensor,
    delta: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    sx: torch.Tensor | None = None,
    sd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _HAS_TRITON
        and x.is_cuda
        and delta.is_cuda
        and x.shape == delta.shape
        and x.size(-1) <= 4096
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and delta.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (weight is None or weight.is_cuda)
        and (bias is None or bias.is_cuda)
        and (sx is None or (sx.is_cuda and sx.numel() == 1))
        and (sd is None or (sd.is_cuda and sd.numel() == 1))
    ):
        return _FusedResidualLayerNorm.apply(x, delta, weight, bias, float(eps), sx, sd)
    x_next = _scaled_residual_add(x, delta, sx, sd)
    y_norm = F.layer_norm(x_next, (x_next.size(-1),), weight, bias, eps)
    return x_next, y_norm


def _pad_vocab_weight(weight: torch.Tensor, gemm_dtype: torch.dtype) -> tuple[torch.Tensor, int]:
    """Pad vocab rows to a multiple of 64 so cuBLAS dispatches SM80 aligned s16816 Tensor Core GEMMs."""
    V, H = weight.shape
    pad = (64 - (V % 64)) % 64
    if pad == 0:
        return weight.to(gemm_dtype).contiguous(), V
    v_pad = V + pad
    w_pad = torch.empty((v_pad, H), device=weight.device, dtype=gemm_dtype)
    w_pad[:V].copy_(weight)
    w_pad[V:].zero_()
    return w_pad, v_pad


def _ce_chunk_plan(batch_size: int, end: int, chunk_size: int) -> tuple[str, int, int]:
    """Choose contiguous batch- or time-chunking strictly within B * chunk_size rows."""
    target_rows = max(1, batch_size * chunk_size)
    if batch_size > 1 and end <= target_rows:
        b_step = min(batch_size, max(1, target_rows // end))
        return "batch", b_step, b_step * end
    t_step = min(end, max(1, chunk_size))
    return "time", t_step, batch_size * t_step


class _FusedChunkedLinearCE(torch.autograd.Function):
    """Fused chunked linear projection (+ optional bias) + online-softmax FP32 CE with zero FP32 logit materialization."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        labels: torch.Tensor,
        chunk_size: int,
        labels_shifted: bool,
    ) -> torch.Tensor:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype
            if amp_dtype is not None
            else torch.promote_types(hidden_states.dtype, weight.dtype)
        )
        B, T, H = hidden_states.shape
        V = weight.size(0)
        offset = 0 if labels_shifted else 1
        end = T - offset
        has_bias = bias is not None

        if B == 0:
            loss = torch.zeros((), device=hidden_states.device, dtype=torch.float32)
            ctx.empty = True
            ctx.has_bias = has_bias
            ctx.hidden_shape = hidden_states.shape
            ctx.hidden_dtype = hidden_states.dtype
            ctx.weight_shape = weight.shape
            ctx.weight_dtype = weight.dtype
            ctx.bias_shape = bias.shape if has_bias else ()
            ctx.bias_dtype = bias.dtype if has_bias else torch.float32
            return loss

        mode, step, max_n = _ce_chunk_plan(B, end, chunk_size)
        block_v = 2048 if V >= 2048 else max(16, triton.next_power_of_2(V))
        nw = 8 if block_v >= 2048 else 4
        dummy = hidden_states.new_empty(1)
        b_c = bias.contiguous() if has_bias else dummy

        with torch.autocast(device_type="cuda", enabled=False):
            h_valid = hidden_states[:, :end, :].to(gemm_dtype).contiguous()
            t_valid = labels[:, offset : offset + end].to(torch.int64).contiguous()
            w_gemm, v_pad = _pad_vocab_weight(weight, gemm_dtype)
            n_valid = (t_valid != -100).sum()

            logits_buf = torch.empty((max_n, v_pad), device=hidden_states.device, dtype=gemm_dtype)
            losses_buf = torch.empty((max_n,), device=hidden_states.device, dtype=torch.float32)
            lse_all = torch.empty((B * end,), device=hidden_states.device, dtype=torch.float32)
            ce_sum = torch.zeros((), device=hidden_states.device, dtype=torch.float32)

            if mode == "batch":
                for b0 in range(0, B, step):
                    b1 = min(b0 + step, B)
                    n_len = (b1 - b0) * end
                    n0 = b0 * end
                    h_c = h_valid[b0:b1].view(n_len, H)
                    t_c = t_valid[b0:b1].view(n_len)
                    logits_c = logits_buf[:n_len]
                    torch.mm(h_c, w_gemm.t(), out=logits_c)
                    _ce_online_softmax_fwd_kernel[(n_len,)](
                        logits_c,
                        b_c,
                        t_c,
                        lse_all[n0 : n0 + n_len],
                        losses_buf[:n_len],
                        n_len,
                        V,
                        v_pad,
                        IGNORE_INDEX=-100,
                        NEG_INF=_CE_NEG_INF,
                        HAS_BIAS=has_bias,
                        BLOCK_V=block_v,
                        num_warps=nw,
                    )
                    ce_sum = ce_sum + losses_buf[:n_len].sum()
            else:
                n_cursor = 0
                for t0 in range(0, end, step):
                    t1 = min(t0 + step, end)
                    n_len = B * (t1 - t0)
                    h_c = h_valid[:, t0:t1, :].contiguous().view(n_len, H)
                    t_c = t_valid[:, t0:t1].contiguous().view(n_len)
                    logits_c = logits_buf[:n_len]
                    torch.mm(h_c, w_gemm.t(), out=logits_c)
                    _ce_online_softmax_fwd_kernel[(n_len,)](
                        logits_c,
                        b_c,
                        t_c,
                        lse_all[n_cursor : n_cursor + n_len],
                        losses_buf[:n_len],
                        n_len,
                        V,
                        v_pad,
                        IGNORE_INDEX=-100,
                        NEG_INF=_CE_NEG_INF,
                        HAS_BIAS=has_bias,
                        BLOCK_V=block_v,
                        num_warps=nw,
                    )
                    ce_sum = ce_sum + losses_buf[:n_len].sum()
                    n_cursor += n_len

            loss = ce_sum / n_valid.clamp_min(1).to(torch.float32)

        ctx.empty = False
        ctx.has_bias = has_bias
        ctx.T = T
        ctx.offset = offset
        ctx.end = end
        ctx.mode = mode
        ctx.step = step
        ctx.max_n = max_n
        ctx.gemm_dtype = gemm_dtype
        ctx.hidden_dtype = hidden_states.dtype
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if has_bias else torch.float32
        ctx.save_for_backward(h_valid, weight, b_c, t_valid, lse_all, n_valid)
        return loss

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if ctx.empty:
            dh = (
                torch.zeros(ctx.hidden_shape, device=grad_out.device, dtype=ctx.hidden_dtype)
                if ctx.needs_input_grad[0]
                else None
            )
            dw = (
                torch.zeros(ctx.weight_shape, device=grad_out.device, dtype=ctx.weight_dtype)
                if ctx.needs_input_grad[1]
                else None
            )
            db = (
                torch.zeros(ctx.bias_shape, device=grad_out.device, dtype=ctx.bias_dtype)
                if (ctx.has_bias and ctx.needs_input_grad[2])
                else None
            )
            return dh, dw, db, None, None, None

        h_valid, weight, b_c, t_valid, lse_all, n_valid = ctx.saved_tensors
        B, end, H = h_valid.shape
        V = weight.size(0)
        T = ctx.T
        offset = ctx.offset
        mode = ctx.mode
        step = ctx.step
        max_n = ctx.max_n
        gemm_dtype = ctx.gemm_dtype
        need_dh = ctx.needs_input_grad[0]
        need_dw = ctx.needs_input_grad[1]
        need_db = ctx.has_bias and ctx.needs_input_grad[2]

        if not need_dh and not need_dw and not need_db:
            return None, None, None, None, None, None

        block_v = 2048 if V >= 2048 else max(16, triton.next_power_of_2(V))
        nw = 8 if block_v >= 2048 else 4

        with torch.autocast(device_type="cuda", enabled=False):
            w_gemm, v_pad = _pad_vocab_weight(weight, gemm_dtype)
            # For FP16 GEMMs, keep d_logits = (p - y) in O(1) range to prevent FP16 subnormal
            # flush when dividing by n_valid (~16k..65k); apply grad_scale in FP32 after GEMM.
            # BF16 and FP32 have 8-bit exponent (range 1e-38) and stay bit-identical to SM80 path.
            scale_in_fp32 = gemm_dtype == torch.float16
            grad_scale_val = grad_out.to(torch.float32) / n_valid.clamp_min(1).to(torch.float32)
            grad_scale_1d = (
                torch.ones((1,), device=h_valid.device, dtype=torch.float32)
                if scale_in_fp32
                else grad_scale_val.reshape(1).contiguous()
            )

            logits_buf = torch.empty((max_n, v_pad), device=h_valid.device, dtype=gemm_dtype)
            if need_dh:
                d_hidden = torch.empty((B, T, H), device=h_valid.device, dtype=ctx.hidden_dtype)
                if offset > 0:
                    d_hidden[:, end:, :].zero_()
                direct_dh = (
                    (not scale_in_fp32)
                    and mode == "batch"
                    and offset == 0
                    and ctx.hidden_dtype == gemm_dtype
                )
                dh_buf = (
                    None
                    if direct_dh
                    else torch.empty((max_n, H), device=h_valid.device, dtype=gemm_dtype)
                )
            else:
                d_hidden = None
                direct_dh = False
                dh_buf = None

            dw_acc = None
            db_acc = None
            dw_chunk_buf = (
                torch.empty((v_pad, H), device=h_valid.device, dtype=gemm_dtype)
                if (need_dw and gemm_dtype != torch.float32)
                else None
            )

            if mode == "batch":
                for b0 in range(0, B, step):
                    b1 = min(b0 + step, B)
                    b_len = b1 - b0
                    n_len = b_len * end
                    n0 = b0 * end
                    h_c = h_valid[b0:b1].view(n_len, H)
                    t_c = t_valid[b0:b1].view(n_len)
                    logits_c = logits_buf[:n_len]
                    torch.mm(h_c, w_gemm.t(), out=logits_c)
                    _ce_online_softmax_bwd_kernel[(n_len,)](
                        logits_c,
                        b_c,
                        t_c,
                        lse_all[n0 : n0 + n_len],
                        grad_scale_1d,
                        n_len,
                        V,
                        v_pad,
                        IGNORE_INDEX=-100,
                        HAS_BIAS=ctx.has_bias,
                        BLOCK_V=block_v,
                        num_warps=nw,
                    )
                    if need_db:
                        db_chunk = logits_c[:, :V].sum(dim=0, dtype=torch.float32)
                        if db_acc is None:
                            db_acc = db_chunk
                        else:
                            db_acc.add_(db_chunk)
                    if need_dh:
                        if direct_dh:
                            torch.mm(logits_c, w_gemm, out=d_hidden[b0:b1].view(n_len, H))
                        elif scale_in_fp32:
                            torch.mm(logits_c, w_gemm, out=dh_buf[:n_len])
                            dh_scaled = (dh_buf[:n_len].float() * grad_scale_val).to(ctx.hidden_dtype)
                            d_hidden[b0:b1, :end, :].copy_(dh_scaled.view(b_len, end, H))
                        else:
                            torch.mm(logits_c, w_gemm, out=dh_buf[:n_len])
                            d_hidden[b0:b1, :end, :].copy_(dh_buf[:n_len].view(b_len, end, H))
                    if need_dw:
                        if gemm_dtype == torch.float32:
                            if dw_acc is None:
                                dw_acc = torch.mm(logits_c.t(), h_c)
                            else:
                                dw_acc.addmm_(logits_c.t(), h_c)
                        else:
                            torch.mm(logits_c.t(), h_c, out=dw_chunk_buf)
                            if dw_acc is None:
                                dw_acc = dw_chunk_buf[:V].float()
                            else:
                                dw_acc.add_(dw_chunk_buf[:V])
            else:
                n_cursor = 0
                for t0 in range(0, end, step):
                    t1 = min(t0 + step, end)
                    t_len = t1 - t0
                    n_len = B * t_len
                    h_c = h_valid[:, t0:t1, :].contiguous().view(n_len, H)
                    t_c = t_valid[:, t0:t1].contiguous().view(n_len)
                    logits_c = logits_buf[:n_len]
                    torch.mm(h_c, w_gemm.t(), out=logits_c)
                    _ce_online_softmax_bwd_kernel[(n_len,)](
                        logits_c,
                        b_c,
                        t_c,
                        lse_all[n_cursor : n_cursor + n_len],
                        grad_scale_1d,
                        n_len,
                        V,
                        v_pad,
                        IGNORE_INDEX=-100,
                        HAS_BIAS=ctx.has_bias,
                        BLOCK_V=block_v,
                        num_warps=nw,
                    )
                    if need_db:
                        db_chunk = logits_c[:, :V].sum(dim=0, dtype=torch.float32)
                        if db_acc is None:
                            db_acc = db_chunk
                        else:
                            db_acc.add_(db_chunk)
                    if need_dh:
                        torch.mm(logits_c, w_gemm, out=dh_buf[:n_len])
                        if scale_in_fp32:
                            dh_scaled = (dh_buf[:n_len].float() * grad_scale_val).to(ctx.hidden_dtype)
                            d_hidden[:, t0:t1, :].copy_(dh_scaled.view(B, t_len, H))
                        else:
                            d_hidden[:, t0:t1, :].copy_(dh_buf[:n_len].view(B, t_len, H))
                    if need_dw:
                        if gemm_dtype == torch.float32:
                            if dw_acc is None:
                                dw_acc = torch.mm(logits_c.t(), h_c)
                            else:
                                dw_acc.addmm_(logits_c.t(), h_c)
                        else:
                            torch.mm(logits_c.t(), h_c, out=dw_chunk_buf)
                            if dw_acc is None:
                                dw_acc = dw_chunk_buf[:V].float()
                            else:
                                dw_acc.add_(dw_chunk_buf[:V])
                    n_cursor += n_len

            if need_dw:
                if dw_acc is not None:
                    if scale_in_fp32:
                        dw_acc = dw_acc * grad_scale_val
                    d_weight = dw_acc[:V].to(ctx.weight_dtype).contiguous()
                else:
                    d_weight = torch.zeros((V, H), device=h_valid.device, dtype=ctx.weight_dtype)
            else:
                d_weight = None

            if need_db:
                if db_acc is not None:
                    if scale_in_fp32:
                        db_acc = db_acc * grad_scale_val
                    d_bias = db_acc.to(ctx.bias_dtype).contiguous()
                else:
                    d_bias = torch.zeros((V,), device=h_valid.device, dtype=ctx.bias_dtype)
            else:
                d_bias = None

        return d_hidden, d_weight, d_bias, None, None, None


def _fused_chunked_linear_ce_no_grad(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    labels: torch.Tensor,
    chunk_size: int,
    labels_shifted: bool,
) -> torch.Tensor:
    amp_dtype = _cuda_autocast_dtype()
    gemm_dtype = (
        amp_dtype
        if amp_dtype is not None
        else torch.promote_types(hidden_states.dtype, weight.dtype)
    )
    B, T, H = hidden_states.shape
    V = weight.size(0)
    offset = 0 if labels_shifted else 1
    end = T - offset
    if B == 0:
        return torch.zeros((), device=hidden_states.device, dtype=torch.float32)

    has_bias = bias is not None
    mode, step, max_n = _ce_chunk_plan(B, end, chunk_size)
    block_v = 2048 if V >= 2048 else max(16, triton.next_power_of_2(V))
    nw = 8 if block_v >= 2048 else 4
    dummy = hidden_states.new_empty(1)
    b_c = bias.contiguous() if has_bias else dummy

    with torch.autocast(device_type="cuda", enabled=False):
        h_valid = hidden_states[:, :end, :].to(gemm_dtype).contiguous()
        t_valid = labels[:, offset : offset + end].to(torch.int64).contiguous()
        w_gemm, v_pad = _pad_vocab_weight(weight, gemm_dtype)
        n_valid = (t_valid != -100).sum()

        logits_buf = torch.empty((max_n, v_pad), device=hidden_states.device, dtype=gemm_dtype)
        lse_buf = torch.empty((max_n,), device=hidden_states.device, dtype=torch.float32)
        losses_buf = torch.empty((max_n,), device=hidden_states.device, dtype=torch.float32)
        ce_sum = torch.zeros((), device=hidden_states.device, dtype=torch.float32)

        if mode == "batch":
            for b0 in range(0, B, step):
                b1 = min(b0 + step, B)
                n_len = (b1 - b0) * end
                h_c = h_valid[b0:b1].view(n_len, H)
                t_c = t_valid[b0:b1].view(n_len)
                logits_c = logits_buf[:n_len]
                torch.mm(h_c, w_gemm.t(), out=logits_c)
                _ce_online_softmax_fwd_kernel[(n_len,)](
                    logits_c,
                    b_c,
                    t_c,
                    lse_buf[:n_len],
                    losses_buf[:n_len],
                    n_len,
                    V,
                    v_pad,
                    IGNORE_INDEX=-100,
                    NEG_INF=_CE_NEG_INF,
                    HAS_BIAS=has_bias,
                    BLOCK_V=block_v,
                    num_warps=nw,
                )
                ce_sum = ce_sum + losses_buf[:n_len].sum()
        else:
            for t0 in range(0, end, step):
                t1 = min(t0 + step, end)
                n_len = B * (t1 - t0)
                h_c = h_valid[:, t0:t1, :].contiguous().view(n_len, H)
                t_c = t_valid[:, t0:t1].contiguous().view(n_len)
                logits_c = logits_buf[:n_len]
                torch.mm(h_c, w_gemm.t(), out=logits_c)
                _ce_online_softmax_fwd_kernel[(n_len,)](
                    logits_c,
                    b_c,
                    t_c,
                    lse_buf[:n_len],
                    losses_buf[:n_len],
                    n_len,
                    V,
                    v_pad,
                    IGNORE_INDEX=-100,
                    NEG_INF=_CE_NEG_INF,
                    HAS_BIAS=has_bias,
                    BLOCK_V=block_v,
                    num_warps=nw,
                )
                ce_sum = ce_sum + losses_buf[:n_len].sum()

        return ce_sum / n_valid.clamp_min(1).to(torch.float32)


def _rownorm_block_cfg(block_c: int) -> tuple[int, int]:
    if block_c <= 128:
        return 8, 4
    if block_c <= 512:
        return 4, 4
    return 2, 4


class _FusedRowNormTiedWeight(torch.autograd.Function):
    """Zero-spill, zero-CPU-sync Triton row-RMS normalization for tied lm_head weights."""

    @staticmethod
    def forward(
        ctx,
        weight: torch.Tensor,
        log_scale: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        w_c = weight.contiguous()
        V, C = w_c.shape
        out = torch.empty_like(w_c)
        if V == 0:
            ctx.empty = True
            ctx.w_shape = w_c.shape
            ctx.w_dtype = w_c.dtype
            ctx.s_shape = log_scale.shape
            ctx.s_dtype = log_scale.dtype
            return out

        block_c = max(16, triton.next_power_of_2(C))
        rows_per_cta, num_warps = _rownorm_block_cfg(block_c)
        grid = (triton.cdiv(V, rows_per_cta),)

        with torch.autocast(device_type="cuda", enabled=False):
            s_f = log_scale.float().reshape(1).contiguous()
            exp_s_1d = torch.exp(s_f.clamp(-4.0, 4.0))
            rms = torch.empty((V,), device=w_c.device, dtype=torch.float32)
            if mode == "unit_inv_sqrt_c":
                scale_1d = exp_s_1d * (0.5 / math.sqrt(float(C)))
                mean_rms_1d = scale_1d  # unused in unit mode
                _rownorm_unit_fwd_kernel[grid](
                    w_c,
                    scale_1d,
                    out,
                    rms,
                    V,
                    C=C,
                    EPS=1e-12,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
            elif mode == "mean_rms":
                _rownorm_rms_fwd_kernel[grid](
                    w_c,
                    rms,
                    V,
                    C=C,
                    EPS=1e-8,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
                mean_rms_1d = rms.mean().reshape(1)
                scale_1d = mean_rms_1d * exp_s_1d
                _rownorm_apply_scale_fwd_kernel[grid](
                    w_c,
                    rms,
                    scale_1d,
                    out,
                    V,
                    C=C,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_C=block_c,
                    num_warps=num_warps,
                )
            else:
                raise ValueError(f"Unsupported tied_lm_head_norm_mode: {mode!r}")

        ctx.empty = False
        ctx.mode = mode
        ctx.C = C
        ctx.block_c = block_c
        ctx.rows_per_cta = rows_per_cta
        ctx.num_warps = num_warps
        ctx.s_shape = log_scale.shape
        ctx.s_dtype = log_scale.dtype
        ctx.save_for_backward(w_c, rms, s_f, exp_s_1d, mean_rms_1d, scale_1d)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_dw = ctx.needs_input_grad[0]
        need_ds = ctx.needs_input_grad[1]
        if not need_dw and not need_ds:
            return None, None, None
        if ctx.empty:
            dw = (
                torch.zeros(ctx.w_shape, device=grad_out.device, dtype=ctx.w_dtype)
                if need_dw
                else None
            )
            ds = (
                torch.zeros(ctx.s_shape, device=grad_out.device, dtype=ctx.s_dtype)
                if need_ds
                else None
            )
            return dw, ds, None

        w_c, rms, s_f, exp_s_1d, mean_rms_1d, scale_1d = ctx.saved_tensors
        dy_c = grad_out.contiguous()
        V, C = w_c.shape
        num_blocks = triton.cdiv(V, ctx.rows_per_cta)
        grid = (num_blocks,)

        with torch.autocast(device_type="cuda", enabled=False):
            clamp_mask = ((s_f >= -4.0) & (s_f <= 4.0)).to(torch.float32)
            if ctx.mode == "unit_inv_sqrt_c":
                dw = torch.empty_like(w_c) if need_dw else w_c.new_empty(1)
                part_dot = torch.empty((num_blocks,), device=w_c.device, dtype=torch.float32)
                _rownorm_unit_bwd_kernel[grid](
                    w_c,
                    dy_c,
                    rms,
                    scale_1d,
                    dw,
                    part_dot,
                    V,
                    C=C,
                    WRITE_DW=need_dw,
                    ROWS_PER_CTA=ctx.rows_per_cta,
                    BLOCK_C=ctx.block_c,
                    num_warps=ctx.num_warps,
                )
                d_w_out = dw if need_dw else None
                if need_ds:
                    sum_d = part_dot.sum().reshape(1)
                    d_s_out = (sum_d * scale_1d * clamp_mask).to(ctx.s_dtype).reshape(ctx.s_shape)
                else:
                    d_s_out = None
                return d_w_out, d_s_out, None

            # mode == "mean_rms"
            dot_over_r = torch.empty((V,), device=w_c.device, dtype=torch.float32)
            _rownorm_mean_bwd_dot_kernel[grid](
                w_c,
                dy_c,
                rms,
                dot_over_r,
                V,
                C=C,
                ROWS_PER_CTA=ctx.rows_per_cta,
                BLOCK_C=ctx.block_c,
                num_warps=ctx.num_warps,
            )
            sum_d_1d = dot_over_r.sum().reshape(1)
            if need_ds:
                d_s_out = (sum_d_1d * scale_1d * clamp_mask).to(ctx.s_dtype).reshape(ctx.s_shape)
            else:
                d_s_out = None
            if need_dw:
                d_w_out = torch.empty_like(w_c)
                _rownorm_mean_bwd_dw_kernel[grid](
                    w_c,
                    dy_c,
                    rms,
                    dot_over_r,
                    exp_s_1d,
                    mean_rms_1d,
                    sum_d_1d,
                    d_w_out,
                    V,
                    C=C,
                    ROWS_PER_CTA=ctx.rows_per_cta,
                    BLOCK_C=ctx.block_c,
                    num_warps=ctx.num_warps,
                )
            else:
                d_w_out = None
            return d_w_out, d_s_out, None


def _fused_rownorm_tied_weight(
    weight: torch.Tensor,
    log_scale: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and weight.is_cuda
        and log_scale.is_cuda
        and weight.ndim == 2
        and weight.size(1) <= 1024
        and weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedRowNormTiedWeight.apply(weight, log_scale, mode)
    wf = weight.float()
    if mode == "unit_inv_sqrt_c":
        row_rms = wf.square().mean(dim=-1, keepdim=True).add(1e-12).sqrt()
        scale = (0.5 / math.sqrt(float(weight.size(-1)))) * torch.exp(
            log_scale.float().clamp(-4.0, 4.0)
        )
        return (wf * (scale / row_rms)).to(weight.dtype)
    if mode == "mean_rms":
        row_rms = wf.square().mean(dim=-1, keepdim=True).add(1e-8).sqrt()
        scale = row_rms.mean() * torch.exp(log_scale.float().clamp(-4.0, 4.0))
        return (wf * (scale / row_rms)).to(weight.dtype)
    raise ValueError(f"Unsupported tied_lm_head_norm_mode: {mode!r}")


class _FusedGroupedGateResidualLN(torch.autograd.Function):
    """Zero-spill, zero-atomic fused (sx*x + sd*2*sigmoid(g_h)*delta) + LayerNorm."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        delta: torch.Tensor,
        g_logits: torch.Tensor,
        weight: torch.Tensor | None,
        bias: torch.Tensor | None,
        eps: float,
        sx: torch.Tensor | None = None,
        sd: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x_c = x.contiguous()
        d_c = delta.contiguous()
        g_c = g_logits.contiguous()
        C = x_c.size(-1)
        H = g_c.size(-1)
        head_dim = C // H
        n_rows = x_c.numel() // C
        x_next_dtype = torch.promote_types(x_c.dtype, d_c.dtype)
        y_dtype = torch.float32 if _is_cuda_autocast_enabled() else x_next_dtype

        has_weight = weight is not None
        has_bias = bias is not None
        has_sx = sx is not None
        has_sd = sd is not None
        dummy = x_c.new_empty(1)
        w_c = weight.contiguous() if has_weight else dummy
        b_c = bias.contiguous() if has_bias else dummy
        sx_c = sx.contiguous().reshape(1) if has_sx else dummy
        sd_c = sd.contiguous().reshape(1) if has_sd else dummy

        x_next = torch.empty(x_c.shape, device=x_c.device, dtype=x_next_dtype)
        y = torch.empty(x_c.shape, device=x_c.device, dtype=y_dtype)
        mean = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=x_c.device, dtype=torch.float32)

        block_c = max(16, triton.next_power_of_2(C))
        if n_rows > 0:
            rows_per_block, nw = _ln_fwd_block_cfg(block_c)
            _grouped_gate_res_ln_fwd_kernel[(triton.cdiv(n_rows, rows_per_block),)](
                x_c,
                d_c,
                g_c,
                w_c,
                b_c,
                sx_c,
                sd_c,
                x_next,
                y,
                mean,
                rstd,
                n_rows,
                C=C,
                H=H,
                HEAD_DIM=head_dim,
                eps=float(eps),
                HAS_WEIGHT=has_weight,
                HAS_BIAS=has_bias,
                HAS_SX=has_sx,
                HAS_SD=has_sd,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=block_c,
                num_warps=nw,
            )

        ctx.set_materialize_grads(False)
        ctx.orig_shape = x_c.shape
        ctx.g_shape = g_c.shape
        ctx.H = H
        ctx.head_dim = head_dim
        ctx.has_weight = has_weight
        ctx.has_bias = has_bias
        ctx.has_sx = has_sx
        ctx.has_sd = has_sd
        ctx.block_c = block_c
        ctx.x_dtype = x_c.dtype
        ctx.d_dtype = d_c.dtype
        ctx.g_dtype = g_c.dtype
        ctx.x_next_dtype = x_next_dtype
        ctx.w_dtype = weight.dtype if has_weight else torch.float32
        ctx.b_dtype = bias.dtype if has_bias else torch.float32
        ctx.sx_dtype = sx.dtype if has_sx else torch.float32
        ctx.sd_dtype = sd.dtype if has_sd else torch.float32
        ctx.sx_shape = sx.shape if has_sx else ()
        ctx.sd_shape = sd.shape if has_sd else ()

        ctx.save_for_backward(x_c, d_c, g_c, w_c, sx_c, sd_c, mean, rstd)
        return x_next, y

    @staticmethod
    def backward(ctx, grad_x_next: torch.Tensor | None, grad_y: torch.Tensor | None):
        if grad_x_next is None and grad_y is None:
            return None, None, None, None, None, None, None, None

        x_c, d_c, g_c, w_c, sx_c, sd_c, mean, rstd = ctx.saved_tensors
        orig_shape = ctx.orig_shape
        C = orig_shape[-1]
        H = ctx.H
        head_dim = ctx.head_dim
        n_rows = x_c.numel() // C
        device = x_c.device

        compute_dsx = ctx.has_sx and ctx.needs_input_grad[6]
        compute_dsd = ctx.has_sd and ctx.needs_input_grad[7]

        if grad_y is None:
            if n_rows == 0:
                dx = torch.empty(orig_shape, device=device, dtype=ctx.x_dtype) if ctx.needs_input_grad[0] else None
                dd = torch.empty(orig_shape, device=device, dtype=ctx.d_dtype) if ctx.needs_input_grad[1] else None
                dg = torch.empty(ctx.g_shape, device=device, dtype=ctx.g_dtype) if ctx.needs_input_grad[2] else None
                dsx = torch.zeros(ctx.sx_shape, device=device, dtype=ctx.sx_dtype) if compute_dsx else None
                dsd = torch.zeros(ctx.sd_shape, device=device, dtype=ctx.sd_dtype) if compute_dsd else None
                return dx, dd, dg, None, None, None, dsx, dsd
            gn = grad_x_next.float()
            sg = torch.sigmoid(g_c.float())
            fg = 2.0 * sg
            fg_exp = fg.unsqueeze(-1).expand(*g_c.shape[:-1], H, head_dim).reshape(orig_shape)
            sx_f = sx_c.float() if ctx.has_sx else 1.0
            sd_f = sd_c.float() if ctx.has_sd else 1.0
            dx = (gn * sx_f).to(ctx.x_dtype) if ctx.needs_input_grad[0] else None
            dd = (gn * sd_f * fg_exp).to(ctx.d_dtype) if ctx.needs_input_grad[1] else None
            if ctx.needs_input_grad[2]:
                dg_elem = (gn * d_c.float() * sd_f).view(*g_c.shape[:-1], H, head_dim).sum(dim=-1)
                dg = (dg_elem * fg * (1.0 - sg)).to(ctx.g_dtype)
            else:
                dg = None
            dsx = (gn * x_c.float()).sum(dtype=torch.float32).reshape(ctx.sx_shape).to(ctx.sx_dtype) if compute_dsx else None
            dsd = (gn * fg_exp * d_c.float()).sum(dtype=torch.float32).reshape(ctx.sd_shape).to(ctx.sd_dtype) if compute_dsd else None
            return dx, dd, dg, None, None, None, dsx, dsd

        has_dx_next = grad_x_next is not None
        dummy = x_c.new_empty(1)
        dy_c = grad_y.contiguous()
        dx_next_c = grad_x_next.contiguous() if has_dx_next else dummy

        dx = torch.empty(orig_shape, device=device, dtype=ctx.x_dtype)
        dd = torch.empty(orig_shape, device=device, dtype=ctx.d_dtype)
        dg = torch.empty(ctx.g_shape, device=device, dtype=ctx.g_dtype)

        if n_rows > 0:
            rows_per_block, nw = _ln_bwd_block_cfg(n_rows, ctx.block_c)
            if ctx.block_c >= 512:
                nw = max(nw, 8)
            num_blocks = triton.cdiv(n_rows, rows_per_block)
            part_dw = torch.empty((num_blocks, C), device=device, dtype=torch.float32) if ctx.has_weight else dummy
            part_db = torch.empty((num_blocks, C), device=device, dtype=torch.float32) if ctx.has_bias else dummy
            part_dsx = torch.empty((num_blocks,), device=device, dtype=torch.float32) if compute_dsx else dummy
            part_dsd = torch.empty((num_blocks,), device=device, dtype=torch.float32) if compute_dsd else dummy
            x_next_dtype_code = 1 if ctx.x_next_dtype == torch.bfloat16 else (2 if ctx.x_next_dtype == torch.float16 else 0)
            _grouped_gate_res_ln_bwd_kernel[(num_blocks,)](
                x_c,
                d_c,
                g_c,
                w_c,
                sx_c,
                sd_c,
                mean,
                rstd,
                dy_c,
                dx_next_c,
                dx,
                dd,
                dg,
                part_dw,
                part_db,
                part_dsx,
                part_dsd,
                n_rows,
                C=C,
                H=H,
                HEAD_DIM=head_dim,
                X_NEXT_DTYPE_CODE=x_next_dtype_code,
                HAS_WEIGHT=ctx.has_weight,
                HAS_BIAS=ctx.has_bias,
                HAS_DX_NEXT=has_dx_next,
                HAS_SX=ctx.has_sx,
                HAS_SD=ctx.has_sd,
                COMPUTE_DSX=compute_dsx,
                COMPUTE_DSD=compute_dsd,
                ROWS_PER_BLOCK=rows_per_block,
                BLOCK_C=ctx.block_c,
                num_warps=nw,
            )
            dw = part_dw.sum(dim=0).to(ctx.w_dtype) if (ctx.has_weight and ctx.needs_input_grad[3]) else None
            db = part_db.sum(dim=0).to(ctx.b_dtype) if (ctx.has_bias and ctx.needs_input_grad[4]) else None
            dsx = part_dsx.sum().reshape(ctx.sx_shape).to(ctx.sx_dtype) if compute_dsx else None
            dsd = part_dsd.sum().reshape(ctx.sd_shape).to(ctx.sd_dtype) if compute_dsd else None
        else:
            dw = torch.zeros((C,), device=device, dtype=ctx.w_dtype) if (ctx.has_weight and ctx.needs_input_grad[3]) else None
            db = torch.zeros((C,), device=device, dtype=ctx.b_dtype) if (ctx.has_bias and ctx.needs_input_grad[4]) else None
            dsx = torch.zeros(ctx.sx_shape, device=device, dtype=ctx.sx_dtype) if compute_dsx else None
            dsd = torch.zeros(ctx.sd_shape, device=device, dtype=ctx.sd_dtype) if compute_dsd else None

        return (
            dx if ctx.needs_input_grad[0] else None,
            dd if ctx.needs_input_grad[1] else None,
            dg if ctx.needs_input_grad[2] else None,
            dw,
            db,
            None,
            dsx,
            dsd,
        )


def _grouped_gate_scaled_residual_add(
    x: torch.Tensor,
    delta: torch.Tensor,
    g_logits: torch.Tensor,
    sx: torch.Tensor | None,
    sd: torch.Tensor | None,
) -> torch.Tensor:
    H = g_logits.size(-1)
    head_dim = delta.size(-1) // H
    fg = (2.0 * torch.sigmoid(g_logits.float())).to(delta.dtype)
    gated = (delta.view(*delta.shape[:-1], H, head_dim) * fg.unsqueeze(-1)).reshape_as(delta)
    return _scaled_residual_add(x, gated, sx, sd)


def _fused_grouped_gate_residual_layernorm(
    x: torch.Tensor,
    delta: torch.Tensor,
    g_logits: torch.Tensor,
    weight: torch.Tensor | None,
    bias: torch.Tensor | None,
    eps: float,
    sx: torch.Tensor | None = None,
    sd: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    C = x.size(-1)
    H = g_logits.size(-1)
    head_dim = C // H if (H > 0 and C % H == 0) else 0
    if (
        _HAS_TRITON
        and x.is_cuda
        and delta.is_cuda
        and g_logits.is_cuda
        and x.shape == delta.shape
        and g_logits.shape[:-1] == x.shape[:-1]
        and head_dim > 0
        and C <= 4096
        and (C & (C - 1)) == 0
        and (H & (H - 1)) == 0
        and (head_dim & (head_dim - 1)) == 0
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and delta.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and g_logits.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and (weight is None or weight.is_cuda)
        and (bias is None or bias.is_cuda)
        and (sx is None or (sx.is_cuda and sx.numel() == 1))
        and (sd is None or (sd.is_cuda and sd.numel() == 1))
    ):
        return _FusedGroupedGateResidualLN.apply(x, delta, g_logits, weight, bias, float(eps), sx, sd)
    x_next = _grouped_gate_scaled_residual_add(x, delta, g_logits, sx, sd)
    y_norm = F.layer_norm(x_next, (C,), weight, bias, eps)
    return x_next, y_norm


class _FusedEcLogLayerNorm(torch.autograd.Function):
    """Zero-spill, zero-atomic fused log1p(clamp(e_hit, 0)) + cat(c_hc) + LayerNorm."""

    @staticmethod
    def forward(ctx, cur_ec: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float) -> torch.Tensor:
        ec_c = cur_ec.contiguous()
        w_c = weight.contiguous()
        b_c = bias.contiguous()
        E = ec_c.size(-1)
        half_e = E // 2
        n_rows = ec_c.numel() // E
        out = torch.empty_like(ec_c)
        mean = torch.empty((n_rows,), device=ec_c.device, dtype=torch.float32)
        rstd = torch.empty((n_rows,), device=ec_c.device, dtype=torch.float32)
        block_e = max(16, triton.next_power_of_2(E))
        rows_per_cta = 16 if block_e <= 32 else 8
        if n_rows > 0:
            _ec_log_ln_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                ec_c,
                w_c,
                b_c,
                out,
                mean,
                rstd,
                n_rows,
                E=E,
                HALF_E=half_e,
                eps=float(eps),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_E=block_e,
                num_warps=4,
            )
        ctx.block_e = block_e
        ctx.half_e = half_e
        ctx.w_dtype = weight.dtype
        ctx.b_dtype = bias.dtype
        ctx.save_for_backward(ec_c, w_c, mean, rstd)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None, None
        ec_c, w_c, mean, rstd = ctx.saved_tensors
        E = ec_c.size(-1)
        n_rows = ec_c.numel() // E
        dy_c = grad_out.contiguous()
        d_ec = torch.empty_like(ec_c)
        if n_rows == 0:
            dw = torch.zeros((E,), device=ec_c.device, dtype=ctx.w_dtype) if ctx.needs_input_grad[1] else None
            db = torch.zeros((E,), device=ec_c.device, dtype=ctx.b_dtype) if ctx.needs_input_grad[2] else None
            return d_ec if ctx.needs_input_grad[0] else None, dw, db, None

        block_e = ctx.block_e
        step_rows = 16 if block_e <= 32 else 8
        rows_per_block = 256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        num_blocks = triton.cdiv(n_rows, rows_per_block)
        part_dw = torch.empty((num_blocks, E), device=ec_c.device, dtype=torch.float32)
        part_db = torch.empty((num_blocks, E), device=ec_c.device, dtype=torch.float32)
        _ec_log_ln_bwd_kernel[(num_blocks,)](
            ec_c,
            w_c,
            mean,
            rstd,
            dy_c,
            d_ec,
            part_dw,
            part_db,
            n_rows,
            E=E,
            HALF_E=ctx.half_e,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )
        dw = part_dw.sum(dim=0).to(ctx.w_dtype) if ctx.needs_input_grad[1] else None
        db = part_db.sum(dim=0).to(ctx.b_dtype) if ctx.needs_input_grad[2] else None
        return d_ec if ctx.needs_input_grad[0] else None, dw, db, None


def _fused_ec_log_layernorm(
    cur_ec: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    E = cur_ec.size(-1)
    if (
        _HAS_TRITON
        and cur_ec.is_cuda
        and weight.is_cuda
        and bias.is_cuda
        and E % 2 == 0
        and E <= 256
        and cur_ec.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedEcLogLayerNorm.apply(cur_ec, weight, bias, float(eps))
    half_e = E // 2
    e_log = torch.log1p(cur_ec[..., :half_e].float().clamp(min=0.0))
    ec_raw = torch.cat((e_log, cur_ec[..., half_e:].float()), dim=-1)
    return F.layer_norm(ec_raw, (E,), weight.float(), bias.float(), eps).to(cur_ec.dtype)


class _FusedDynEcBusStep(torch.autograd.Function):
    """Zero-spill, zero-atomic dynamic ec_bus EMA + [ec_norm, next_bus] pack."""

    @staticmethod
    def forward(
        ctx,
        prev_bus: torch.Tensor,
        ec_norm: torch.Tensor,
        alpha_base: torch.Tensor,
        alpha_dyn: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        pb_c = prev_bus.contiguous()
        ce_c = ec_norm.contiguous()
        ab_c = alpha_base.contiguous()
        ad_c = alpha_dyn.contiguous()
        B, T, E = ce_c.shape
        n_rows = B * T
        next_bus = torch.empty_like(ce_c)
        next_ec_in = torch.empty((B, T, 2 * E), device=ce_c.device, dtype=ce_c.dtype)
        block_e = max(16, triton.next_power_of_2(E))
        rows_per_cta = 16 if block_e <= 32 else 8
        if n_rows > 0:
            _dyn_ec_bus_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                pb_c,
                ce_c,
                ab_c,
                ad_c,
                next_bus,
                next_ec_in,
                n_rows,
                E=E,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_E=block_e,
                num_warps=4,
            )
        ctx.block_e = block_e
        ctx.ab_dtype = alpha_base.dtype
        ctx.ad_dtype = alpha_dyn.dtype
        ctx.save_for_backward(pb_c, ce_c, ab_c, ad_c)
        return next_bus, next_ec_in

    @staticmethod
    def backward(ctx, grad_next_bus: torch.Tensor | None, grad_next_ec_in: torch.Tensor | None):
        if grad_next_bus is None and grad_next_ec_in is None:
            return None, None, None, None
        pb_c, ce_c, ab_c, ad_c = ctx.saved_tensors
        B, T, E = ce_c.shape
        n_rows = B * T
        if n_rows == 0:
            return (
                torch.empty_like(pb_c),
                torch.empty_like(ce_c),
                torch.zeros_like(ab_c, dtype=ctx.ab_dtype),
                torch.empty_like(ad_c, dtype=ctx.ad_dtype),
            )
        has_gnb = grad_next_bus is not None
        has_gecin = grad_next_ec_in is not None
        dummy = ce_c.new_empty(1)
        gnb_c = grad_next_bus.contiguous() if has_gnb else dummy
        gecin_c = grad_next_ec_in.contiguous() if has_gecin else dummy
        d_pb = torch.empty_like(pb_c)
        d_ce = torch.empty_like(ce_c)
        d_ad = torch.empty_like(ad_c)
        block_e = ctx.block_e
        step_rows = 16 if block_e <= 32 else 8
        rows_per_block = 256 if n_rows >= 256 else max(step_rows, triton.next_power_of_2(max(n_rows, 1)))
        num_blocks = triton.cdiv(n_rows, rows_per_block)
        part_dab = torch.empty((num_blocks, E), device=ce_c.device, dtype=torch.float32)
        _dyn_ec_bus_bwd_kernel[(num_blocks,)](
            pb_c,
            ce_c,
            ab_c,
            ad_c,
            gnb_c,
            gecin_c,
            d_pb,
            d_ce,
            d_ad,
            part_dab,
            n_rows,
            E=E,
            HAS_GNB=has_gnb,
            HAS_GECIN=has_gecin,
            ROWS_PER_BLOCK=rows_per_block,
            STEP_ROWS=step_rows,
            BLOCK_E=block_e,
            num_warps=4,
        )
        d_ab = part_dab.sum(dim=0).to(ctx.ab_dtype)
        return d_pb, d_ce, d_ab, d_ad


def _fused_dyn_ec_bus_step(
    prev_bus: torch.Tensor,
    ec_norm: torch.Tensor,
    alpha_base: torch.Tensor,
    alpha_dyn: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if (
        _HAS_TRITON
        and prev_bus.is_cuda
        and ec_norm.is_cuda
        and alpha_base.is_cuda
        and alpha_dyn.is_cuda
        and prev_bus.shape == ec_norm.shape
        and alpha_dyn.shape == ec_norm.shape
        and prev_bus.dtype == ec_norm.dtype
        and ec_norm.size(-1) <= 256
        and ec_norm.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedDynEcBusStep.apply(prev_bus, ec_norm, alpha_base, alpha_dyn)
    a_dyn = torch.sigmoid(alpha_base.float() + alpha_dyn.float())
    next_bus = (a_dyn * ec_norm.float() + (1.0 - a_dyn) * prev_bus.float()).to(ec_norm.dtype)
    next_ec_in = torch.cat((ec_norm, next_bus), dim=-1)
    return next_bus, next_ec_in


class _FusedDynamicLogitTempScale(torch.autograd.Function):
    """Zero-spill, zero-atomic 1-pass tokenwise x * exp(bound * tanh(t_raw))."""

    @staticmethod
    def forward(ctx, x: torch.Tensor, t_raw: torch.Tensor, bound: float) -> torch.Tensor:
        x_c = x.contiguous()
        t_c = t_raw.contiguous()
        C = x_c.size(-1)
        n_rows = x_c.numel() // C
        out = torch.empty_like(x_c)
        block_c = max(16, triton.next_power_of_2(C))
        rows_per_cta, nw = _rownorm_block_cfg(block_c)
        if n_rows > 0:
            _dyn_temp_scale_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                x_c,
                t_c.view(n_rows),
                out,
                n_rows,
                C=C,
                BOUND=float(bound),
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_C=block_c,
                num_warps=nw,
            )
        ctx.bound = float(bound)
        ctx.block_c = block_c
        ctx.rows_per_cta = rows_per_cta
        ctx.num_warps = nw
        ctx.t_shape = t_c.shape
        ctx.save_for_backward(x_c, t_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None
        x_c, t_c = ctx.saved_tensors
        C = x_c.size(-1)
        n_rows = x_c.numel() // C
        dy_c = grad_out.contiguous()
        dx = torch.empty_like(x_c)
        dt = torch.empty(ctx.t_shape, device=t_c.device, dtype=t_c.dtype)
        if n_rows > 0:
            _dyn_temp_scale_bwd_kernel[(triton.cdiv(n_rows, ctx.rows_per_cta),)](
                x_c,
                t_c.view(n_rows),
                dy_c,
                dx,
                dt.view(n_rows),
                n_rows,
                C=C,
                BOUND=ctx.bound,
                ROWS_PER_CTA=ctx.rows_per_cta,
                BLOCK_C=ctx.block_c,
                num_warps=ctx.num_warps,
            )
        return (
            dx if ctx.needs_input_grad[0] else None,
            dt if ctx.needs_input_grad[1] else None,
            None,
        )


def _fused_dynamic_logit_temp_scale(
    x: torch.Tensor,
    t_raw: torch.Tensor,
    bound: float,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and x.is_cuda
        and t_raw.is_cuda
        and x.size(-1) <= 4096
        and t_raw.shape[:-1] == x.shape[:-1]
        and t_raw.size(-1) == 1
        and x.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and t_raw.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedDynamicLogitTempScale.apply(x, t_raw, float(bound))
    tau = torch.exp(float(bound) * torch.tanh(t_raw.float())).to(x.dtype)
    return x * tau


class _FusedDualAnchorBlend(torch.autograd.Function):
    """Zero-spill, zero-atomic 1-pass dual-anchor value residual blend: v0 + tanh(g) * (vp - v0)."""

    @staticmethod
    def forward(ctx, v0: torch.Tensor, vp: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        v0_c = v0.contiguous()
        vp_c = vp.contiguous()
        g_c = g.contiguous()
        D = v0_c.size(-1)
        n_rows = v0_c.numel() // D
        out = torch.empty_like(v0_c)
        block_d = max(16, triton.next_power_of_2(D))
        rows_per_cta = 8 if block_d <= 128 else (4 if block_d <= 256 else 2)
        nw = 4 if block_d <= 512 else 8
        if n_rows > 0:
            _dual_anchor_blend_fwd_kernel[(triton.cdiv(n_rows, rows_per_cta),)](
                v0_c,
                vp_c,
                g_c.view(n_rows),
                out,
                n_rows,
                D=D,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_D=block_d,
                num_warps=nw,
            )
        ctx.block_d = block_d
        ctx.rows_per_cta = rows_per_cta
        ctx.num_warps = nw
        ctx.g_shape = g_c.shape
        ctx.save_for_backward(v0_c, vp_c, g_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if grad_out is None:
            return None, None, None
        v0_c, vp_c, g_c = ctx.saved_tensors
        D = v0_c.size(-1)
        n_rows = v0_c.numel() // D
        dy_c = grad_out.contiguous()
        dv0 = torch.empty_like(v0_c)
        dvp = torch.empty_like(vp_c)
        dg = torch.empty(ctx.g_shape, device=g_c.device, dtype=g_c.dtype)
        if n_rows > 0:
            _dual_anchor_blend_bwd_kernel[(triton.cdiv(n_rows, ctx.rows_per_cta),)](
                v0_c,
                vp_c,
                g_c.view(n_rows),
                dy_c,
                dv0,
                dvp,
                dg.view(n_rows),
                n_rows,
                D=D,
                ROWS_PER_CTA=ctx.rows_per_cta,
                BLOCK_D=ctx.block_d,
                num_warps=ctx.num_warps,
            )
        return (
            dv0 if ctx.needs_input_grad[0] else None,
            dvp if ctx.needs_input_grad[1] else None,
            dg if ctx.needs_input_grad[2] else None,
        )


def _fused_dual_anchor_blend(
    v0: torch.Tensor,
    vp: torch.Tensor,
    g: torch.Tensor,
) -> torch.Tensor:
    if (
        _HAS_TRITON
        and v0.is_cuda
        and vp.is_cuda
        and g.is_cuda
        and v0.shape == vp.shape
        and g.shape == v0.shape[:-1]
        and v0.size(-1) <= 1024
        and v0.dtype == vp.dtype
        and v0.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and g.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedDualAnchorBlend.apply(v0, vp, g)
    gp = torch.tanh(g.float()).unsqueeze(-1)
    return (v0.float() + gp * (vp.float() - v0.float())).to(v0.dtype)

try:
    from transformers import PretrainedConfig
except ImportError:
    class PretrainedConfig:
        """Minimal fallback when transformers is not installed."""

        model_type: str = ""

        def __init__(self, **kwargs):
            for key, value in kwargs.items():
                setattr(self, key, value)

        def to_dict(self) -> dict[str, Any]:
            return {**self.__dict__, "model_type": self.model_type}

        @classmethod
        def from_dict(cls, config_dict: dict[str, Any], **kwargs):
            data = dict(config_dict)
            data.pop("model_type", None)
            data.update(kwargs)
            return cls(**data)

        def save_pretrained(self, save_directory: str | Path):
            path = Path(save_directory)
            path.mkdir(parents=True, exist_ok=True)
            (path / "config.json").write_text(
                json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )

        @classmethod
        def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs):
            path = Path(pretrained_model_name_or_path)
            if path.is_dir():
                path = path / "config.json"
            return cls.from_dict(json.loads(path.read_text(encoding="utf-8")), **kwargs)

from .utils import DenseSwiGLU, Mixer
from .utils.causalKernelMixer import _fused_ec_bus_step


def _validate_positive_int(name: str, value: Any):
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _validate_non_negative_int(name: str, value: Any):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")


def _validate_positive_float(name: str, value: Any):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a positive finite number, got {value!r}")


class IrisConfig(PretrainedConfig):
    """Configuration for Iris models (defaults match Iris-1C-v3 Multi-Slot Iris + GPT-2 tokenizer)."""

    model_type = "iris"

    def __init__(
        self,
        # GPT-2 tokenizer settings (tiktoken / HF GPT2TokenizerFast)
        vocab_size: int = 50257,
        bos_token_id: int = 50256,
        eos_token_id: int = 50256,
        pad_token_id: int | None = None,
        tie_word_embeddings: bool = True,
        # Core architecture (defaults match Iris-1C-v3 Plan 1 ~147.8M)
        hidden_size: int | None = None,
        num_hidden_layers: int | None = None,
        expansion: int = 1,
        mixer_dim: int | None = None,
        num_attention_heads: int | None = None,
        head_dim: int | None = None,
        num_slots: int = 64,
        intermediate_size: int | None = None,
        local_kernel_size: int = 4,
        kernel_size: int = 129,  # Legacy metadata only; causal conv uses local_kernel_size
        max_position_embeddings: int = 1024,
        layer_norm_epsilon: float = 1e-5,
        initializer_range: float = 0.02,
        # Dropout & loss
        embd_pdrop: float = 0.0,
        resid_pdrop: float = 0.0,
        ce_chunk_size: int = 256,
        # Mixer / Block architecture options
        readout_mode: str = "read_before_write",
        gate_granularity: str = "head",
        use_retention_prior: bool = True,
        retention_prior_mode: str = "uniform",
        use_norm_after_embedding: bool = True,
        state_norm_eps: float = 0.25,
        decay_lora_rank: int = 64,
        out_gate_rank: int = 128,
        value_gate_rank: int = 32,
        use_value_residual: bool = True,
        use_write_strength: bool = True,
        use_slot_erase: bool = False,
        ffn_taper_ratio: float = 0.0,
        # Iris-1C-v5 opt-in pure-Iris enhancements (all default False for v3/v4 compatibility)
        use_bandsplit_conv: bool = False,
        use_kernel_slot_bias: bool = False,
        use_h47_sparse_coupled_erase: bool = False,
        use_short_dc_scan: bool = False,
        use_state_aware_out_gate: bool = False,
        # Iris-1C-v6 opt-in pure-Iris enhancements (all default False / 1.0 for v3/v4/v5 compatibility)
        use_decoupled_residual_stream: bool = False,
        residual_x_init: float = 1.0,
        use_content_aware_write_erase: bool = False,
        # Iris-1C-v7 opt-in pure-Iris enhancements (all default False / "head" for v3..v6 compatibility)
        use_coord_content_gate: bool = False,
        coord_content_gate_mode: str = "head",
        use_dual_key_softerase: bool = False,
        # Iris-1C-v8 opt-in pure-Iris enhancements (all default False for v3..v7 compatibility)
        use_h47_steep_shifted_erase: bool = False,
        use_lm_head_bias: bool = False,
        use_agree_sym_skips: bool = False,
        use_cross_layer_control_bus: bool = False,
        use_ec_cumulative_bus: bool = False,
        use_leaky_silu_slot: bool = False,
        # Iris-1C-v9 opt-in pure-Iris enhancements (all default off/legacy for v3..v8 compatibility)
        tied_lm_head_norm_mode: str = "none",
        we_init_mode: str = "rwkv7_1e4",
        use_pre_head_adapter: bool = False,
        use_prev_og_to_decay_vg: bool = False,
        use_h47_leaky_silu_slot: bool = False,
        # Iris-1C-v10 opt-in pure-Iris enhancements (all default off/legacy for v3..v9 compatibility)
        use_ffn_res_gate: bool = False,
        use_normed_dynamic_ec_bus: bool = False,
        use_dynamic_logit_temp: bool = False,
        dynamic_logit_temp_bound: float = 1.0,
        stacked_head_mlp_rank: int = 0,
        # Iris-1C-v11 opt-in pure-Iris enhancements (all default False for v3..v10 compatibility)
        use_dual_anchor_value_residual: bool = False,
        use_h47_antijensen_decay: bool = False,
        # Compatibility aliases used in Iris configs/scripts
        n_embd: int | None = None,
        n_layer: int | None = None,
        num_groups: int | None = None,
        group_dim: int | None = None,
        dense_inner: int | None = None,
        **kwargs,
    ):
        # Resolve HuggingFace-style names and Iris repo aliases consistently.
        resolved_hidden = hidden_size if hidden_size is not None else (n_embd if n_embd is not None else 512)
        if hidden_size is not None and n_embd is not None and hidden_size != n_embd:
            raise ValueError(f"Conflicting hidden_size ({hidden_size}) and n_embd ({n_embd})")

        resolved_layers = (
            num_hidden_layers if num_hidden_layers is not None else (n_layer if n_layer is not None else 26)
        )
        if num_hidden_layers is not None and n_layer is not None and num_hidden_layers != n_layer:
            raise ValueError(f"Conflicting num_hidden_layers ({num_hidden_layers}) and n_layer ({n_layer})")

        resolved_heads = (
            num_attention_heads
            if num_attention_heads is not None
            else (num_groups if num_groups is not None else 8)
        )
        if num_attention_heads is not None and num_groups is not None and num_attention_heads != num_groups:
            raise ValueError(f"Conflicting num_attention_heads ({num_attention_heads}) and num_groups ({num_groups})")

        resolved_inter = (
            intermediate_size
            if intermediate_size is not None
            else (dense_inner if dense_inner is not None else 4 * resolved_hidden)
        )
        if intermediate_size is not None and dense_inner is not None and intermediate_size != dense_inner:
            raise ValueError(f"Conflicting intermediate_size ({intermediate_size}) and dense_inner ({dense_inner})")

        resolved_mixer_dim = resolved_hidden * expansion if mixer_dim is None else mixer_dim
        if resolved_mixer_dim != resolved_hidden * expansion:
            raise ValueError(
                f"mixer_dim ({resolved_mixer_dim}) must equal hidden_size * expansion "
                f"({resolved_hidden * expansion})"
            )
        if resolved_mixer_dim % resolved_heads != 0:
            raise ValueError(
                f"mixer_dim ({resolved_mixer_dim}) must be divisible by num_attention_heads ({resolved_heads})"
            )

        expected_head_dim = resolved_mixer_dim // resolved_heads
        resolved_head_dim = head_dim if head_dim is not None else (group_dim if group_dim is not None else expected_head_dim)
        if resolved_head_dim != expected_head_dim:
            raise ValueError(
                f"head_dim ({resolved_head_dim}) must equal mixer_dim // num_attention_heads ({expected_head_dim})"
            )

        for name, val in (
            ("vocab_size", vocab_size),
            ("hidden_size", resolved_hidden),
            ("num_hidden_layers", resolved_layers),
            ("expansion", expansion),
            ("mixer_dim", resolved_mixer_dim),
            ("num_attention_heads", resolved_heads),
            ("head_dim", resolved_head_dim),
            ("num_slots", num_slots),
            ("intermediate_size", resolved_inter),
            ("local_kernel_size", local_kernel_size),
            ("max_position_embeddings", max_position_embeddings),
            ("ce_chunk_size", ce_chunk_size),
        ):
            _validate_positive_int(name, val)

        if readout_mode not in ("read_before_write", "read_after_write"):
            raise ValueError("readout_mode must be 'read_before_write' or 'read_after_write'")
        if gate_granularity not in ("head", "element"):
            raise ValueError("gate_granularity must be 'head' or 'element'")
        if num_slots > 1 and gate_granularity != "head":
            raise ValueError("gate_granularity must be 'head' when num_slots > 1")
        if retention_prior_mode not in ("uniform", "head_stratified"):
            raise ValueError("retention_prior_mode must be 'uniform' or 'head_stratified'")
        _validate_positive_float("state_norm_eps", state_norm_eps)
        _validate_non_negative_int("decay_lora_rank", decay_lora_rank)
        _validate_non_negative_int("out_gate_rank", out_gate_rank)
        if not isinstance(use_value_residual, bool):
            raise ValueError(f"use_value_residual must be a bool, got {use_value_residual!r}")
        if not isinstance(use_write_strength, bool):
            raise ValueError(f"use_write_strength must be a bool, got {use_write_strength!r}")
        if not isinstance(use_slot_erase, bool):
            raise ValueError(f"use_slot_erase must be a bool, got {use_slot_erase!r}")
        if use_slot_erase and (num_slots == 1 or not use_write_strength):
            raise ValueError("use_slot_erase=True requires num_slots > 1 and use_write_strength=True")
        if (
            isinstance(ffn_taper_ratio, bool)
            or not isinstance(ffn_taper_ratio, (int, float))
            or not math.isfinite(ffn_taper_ratio)
            or not (0.0 <= ffn_taper_ratio <= 0.75)
        ):
            raise ValueError(
                f"ffn_taper_ratio must be a finite number in [0.0, 0.75], got {ffn_taper_ratio!r}"
            )
        if use_value_residual:
            _validate_positive_int("value_gate_rank", value_gate_rank)
        else:
            _validate_non_negative_int("value_gate_rank", value_gate_rank)
        for flag_name, flag_val in (
            ("use_bandsplit_conv", use_bandsplit_conv),
            ("use_kernel_slot_bias", use_kernel_slot_bias),
            ("use_h47_sparse_coupled_erase", use_h47_sparse_coupled_erase),
            ("use_short_dc_scan", use_short_dc_scan),
            ("use_state_aware_out_gate", use_state_aware_out_gate),
            ("use_decoupled_residual_stream", use_decoupled_residual_stream),
            ("use_content_aware_write_erase", use_content_aware_write_erase),
            ("use_coord_content_gate", use_coord_content_gate),
            ("use_dual_key_softerase", use_dual_key_softerase),
            ("use_h47_steep_shifted_erase", use_h47_steep_shifted_erase),
            ("use_lm_head_bias", use_lm_head_bias),
            ("use_agree_sym_skips", use_agree_sym_skips),
            ("use_cross_layer_control_bus", use_cross_layer_control_bus),
            ("use_ec_cumulative_bus", use_ec_cumulative_bus),
            ("use_leaky_silu_slot", use_leaky_silu_slot),
            ("use_pre_head_adapter", use_pre_head_adapter),
            ("use_prev_og_to_decay_vg", use_prev_og_to_decay_vg),
            ("use_h47_leaky_silu_slot", use_h47_leaky_silu_slot),
            ("use_ffn_res_gate", use_ffn_res_gate),
            ("use_normed_dynamic_ec_bus", use_normed_dynamic_ec_bus),
            ("use_dynamic_logit_temp", use_dynamic_logit_temp),
            ("use_dual_anchor_value_residual", use_dual_anchor_value_residual),
            ("use_h47_antijensen_decay", use_h47_antijensen_decay),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}")
        _validate_non_negative_int("stacked_head_mlp_rank", stacked_head_mlp_rank)
        if (
            isinstance(dynamic_logit_temp_bound, bool)
            or not isinstance(dynamic_logit_temp_bound, (int, float))
            or not math.isfinite(dynamic_logit_temp_bound)
            or not (0.0 < float(dynamic_logit_temp_bound) <= 4.0)
        ):
            raise ValueError(
                "dynamic_logit_temp_bound must be a finite number in (0.0, 4.0], "
                f"got {dynamic_logit_temp_bound!r}"
            )
        if use_ffn_res_gate and not use_cross_layer_control_bus:
            raise ValueError("use_ffn_res_gate=True requires use_cross_layer_control_bus=True")
        if use_normed_dynamic_ec_bus and (not use_ec_cumulative_bus or not use_cross_layer_control_bus):
            raise ValueError(
                "use_normed_dynamic_ec_bus=True requires use_ec_cumulative_bus=True "
                "and use_cross_layer_control_bus=True"
            )
        if stacked_head_mlp_rank > 0 and not use_pre_head_adapter:
            raise ValueError("stacked_head_mlp_rank > 0 requires use_pre_head_adapter=True")
        if use_dual_anchor_value_residual and (not use_value_residual or num_slots == 1):
            raise ValueError(
                "use_dual_anchor_value_residual=True requires use_value_residual=True and num_slots > 1"
            )
        if use_h47_antijensen_decay and (
            not use_retention_prior
            or retention_prior_mode != "head_stratified"
            or num_slots == 1
            or resolved_heads < 2
            or resolved_heads % 2 != 0
            or not use_h47_sparse_coupled_erase
        ):
            raise ValueError(
                "use_h47_antijensen_decay=True requires use_retention_prior=True, "
                "retention_prior_mode='head_stratified', num_slots > 1, even num_attention_heads >= 2, "
                "and use_h47_sparse_coupled_erase=True"
            )
        if tied_lm_head_norm_mode not in ("none", "unit_inv_sqrt_c", "mean_rms"):
            raise ValueError(
                "tied_lm_head_norm_mode must be 'none', 'unit_inv_sqrt_c', or 'mean_rms', "
                f"got {tied_lm_head_norm_mode!r}"
            )
        if tied_lm_head_norm_mode != "none" and not tie_word_embeddings:
            raise ValueError("tied_lm_head_norm_mode != 'none' requires tie_word_embeddings=True")
        if we_init_mode not in ("rwkv7_1e4", "std_inv_sqrt_c"):
            raise ValueError(
                f"we_init_mode must be 'rwkv7_1e4' or 'std_inv_sqrt_c', got {we_init_mode!r}"
            )
        if use_prev_og_to_decay_vg and not use_cross_layer_control_bus:
            raise ValueError(
                "use_prev_og_to_decay_vg=True requires use_cross_layer_control_bus=True"
            )
        if use_h47_leaky_silu_slot and (
            not use_h47_sparse_coupled_erase or num_slots == 1 or use_leaky_silu_slot
        ):
            raise ValueError(
                "use_h47_leaky_silu_slot=True requires use_h47_sparse_coupled_erase=True, "
                "num_slots > 1, and use_leaky_silu_slot=False"
            )
        if use_h47_steep_shifted_erase and (
            not use_dual_key_softerase or not use_h47_sparse_coupled_erase
        ):
            raise ValueError(
                "use_h47_steep_shifted_erase=True requires use_dual_key_softerase=True "
                "and use_h47_sparse_coupled_erase=True"
            )
        if use_leaky_silu_slot and (not use_h47_sparse_coupled_erase or num_slots == 1):
            raise ValueError(
                "use_leaky_silu_slot=True requires use_h47_sparse_coupled_erase=True and num_slots > 1"
            )
        if use_agree_sym_skips and (
            not use_coord_content_gate
            or coord_content_gate_mode != "head"
            or not use_state_aware_out_gate
            or num_slots == 1
            or out_gate_rank == 0
        ):
            raise ValueError(
                "use_agree_sym_skips=True requires use_coord_content_gate=True "
                "(coord_content_gate_mode='head'), use_state_aware_out_gate=True, "
                "num_slots > 1, and out_gate_rank > 0"
            )
        if use_cross_layer_control_bus and (
            not use_agree_sym_skips
            or not use_bandsplit_conv
            or decay_lora_rank == 0
            or not use_value_residual
            or not use_dual_key_softerase
        ):
            raise ValueError(
                "use_cross_layer_control_bus=True requires use_agree_sym_skips=True, "
                "use_bandsplit_conv=True, decay_lora_rank > 0, use_value_residual=True, "
                "and use_dual_key_softerase=True"
            )
        if use_ec_cumulative_bus and not use_cross_layer_control_bus:
            raise ValueError("use_ec_cumulative_bus=True requires use_cross_layer_control_bus=True")
        if coord_content_gate_mode not in ("head", "channel"):
            raise ValueError(
                f"coord_content_gate_mode must be 'head' or 'channel', got {coord_content_gate_mode!r}"
            )
        if use_coord_content_gate and (
            not use_state_aware_out_gate or num_slots == 1 or out_gate_rank == 0
        ):
            raise ValueError(
                "use_coord_content_gate=True requires use_state_aware_out_gate=True, "
                "num_slots > 1, and out_gate_rank > 0"
            )
        if use_dual_key_softerase and (
            not use_content_aware_write_erase
            or not use_h47_sparse_coupled_erase
            or not use_slot_erase
            or not use_write_strength
            or not use_bandsplit_conv
            or num_slots == 1
        ):
            raise ValueError(
                "use_dual_key_softerase=True requires use_content_aware_write_erase=True, "
                "use_h47_sparse_coupled_erase=True, use_slot_erase=True, use_write_strength=True, "
                "use_bandsplit_conv=True, and num_slots > 1"
            )
        if (
            isinstance(residual_x_init, bool)
            or not isinstance(residual_x_init, (int, float))
            or not math.isfinite(residual_x_init)
        ):
            raise ValueError(f"residual_x_init must be a finite number, got {residual_x_init!r}")
        if use_decoupled_residual_stream:
            _validate_positive_float("residual_x_init", residual_x_init)
        if use_content_aware_write_erase and (num_slots == 1 or not use_write_strength):
            raise ValueError(
                "use_content_aware_write_erase=True requires num_slots > 1 and use_write_strength=True"
            )
        if use_bandsplit_conv and (
            num_slots == 1
            or local_kernel_size < 2
            or resolved_heads < 2
            or resolved_heads % 2 != 0
        ):
            raise ValueError(
                "use_bandsplit_conv=True requires num_slots > 1, local_kernel_size >= 2, "
                "and an even num_attention_heads >= 2"
            )
        if use_kernel_slot_bias and num_slots == 1:
            raise ValueError("use_kernel_slot_bias=True requires num_slots > 1")
        if use_h47_sparse_coupled_erase and (
            not use_slot_erase
            or num_slots == 1
            or not use_write_strength
            or resolved_heads < 2
            or resolved_heads % 2 != 0
        ):
            raise ValueError(
                "use_h47_sparse_coupled_erase=True requires use_slot_erase=True, num_slots > 1, "
                "use_write_strength=True, and an even num_attention_heads >= 2"
            )
        if use_short_dc_scan and (
            num_slots == 1
            or not use_write_strength
            or resolved_heads < 2
            or resolved_heads % 2 != 0
        ):
            raise ValueError(
                "use_short_dc_scan=True requires num_slots > 1, use_write_strength=True, "
                "and an even num_attention_heads >= 2"
            )
        if use_state_aware_out_gate and (
            num_slots == 1
            or out_gate_rank == 0
            or out_gate_rank % resolved_heads != 0
        ):
            raise ValueError(
                "use_state_aware_out_gate=True requires num_slots > 1, out_gate_rank > 0, "
                "and out_gate_rank divisible by num_attention_heads"
            )

        super().__init__(
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            pad_token_id=pad_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )

        # Standard HuggingFace names
        self.vocab_size = vocab_size
        self.hidden_size = resolved_hidden
        self.num_hidden_layers = resolved_layers
        self.expansion = expansion
        self.mixer_dim = resolved_mixer_dim
        self.num_attention_heads = resolved_heads
        self.head_dim = resolved_head_dim
        self.num_slots = num_slots
        self.intermediate_size = resolved_inter
        self.local_kernel_size = local_kernel_size
        self.kernel_size = kernel_size
        self.max_position_embeddings = max_position_embeddings
        self.layer_norm_epsilon = layer_norm_epsilon
        self.initializer_range = initializer_range
        self.embd_pdrop = embd_pdrop
        self.resid_pdrop = resid_pdrop
        self.ce_chunk_size = ce_chunk_size
        self.readout_mode = readout_mode
        self.gate_granularity = gate_granularity
        self.use_retention_prior = use_retention_prior
        self.retention_prior_mode = retention_prior_mode
        self.use_norm_after_embedding = use_norm_after_embedding
        self.state_norm_eps = float(state_norm_eps)
        self.decay_lora_rank = decay_lora_rank
        self.out_gate_rank = out_gate_rank
        self.value_gate_rank = value_gate_rank
        self.use_value_residual = use_value_residual
        self.use_write_strength = use_write_strength
        self.use_slot_erase = use_slot_erase
        self.ffn_taper_ratio = float(ffn_taper_ratio)
        self.use_bandsplit_conv = use_bandsplit_conv
        self.use_kernel_slot_bias = use_kernel_slot_bias
        self.use_h47_sparse_coupled_erase = use_h47_sparse_coupled_erase
        self.use_short_dc_scan = use_short_dc_scan
        self.use_state_aware_out_gate = use_state_aware_out_gate
        self.use_decoupled_residual_stream = use_decoupled_residual_stream
        self.residual_x_init = float(residual_x_init)
        self.use_content_aware_write_erase = use_content_aware_write_erase
        self.use_coord_content_gate = use_coord_content_gate
        self.coord_content_gate_mode = coord_content_gate_mode
        self.use_dual_key_softerase = use_dual_key_softerase
        self.use_h47_steep_shifted_erase = use_h47_steep_shifted_erase
        self.use_lm_head_bias = use_lm_head_bias
        self.use_agree_sym_skips = use_agree_sym_skips
        self.use_cross_layer_control_bus = use_cross_layer_control_bus
        self.use_ec_cumulative_bus = use_ec_cumulative_bus
        self.use_leaky_silu_slot = use_leaky_silu_slot
        self.tied_lm_head_norm_mode = tied_lm_head_norm_mode
        self.we_init_mode = we_init_mode
        self.use_pre_head_adapter = use_pre_head_adapter
        self.use_prev_og_to_decay_vg = use_prev_og_to_decay_vg
        self.use_h47_leaky_silu_slot = use_h47_leaky_silu_slot
        self.use_ffn_res_gate = use_ffn_res_gate
        self.use_normed_dynamic_ec_bus = use_normed_dynamic_ec_bus
        self.use_dynamic_logit_temp = use_dynamic_logit_temp
        self.dynamic_logit_temp_bound = float(dynamic_logit_temp_bound)
        self.stacked_head_mlp_rank = int(stacked_head_mlp_rank)
        self.use_dual_anchor_value_residual = use_dual_anchor_value_residual
        self.use_h47_antijensen_decay = use_h47_antijensen_decay

        # Also store Iris aliases for compatibility with existing repo configs/scripts
        self.n_embd = resolved_hidden
        self.n_layer = resolved_layers
        self.num_groups = resolved_heads
        self.group_dim = resolved_head_dim
        self.dense_inner = resolved_inter

    def layer_intermediate_sizes(self) -> list[int]:
        """Return equal-parameter per-layer FFN intermediate widths."""
        num_layers = self.num_hidden_layers
        inter = self.intermediate_size
        if self.ffn_taper_ratio == 0.0 or num_layers == 1:
            return [inter] * num_layers

        two_inter = 2 * inter
        if two_inter % 128 == 0:
            step = 128
        elif two_inter % 64 == 0:
            step = 64
        else:
            step = 16

        widths = [inter] * num_layers
        for i in range(num_layers // 2):
            u_i = 2.0 * i / (num_layers - 1) - 1.0
            raw_lo = inter * (1.0 + self.ffn_taper_ratio * u_i)
            w_lo = max(step, int(round(raw_lo / step)) * step)
            w_lo = max(1, min(w_lo, inter))
            w_hi = two_inter - w_lo
            widths[i] = w_lo
            widths[num_layers - 1 - i] = w_hi
        if num_layers % 2 == 1:
            widths[num_layers // 2] = inter
        return widths


@dataclass
class IrisCausalLMOutput:
    """Output container matching HuggingFace CausalLM attribute conventions."""

    loss: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: tuple[tuple[torch.Tensor, ...], ...] | None = None


class Block(nn.Module):
    def __init__(self, config: IrisConfig, layer_id: int = 0):
        super().__init__()
        _validate_non_negative_int("layer_id", layer_id)
        self.layer_id = layer_id
        self.ln1 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.ln2 = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.mixer = Mixer(config, layer_id=layer_id)
        if config.ffn_taper_ratio == 0.0:
            ffn_inter = config.intermediate_size
        else:
            widths = config.layer_intermediate_sizes()
            if layer_id >= len(widths):
                raise ValueError(
                    f"layer_id ({layer_id}) must be < num_hidden_layers ({len(widths)})"
                )
            ffn_inter = widths[layer_id]
        self.ffn = DenseSwiGLU(config.hidden_size, ffn_inter)
        self.resid_drop = nn.Dropout(config.resid_pdrop) if config.resid_pdrop > 0 else nn.Identity()

        raw_use_decoupled_res = getattr(config, "use_decoupled_residual_stream", False)
        if not isinstance(raw_use_decoupled_res, bool):
            raise ValueError(
                f"use_decoupled_residual_stream must be a bool, got {raw_use_decoupled_res!r}"
            )
        self.use_decoupled_residual_stream = raw_use_decoupled_res
        if self.use_decoupled_residual_stream:
            residual_x_init = getattr(config, "residual_x_init", 1.0)
            _validate_positive_float("residual_x_init", residual_x_init)
            self.res_xm_scale = nn.Parameter(torch.full((1,), float(residual_x_init)))
            self.res_xf_scale = nn.Parameter(torch.full((1,), float(residual_x_init)))
            self.res_ffn_scale = nn.Parameter(torch.ones(1))
        else:
            self.register_parameter("res_xm_scale", None)
            self.register_parameter("res_xf_scale", None)
            self.register_parameter("res_ffn_scale", None)

        self.use_ffn_res_gate = bool(getattr(config, "use_ffn_res_gate", False))
        if self.use_ffn_res_gate:
            H = config.num_attention_heads
            og_r = config.out_gate_rank
            self.ffn_res_gate_ec = nn.Linear(2 * H, H, bias=False)
            self.ffn_res_gate_og = nn.Linear(og_r, H, bias=False)
            with torch.no_grad():
                nn.init.zeros_(self.ffn_res_gate_ec.weight)
                nn.init.zeros_(self.ffn_res_gate_og.weight)
        else:
            self.ffn_res_gate_ec = None
            self.ffn_res_gate_og = None

        self.use_dual_anchor_value_residual = bool(
            getattr(config, "use_dual_anchor_value_residual", False)
        )
        if self.use_dual_anchor_value_residual and layer_id >= 2:
            self.vprev_gate = nn.Linear(config.hidden_size, config.num_attention_heads, bias=False)
            with torch.no_grad():
                nn.init.zeros_(self.vprev_gate.weight)
        else:
            self.vprev_gate = None

    def forward(
        self,
        x: torch.Tensor,
        past_key_value=None,
        use_cache: bool = False,
        value_first: torch.Tensor | None = None,
        return_value_first: bool = False,
        prev_ec: torch.Tensor | None = None,
        prev_ec_bus: torch.Tensor | None = None,
        prev_og: torch.Tensor | None = None,
        return_bus_state: bool = False,
        prev_ec_in: torch.Tensor | None = None,
        value_prev: torch.Tensor | None = None,
        return_value_prev: bool = False,
    ):
        ln1_x = (
            _fused_layernorm(x, self.ln1.weight, self.ln1.bias, self.ln1.eps)
            if _ln_is_fusable(self.ln1, x)
            else self.ln1(x)
        )
        vf_arg = value_first
        if self.vprev_gate is not None and value_first is not None and value_prev is not None:
            vf_arg = _fused_dual_anchor_blend(value_first, value_prev, self.vprev_gate(ln1_x))
        if (
            return_bus_state
            or prev_ec is not None
            or prev_ec_bus is not None
            or prev_ec_in is not None
            or prev_og is not None
        ):
            mixed = self.mixer(
                ln1_x,
                past_key_value=past_key_value,
                use_cache=use_cache,
                value_first=vf_arg,
                return_value_first=return_value_first,
                prev_ec=prev_ec,
                prev_ec_bus=prev_ec_bus,
                prev_og=prev_og,
                return_bus_state=return_bus_state,
                prev_ec_in=prev_ec_in,
                return_ctx=return_value_prev,
            )
        else:
            mixed = self.mixer(
                ln1_x,
                past_key_value=past_key_value,
                use_cache=use_cache,
                value_first=vf_arg,
                return_value_first=return_value_first,
                return_ctx=return_value_prev,
            )
        cache = None
        next_value_first = value_first
        bus_state = None
        next_value_prev = None
        if return_value_prev:
            next_value_prev = mixed[-1]
            mixed = mixed[:-1]
            if len(mixed) == 1:
                mixed = mixed[0]
        if return_bus_state:
            if use_cache and return_value_first:
                mixed, cache, vf_ret, bus_state = mixed
            elif use_cache:
                mixed, cache, bus_state = mixed
                vf_ret = value_first
            elif return_value_first:
                mixed, vf_ret, bus_state = mixed
            else:
                mixed, bus_state = mixed
                vf_ret = value_first
        else:
            if use_cache and return_value_first:
                mixed, cache, vf_ret = mixed
            elif use_cache:
                mixed, cache = mixed
                vf_ret = value_first
            elif return_value_first:
                mixed, vf_ret = mixed
            else:
                vf_ret = value_first
        next_value_first = vf_ret if (self.layer_id == 0 or value_first is None) else value_first
        if isinstance(self.resid_drop, nn.Identity) and _ln_is_fusable(self.ln2, x) and mixed.is_cuda:
            x, ln2_x = _fused_residual_layernorm(
                x,
                mixed,
                self.ln2.weight,
                self.ln2.bias,
                self.ln2.eps,
                sx=self.res_xm_scale,
                sd=None,
            )
            ffn_out = self.ffn(ln2_x)
            if self.ffn_res_gate_ec is not None and bus_state is not None:
                cur_ec, cur_og = bus_state
                g_logits = self.ffn_res_gate_ec(cur_ec.to(cur_og.dtype)) + self.ffn_res_gate_og(cur_og)
                x = _grouped_gate_scaled_residual_add(
                    x, ffn_out, g_logits, self.res_xf_scale, self.res_ffn_scale
                )
            else:
                x = _scaled_residual_add(x, ffn_out, self.res_xf_scale, self.res_ffn_scale)
        else:
            x = _scaled_residual_add(x, self.resid_drop(mixed), self.res_xm_scale, None)
            ffn_out = self.resid_drop(self.ffn(self.ln2(x)))
            if self.ffn_res_gate_ec is not None and bus_state is not None:
                cur_ec, cur_og = bus_state
                g_logits = self.ffn_res_gate_ec(cur_ec.to(cur_og.dtype)) + self.ffn_res_gate_og(cur_og)
                x = _grouped_gate_scaled_residual_add(
                    x, ffn_out, g_logits, self.res_xf_scale, self.res_ffn_scale
                )
            else:
                x = _scaled_residual_add(x, ffn_out, self.res_xf_scale, self.res_ffn_scale)
        if return_bus_state:
            if use_cache and return_value_first:
                res = (x, cache, next_value_first, bus_state)
            elif use_cache:
                res = (x, cache, bus_state)
            elif return_value_first:
                res = (x, next_value_first, bus_state)
            else:
                res = (x, bus_state)
        else:
            if use_cache and return_value_first:
                res = (x, cache, next_value_first)
            elif use_cache:
                res = (x, cache)
            elif return_value_first:
                res = (x, next_value_first)
            else:
                res = x
        if not return_value_prev:
            return res
        if isinstance(res, tuple):
            return res + (next_value_prev,)
        return (res, next_value_prev)


class IrisForCausalLM(nn.Module):
    def __init__(self, config: IrisConfig):
        super().__init__()
        self.config = config
        self.we = nn.Embedding(config.vocab_size, config.hidden_size)
        self.embd_drop = nn.Dropout(config.embd_pdrop) if config.embd_pdrop > 0 else nn.Identity()
        self.norm_after_embedding = (
            nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
            if config.use_norm_after_embedding
            else nn.Identity()
        )
        self.block = nn.ModuleList(
            [Block(config, layer_id=i) for i in range(config.num_hidden_layers)]
        )
        self.norm_before_lm_head = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=bool(getattr(config, "use_lm_head_bias", False)),
        )
        self.tied_lm_head_norm_mode = getattr(config, "tied_lm_head_norm_mode", "none")
        if self.tied_lm_head_norm_mode != "none":
            self.lm_head_log_scale = nn.Parameter(torch.zeros(1))
        else:
            self.register_parameter("lm_head_log_scale", None)
        if bool(getattr(config, "use_pre_head_adapter", False)):
            self.head_adapt = nn.Linear(config.hidden_size, config.hidden_size, bias=False)
        else:
            self.head_adapt = None
        self.stacked_head_mlp_rank = int(getattr(config, "stacked_head_mlp_rank", 0))
        if self.stacked_head_mlp_rank > 0:
            self.head_mlp_ln = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
            self.head_mlp_up = nn.Linear(config.hidden_size, self.stacked_head_mlp_rank, bias=False)
            self.head_mlp_down = nn.Linear(self.stacked_head_mlp_rank, config.hidden_size, bias=False)
        else:
            self.head_mlp_ln = None
            self.head_mlp_up = None
            self.head_mlp_down = None
        self.use_dynamic_logit_temp = bool(getattr(config, "use_dynamic_logit_temp", False))
        self.dynamic_logit_temp_bound = float(getattr(config, "dynamic_logit_temp_bound", 1.0))
        if self.use_dynamic_logit_temp:
            self.logit_temp_proj = nn.Linear(config.hidden_size, 1, bias=False)
        else:
            self.logit_temp_proj = None

        self._init_rwkv7_weights()
        if config.tie_word_embeddings:
            self.tie_weights()

    @torch.no_grad()
    def _init_rwkv7_weights(self):
        """RWKV-7 style initialization (with optional v9 std_inv_sqrt_c embedding init)."""
        if getattr(self.config, "we_init_mode", "rwkv7_1e4") == "std_inv_sqrt_c":
            nn.init.normal_(
                self.we.weight,
                mean=0.0,
                std=0.5 / math.sqrt(self.config.hidden_size),
            )
        else:
            # Embedding: small uniform range (paired with ln0 / norm_after_embedding).
            nn.init.uniform_(self.we.weight, a=-1e-4, b=1e-4)

        # Output head: scaled orthogonal init when untied (do not overwrite tied we.weight).
        if not self.config.tie_word_embeddings:
            vocab_size, hidden_size = self.config.vocab_size, self.config.hidden_size
            scale = 0.5 * math.sqrt(vocab_size / hidden_size) if vocab_size > hidden_size else 0.5
            nn.init.orthogonal_(self.lm_head.weight, gain=scale)
        if self.lm_head.bias is not None:
            nn.init.zeros_(self.lm_head.bias)
        if self.lm_head_log_scale is not None:
            nn.init.zeros_(self.lm_head_log_scale)
        if self.head_adapt is not None:
            nn.init.zeros_(self.head_adapt.weight)
        if self.head_mlp_up is not None:
            nn.init.orthogonal_(self.head_mlp_up.weight, gain=1.0)
            nn.init.zeros_(self.head_mlp_down.weight)
        if self.logit_temp_proj is not None:
            nn.init.zeros_(self.logit_temp_proj.weight)

        for block in self.block:
            # FFN (analogous to RWKV-7 CMix: input projs orthogonal, output proj zero).
            nn.init.orthogonal_(block.ffn.gate_proj.weight, gain=1.0)
            nn.init.orthogonal_(block.ffn.up_proj.weight, gain=1.0)
            nn.init.zeros_(block.ffn.down_proj.weight)

            # Mixer (content proj orthogonal, aligned read/write & small decay gate init, residual outputs zero).
            nn.init.orthogonal_(block.mixer.ctx_proj.weight, gain=1.0)
            if block.mixer.num_slots > 1:
                csp = block.mixer.causal_split_projection
                if csp.decay_lora_rank > 0:
                    w_read, w_write = csp.kernel_proj.weight.chunk(2, dim=0)
                    nn.init.orthogonal_(w_read, gain=1.0)
                    w_write.copy_(w_read)
                    nn.init.orthogonal_(csp.decay_down.weight, gain=0.5)
                    nn.init.orthogonal_(csp.decay_up.weight, gain=0.1)
                else:
                    w_read, w_write, w_decay = csp.kernel_proj.weight.chunk(3, dim=0)
                    nn.init.orthogonal_(w_read, gain=1.0)
                    w_write.copy_(w_read)
                    nn.init.orthogonal_(w_decay, gain=0.1)
                if csp.write_strength_proj is not None:
                    nn.init.zeros_(csp.write_strength_proj.weight)
                    nn.init.zeros_(csp.write_strength_proj.bias)
                if csp.causalconv_k2 is not None:
                    csp.causalconv_k2.weight.copy_(csp.causalconv.weight[:, :, -2:])
                if csp.read_conv_k2 is not None:
                    csp.read_conv_k2.weight.copy_(csp.read_conv.weight[:, :, -2:])
                if csp.r_bias is not None:
                    nn.init.zeros_(csp.r_bias)
                if csp.w_bias is not None:
                    nn.init.zeros_(csp.w_bias)
                if block.mixer.out_gate_down is not None:
                    nn.init.orthogonal_(block.mixer.out_gate_down.weight, gain=1.0)
                    nn.init.orthogonal_(block.mixer.out_gate_up.weight, gain=0.1)
                    nn.init.zeros_(block.mixer.out_gate_up.bias)
                if block.mixer.value_gate_down is not None:
                    nn.init.orthogonal_(block.mixer.value_gate_down.weight, gain=0.5)
                    nn.init.zeros_(block.mixer.value_gate_up.weight)
                    nn.init.zeros_(block.mixer.value_gate_up.bias)
                if block.mixer.replenish_scale_h47 is not None:
                    nn.init.constant_(block.mixer.replenish_scale_h47, -1.0)
                if block.mixer.dc_proj_short is not None:
                    nn.init.zeros_(block.mixer.dc_proj_short.weight)
                    nn.init.zeros_(block.mixer.dc_proj_short.bias)
                if block.mixer.state_energy_proj is not None:
                    nn.init.zeros_(block.mixer.state_energy_proj.weight)
                if block.mixer.state_gate_w is not None:
                    nn.init.zeros_(block.mixer.state_gate_w)
            else:
                nn.init.orthogonal_(block.mixer.causal_split_projection.kernel_proj.weight, gain=0.1)
            nn.init.zeros_(block.mixer.out_proj.weight)
            nn.init.zeros_(block.mixer.history_proj.weight)

            # Preserve LayerNorm defaults (weight=1, bias=0), causalconv/read_conv init,
            # retention_prior initialization, and group_norm.weight.
            for module in block.modules():
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)

            # Preserve decoupled residual stream scalar defaults.
            if block.res_xm_scale is not None:
                nn.init.constant_(block.res_xm_scale, float(self.config.residual_x_init))
            if block.res_xf_scale is not None:
                nn.init.constant_(block.res_xf_scale, float(self.config.residual_x_init))
            if block.res_ffn_scale is not None:
                nn.init.ones_(block.res_ffn_scale)
            if block.mixer.res_hist_scale is not None:
                nn.init.ones_(block.mixer.res_hist_scale)
            if block.mixer.res_out_scale is not None:
                nn.init.ones_(block.mixer.res_out_scale)

            # Initialize slot-selective erase_proj AFTER zero-bias loop so bias=-0.1 is preserved.
            if (
                block.mixer.num_slots > 1
                and block.mixer.causal_split_projection.erase_proj is not None
            ):
                erase_proj = block.mixer.causal_split_projection.erase_proj
                nn.init.normal_(
                    erase_proj.weight,
                    mean=0.0,
                    std=0.05 / math.sqrt(self.config.hidden_size),
                )
                nn.init.constant_(erase_proj.bias, -0.1)

            # Initialize Iris-1C-v7 opt-in modules AFTER zero-bias loop so content_gate bias=0.5 is preserved.
            csp = block.mixer.causal_split_projection
            if csp.write_strength_key_proj is not None:
                nn.init.zeros_(csp.write_strength_key_proj.weight)
            if csp.erase_key_proj is not None:
                nn.init.zeros_(csp.erase_key_proj.weight)
            if block.mixer.content_norm_weight is not None:
                nn.init.ones_(block.mixer.content_norm_weight)
            if block.mixer.content_gate_up is not None:
                nn.init.orthogonal_(block.mixer.content_gate_up.weight, gain=0.1)
                nn.init.constant_(block.mixer.content_gate_up.bias, 0.5)

            # Initialize Iris-1C-v8 opt-in modules to exact zero (consumes zero RNG when off).
            mx = block.mixer
            for attr in (
                "agree_energy_proj",
                "cg_direct_skip",
                "og_direct_skip",
                "prev_ec_beta_proj",
                "prev_ec_erase_proj",
                "prev_ec_og_proj",
                "prev_ec_decay_proj",
                "prev_ec_vg_proj",
                "prev_ec_og_skip",
                "prev_ec_cg_skip",
                "prev_og_highway_proj",
                "prev_og_beta_proj",
                "prev_og_erase_proj",
                "prev_og_decay_proj",
                "prev_og_vg_proj",
                "ec_alpha_proj",
            ):
                mod = getattr(mx, attr, None)
                if mod is not None:
                    nn.init.zeros_(mod.weight)
            if getattr(mx, "ec_bus_alpha", None) is not None:
                nn.init.zeros_(mx.ec_bus_alpha)
            if block.ffn_res_gate_ec is not None:
                nn.init.zeros_(block.ffn_res_gate_ec.weight)
                nn.init.zeros_(block.ffn_res_gate_og.weight)
            if block.vprev_gate is not None:
                nn.init.zeros_(block.vprev_gate.weight)

    def tie_weights(self):
        self.lm_head.weight = self.we.weight

    def _effective_lm_head_weight(self) -> torch.Tensor:
        if self.tied_lm_head_norm_mode == "none":
            return self.lm_head.weight
        return _fused_rownorm_tied_weight(
            self.lm_head.weight,
            self.lm_head_log_scale,
            self.tied_lm_head_norm_mode,
        )

    def project_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.tied_lm_head_norm_mode == "none":
            return self.lm_head(hidden_states)
        return F.linear(hidden_states, self._effective_lm_head_weight(), self.lm_head.bias)

    def _chunked_cross_entropy(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor,
        labels_shifted: bool = False,
    ) -> torch.Tensor:
        """Compute exact FP32 next-token cross-entropy without materializing full logits."""
        offset = 0 if labels_shifted else 1
        end = hidden_states.size(1) - offset
        if end <= 0:
            raise ValueError("Sequence length must be >= 2 when labels_shifted=False")

        eff_weight = self._effective_lm_head_weight()
        if (
            _USE_FUSED_CHUNKED_CE
            and _HAS_TRITON
            and hidden_states.is_cuda
            and eff_weight.is_cuda
            and labels.is_cuda
            and (
                self.lm_head.bias is None
                or (
                    self.lm_head.bias.is_cuda
                    and self.lm_head.bias.dtype in (torch.float32, torch.bfloat16, torch.float16)
                )
            )
            and not self.lm_head._forward_hooks
            and not self.lm_head._forward_pre_hooks
            and not self.lm_head._backward_hooks
            and not self.lm_head._backward_pre_hooks
            and hidden_states.ndim == 3
            and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and eff_weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
        ):
            need_grad = torch.is_grad_enabled() and (
                hidden_states.requires_grad
                or eff_weight.requires_grad
                or (self.lm_head.bias is not None and self.lm_head.bias.requires_grad)
            )
            if need_grad:
                return _FusedChunkedLinearCE.apply(
                    hidden_states,
                    eff_weight,
                    self.lm_head.bias,
                    labels,
                    self.config.ce_chunk_size,
                    bool(labels_shifted),
                )
            return _fused_chunked_linear_ce_no_grad(
                hidden_states,
                eff_weight,
                self.lm_head.bias,
                labels,
                self.config.ce_chunk_size,
                bool(labels_shifted),
            )

        ce_sum = hidden_states.sum(dtype=torch.float32) * 0.0
        n_valid = torch.zeros((), dtype=torch.int64, device=hidden_states.device)
        chunk = self.config.ce_chunk_size
        use_raw_lm_head = self.tied_lm_head_norm_mode == "none"
        for start in range(0, end, chunk):
            stop = min(start + chunk, end)
            if use_raw_lm_head:
                logits = self.lm_head(hidden_states[:, start:stop]).float()
            else:
                logits = F.linear(
                    hidden_states[:, start:stop], eff_weight, self.lm_head.bias
                ).float()
            targets = labels[:, start + offset : stop + offset]
            token_ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            ce_sum = ce_sum + token_ce
            n_valid = n_valid + (targets != -100).sum()
        return ce_sum / n_valid.clamp_min(1)

    @staticmethod
    def _block_can_chain_fused_ln(block: nn.Module, x: torch.Tensor) -> bool:
        return (
            _USE_FUSED_RESIDUAL_LN
            and type(block) is Block
            and "forward" not in block.__dict__
            and not block._forward_hooks
            and not block._forward_pre_hooks
            and not block._backward_hooks
            and not block._backward_pre_hooks
            and isinstance(block.resid_drop, nn.Identity)
            and _ln_is_fusable(block.ln1, x)
            and _ln_is_fusable(block.ln2, x)
            and (block.res_xm_scale is None or block.res_xm_scale.is_cuda)
            and (block.res_xf_scale is None or block.res_xf_scale.is_cuda)
            and (block.res_ffn_scale is None or block.res_ffn_scale.is_cuda)
        )

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, ...], ...] | None]:
        if past_key_values is not None:
            if not use_cache:
                raise ValueError("past_key_values requires use_cache=True")
            if len(past_key_values) != len(self.block):
                raise ValueError(
                    f"Expected {len(self.block)} cached layer states, got {len(past_key_values)}"
                )

        x = self.embd_drop(self.we(input_ids))
        if _ln_is_fusable(self.norm_after_embedding, x):
            x = _fused_layernorm(
                x,
                self.norm_after_embedding.weight,
                self.norm_after_embedding.bias,
                self.norm_after_embedding.eps,
            )
        else:
            x = self.norm_after_embedding(x)

        cache = [] if use_cache else None
        use_value_residual = bool(self.config.use_value_residual) and self.config.num_slots > 1
        use_dual_anchor = (
            bool(getattr(self.config, "use_dual_anchor_value_residual", False))
            and use_value_residual
        )
        use_control_bus = bool(getattr(self.config, "use_cross_layer_control_bus", False))
        use_ec_bus = bool(getattr(self.config, "use_ec_cumulative_bus", False)) and use_control_bus
        use_normed_dyn_ec = bool(getattr(self.config, "use_normed_dynamic_ec_bus", False)) and use_ec_bus
        value_first = None
        value_prev = None
        prev_ec = None
        prev_ec_bus = None
        prev_ec_in = None
        prev_og = None
        num_blocks = len(self.block)
        pre_ln1: torch.Tensor | None = None
        final_norm_done = False

        for i, block in enumerate(self.block):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            bus_state = None
            need_v_prev = use_dual_anchor and (i + 1 < num_blocks)
            if self._block_can_chain_fused_ln(block, x):
                ln1_x = (
                    pre_ln1
                    if pre_ln1 is not None
                    else _fused_layernorm(x, block.ln1.weight, block.ln1.bias, block.ln1.eps)
                )
                pre_ln1 = None
                vf_arg = value_first
                if block.vprev_gate is not None and value_first is not None and value_prev is not None:
                    vf_arg = _fused_dual_anchor_blend(value_first, value_prev, block.vprev_gate(ln1_x))
                if use_control_bus:
                    mixed = block.mixer(
                        ln1_x,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                        value_first=vf_arg,
                        return_value_first=use_value_residual,
                        prev_ec=(None if use_ec_bus else prev_ec),
                        prev_ec_bus=None,
                        prev_og=prev_og,
                        return_bus_state=True,
                        prev_ec_in=(prev_ec_in if use_ec_bus else None),
                        return_ctx=need_v_prev,
                    )
                    if need_v_prev:
                        value_prev = mixed[-1]
                        mixed = mixed[:-1]
                        if len(mixed) == 1:
                            mixed = mixed[0]
                    if use_cache and use_value_residual:
                        mixed, block_cache, vf_ret, bus_state = mixed
                        cache.append(block_cache)
                        if i == 0:
                            value_first = vf_ret
                    elif use_cache:
                        mixed, block_cache, bus_state = mixed
                        cache.append(block_cache)
                    elif use_value_residual:
                        mixed, vf_ret, bus_state = mixed
                        if i == 0:
                            value_first = vf_ret
                    else:
                        mixed, bus_state = mixed
                else:
                    mixed = block.mixer(
                        ln1_x,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                        value_first=vf_arg,
                        return_value_first=use_value_residual,
                        return_ctx=need_v_prev,
                    )
                    if need_v_prev:
                        value_prev = mixed[-1]
                        mixed = mixed[:-1]
                        if len(mixed) == 1:
                            mixed = mixed[0]
                    if use_cache and use_value_residual:
                        mixed, block_cache, vf_ret = mixed
                        cache.append(block_cache)
                        if i == 0:
                            value_first = vf_ret
                    elif use_cache:
                        mixed, block_cache = mixed
                        cache.append(block_cache)
                    elif use_value_residual:
                        mixed, vf_ret = mixed
                        if i == 0:
                            value_first = vf_ret

                x_mid, ln2_x = _fused_residual_layernorm(
                    x,
                    mixed,
                    block.ln2.weight,
                    block.ln2.bias,
                    block.ln2.eps,
                    sx=block.res_xm_scale,
                    sd=None,
                )
                ffn_out = block.ffn(ln2_x)
                g_logits = None
                if block.ffn_res_gate_ec is not None and bus_state is not None:
                    cur_ec_b, cur_og_b = bus_state
                    g_logits = block.ffn_res_gate_ec(cur_ec_b.to(cur_og_b.dtype)) + block.ffn_res_gate_og(cur_og_b)

                if i + 1 < num_blocks:
                    next_block = self.block[i + 1]
                    if self._block_can_chain_fused_ln(next_block, x_mid):
                        if g_logits is not None:
                            x, pre_ln1 = _fused_grouped_gate_residual_layernorm(
                                x_mid,
                                ffn_out,
                                g_logits,
                                next_block.ln1.weight,
                                next_block.ln1.bias,
                                next_block.ln1.eps,
                                sx=block.res_xf_scale,
                                sd=block.res_ffn_scale,
                            )
                        else:
                            x, pre_ln1 = _fused_residual_layernorm(
                                x_mid,
                                ffn_out,
                                next_block.ln1.weight,
                                next_block.ln1.bias,
                                next_block.ln1.eps,
                                sx=block.res_xf_scale,
                                sd=block.res_ffn_scale,
                            )
                    elif g_logits is not None:
                        x = _grouped_gate_scaled_residual_add(
                            x_mid, ffn_out, g_logits, block.res_xf_scale, block.res_ffn_scale
                        )
                    else:
                        x = _scaled_residual_add(
                            x_mid, ffn_out, block.res_xf_scale, block.res_ffn_scale
                        )
                elif _ln_is_fusable(self.norm_before_lm_head, x_mid):
                    if g_logits is not None:
                        _, x = _fused_grouped_gate_residual_layernorm(
                            x_mid,
                            ffn_out,
                            g_logits,
                            self.norm_before_lm_head.weight,
                            self.norm_before_lm_head.bias,
                            self.norm_before_lm_head.eps,
                            sx=block.res_xf_scale,
                            sd=block.res_ffn_scale,
                        )
                    else:
                        _, x = _fused_residual_layernorm(
                            x_mid,
                            ffn_out,
                            self.norm_before_lm_head.weight,
                            self.norm_before_lm_head.bias,
                            self.norm_before_lm_head.eps,
                            sx=block.res_xf_scale,
                            sd=block.res_ffn_scale,
                        )
                    final_norm_done = True
                elif g_logits is not None:
                    x = _grouped_gate_scaled_residual_add(
                        x_mid, ffn_out, g_logits, block.res_xf_scale, block.res_ffn_scale
                    )
                else:
                    x = _scaled_residual_add(
                        x_mid, ffn_out, block.res_xf_scale, block.res_ffn_scale
                    )
            else:
                pre_ln1 = None
                if use_control_bus:
                    out = block(
                        x,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                        value_first=value_first,
                        return_value_first=use_value_residual,
                        prev_ec=(None if use_ec_bus else prev_ec),
                        prev_ec_bus=None,
                        prev_og=prev_og,
                        return_bus_state=True,
                        prev_ec_in=(prev_ec_in if use_ec_bus else None),
                        value_prev=(value_prev if use_dual_anchor else None),
                        return_value_prev=need_v_prev,
                    )
                    if need_v_prev:
                        value_prev = out[-1]
                        out = out[:-1]
                        if len(out) == 1:
                            out = out[0]
                    if use_cache and use_value_residual:
                        x, block_cache, vf_ret, bus_state = out
                        cache.append(block_cache)
                        if i == 0:
                            value_first = vf_ret
                    elif use_cache:
                        x, block_cache, bus_state = out
                        cache.append(block_cache)
                    elif use_value_residual:
                        x, vf_ret, bus_state = out
                        if i == 0:
                            value_first = vf_ret
                    else:
                        x, bus_state = out
                elif use_value_residual:
                    out = block(
                        x,
                        past_key_value=past_key_value,
                        use_cache=use_cache,
                        value_first=value_first,
                        return_value_first=True,
                        value_prev=(value_prev if use_dual_anchor else None),
                        return_value_prev=need_v_prev,
                    )
                    if need_v_prev:
                        value_prev = out[-1]
                        out = out[:-1]
                        if len(out) == 1:
                            out = out[0]
                    if use_cache:
                        x, block_cache, vf_ret = out
                        cache.append(block_cache)
                        if i == 0:
                            value_first = vf_ret
                    else:
                        x, vf_ret = out
                        if i == 0:
                            value_first = vf_ret
                else:
                    out = block(x, past_key_value=past_key_value, use_cache=use_cache)
                    if use_cache:
                        x, block_cache = out
                        cache.append(block_cache)
                    else:
                        x = out

            if use_control_bus and bus_state is not None:
                cur_ec, cur_og = bus_state
                if use_ec_bus:
                    if i + 1 < num_blocks:
                        if use_normed_dyn_ec:
                            ec_ln = block.mixer.ec_bus_ln
                            ec_norm = _fused_ec_log_layernorm(
                                cur_ec, ec_ln.weight, ec_ln.bias, ec_ln.eps
                            )
                            if prev_ec_bus is None:
                                prev_ec_bus = ec_norm
                                prev_ec_in = torch.cat((ec_norm, ec_norm), dim=-1)
                            else:
                                nxt_mx = self.block[i + 1].mixer
                                alpha_dyn = nxt_mx.ec_alpha_proj(ec_norm)
                                prev_ec_bus, prev_ec_in = _fused_dyn_ec_bus_step(
                                    prev_ec_bus, ec_norm, nxt_mx.ec_bus_alpha, alpha_dyn
                                )
                        elif prev_ec_bus is None:
                            prev_ec_bus = cur_ec
                            prev_ec_in = torch.cat((cur_ec, cur_ec), dim=-1)
                        else:
                            prev_ec_bus, prev_ec_in = _fused_ec_bus_step(
                                prev_ec_bus,
                                cur_ec,
                                self.block[i + 1].mixer.ec_bus_alpha,
                            )
                else:
                    prev_ec = cur_ec
                prev_og = cur_og

        if not final_norm_done:
            if _ln_is_fusable(self.norm_before_lm_head, x):
                x = _fused_layernorm(
                    x,
                    self.norm_before_lm_head.weight,
                    self.norm_before_lm_head.bias,
                    self.norm_before_lm_head.eps,
                )
            else:
                x = self.norm_before_lm_head(x)
        x_normed = x
        if self.head_adapt is not None:
            x = x_normed + self.head_adapt(x_normed)
        if self.head_mlp_up is not None:
            if _ln_is_fusable(self.head_mlp_ln, x):
                h_ln = _fused_layernorm(
                    x,
                    self.head_mlp_ln.weight,
                    self.head_mlp_ln.bias,
                    self.head_mlp_ln.eps,
                )
            else:
                h_ln = self.head_mlp_ln(x)
            x = x + self.head_mlp_down(F.silu(self.head_mlp_up(h_ln)))
        if self.logit_temp_proj is not None:
            t_raw = self.logit_temp_proj(x_normed)
            x = _fused_dynamic_logit_temp_scale(x, t_raw, self.dynamic_logit_temp_bound)
        return x, (tuple(cache) if use_cache else None)

    def forward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor | None = None,
        past_key_values=None,
        use_cache: bool = False,
        logits_to_keep: int = 0,
        labels_shifted: bool = False,
    ) -> IrisCausalLMOutput:
        x, next_past_key_values = self.forward_hidden(
            input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )
        if labels is not None:
            loss = self._chunked_cross_entropy(x, labels, labels_shifted=labels_shifted)
            return IrisCausalLMOutput(
                loss=loss,
                logits=None,
                past_key_values=next_past_key_values,
            )

        kept = x if logits_to_keep == 0 else x[:, -logits_to_keep:]
        logits = self.project_logits(kept)
        return IrisCausalLMOutput(
            loss=None,
            logits=logits,
            past_key_values=next_past_key_values,
        )

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int | None = None,
        top_p: float | None = None,
        eos_token_id: int | None = None,
    ) -> torch.Tensor:
        """Autoregressive decoding using incremental ``(conv_state, recurrent_state)`` cache."""
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        cache = None
        current = input_ids
        finished = torch.zeros(input_ids.size(0), dtype=torch.bool, device=input_ids.device)
        out = input_ids
        for _ in range(max_new_tokens):
            result = self(current, past_key_values=cache, use_cache=True, logits_to_keep=1)
            cache = result.past_key_values
            logits = result.logits[:, -1, :].float()
            if temperature <= 0:
                next_token = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None and top_k > 0:
                    threshold = logits.topk(min(top_k, logits.size(-1))).values[:, -1:]
                    logits = logits.masked_fill(logits < threshold, -torch.inf)
                if top_p is not None and 0.0 < top_p < 1.0:
                    sorted_logits, sorted_indices = logits.sort(descending=True)
                    probs = sorted_logits.softmax(dim=-1)
                    drop = probs.cumsum(dim=-1) > top_p
                    drop[:, 1:] = drop[:, :-1].clone()
                    drop[:, 0] = False
                    logits = logits.masked_fill(drop.scatter(1, sorted_indices, drop), -torch.inf)
                next_token = torch.multinomial(logits.softmax(dim=-1), num_samples=1)

            if eos_token_id is not None and eos_token_id >= 0:
                next_token = torch.where(finished[:, None], eos_token_id, next_token)
                finished = finished | (next_token[:, 0] == eos_token_id)
            out = torch.cat((out, next_token), dim=-1)
            current = next_token
            if eos_token_id is not None and eos_token_id >= 0 and bool(finished.all()):
                break
        return out

    def save_pretrained(self, save_directory: str | Path):
        path = Path(save_directory)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), path / "pytorch_model.bin")
        self.config.save_pretrained(path)

    @classmethod
    def from_pretrained(
        cls,
        load_directory: str | Path,
        map_location: str = "cpu",
        device=None,
        strict: bool = True,
    ):
        path = Path(load_directory)
        config = IrisConfig.from_pretrained(path)
        model = cls(config)
        state = torch.load(path / "pytorch_model.bin", map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=strict)
        if config.tie_word_embeddings:
            model.tie_weights()
        return model.to(device if device is not None else map_location)


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
