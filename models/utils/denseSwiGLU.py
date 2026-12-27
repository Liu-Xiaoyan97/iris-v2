"""PyTorch implementation of a dense SwiGLU feed-forward layer."""

import torch
from torch import nn
from torch.nn import functional as F

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

_USE_FUSED_GATE_UP: bool = True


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
    def _silu_mul_fwd_kernel(
        gate_ptr,
        val_ptr,
        out_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(val_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * v
        tl.store(out_ptr + offs, out, mask=mask)

    @triton.jit
    def _silu_mul_bwd_kernel(
        gate_ptr,
        val_ptr,
        dout_ptr,
        dgate_ptr,
        dval_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        g = tl.load(gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(val_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        d_silu = sig * (1.0 + g * (1.0 - sig))
        tl.store(dgate_ptr + offs, dy * v * d_silu, mask=mask)
        tl.store(dval_ptr + offs, dy * silu_g, mask=mask)

    @triton.jit
    def _silu_mul_packed_fwd_kernel(
        gu_ptr,
        out_ptr,
        N_rows,
        I,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Zero-copy strided SiLU(gate) * up reading packed (N, 2*I) directly."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_r = offs_r < N_rows
        mask_i = offs_i < I
        mask = mask_r[:, None] & mask_i[None, :]

        I_i64 = tl.cast(I, tl.int64)
        gu_base = offs_r[:, None] * (2 * I_i64) + offs_i[None, :]
        g = tl.load(gu_ptr + gu_base, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(gu_ptr + gu_base + I_i64, mask=mask, other=0.0).to(tl.float32)
        out = (g * tl.sigmoid(g)) * v
        tl.store(out_ptr + offs_r[:, None] * I_i64 + offs_i[None, :], out, mask=mask)

    @triton.jit
    def _silu_mul_packed_bwd_kernel(
        gu_ptr,
        dout_ptr,
        dgu_ptr,
        N_rows,
        I,
        ROWS_PER_CTA: tl.constexpr,
        BLOCK_I: tl.constexpr,
    ):
        """Zero-copy strided backward writing (dgate, dup) directly into packed (N, 2*I)."""
        pid_r = tl.program_id(0).to(tl.int64)
        pid_i = tl.program_id(1).to(tl.int64)
        offs_r = pid_r * ROWS_PER_CTA + tl.arange(0, ROWS_PER_CTA)
        offs_i = pid_i * BLOCK_I + tl.arange(0, BLOCK_I)
        mask_r = offs_r < N_rows
        mask_i = offs_i < I
        mask = mask_r[:, None] & mask_i[None, :]

        I_i64 = tl.cast(I, tl.int64)
        gu_base = offs_r[:, None] * (2 * I_i64) + offs_i[None, :]
        g = tl.load(gu_ptr + gu_base, mask=mask, other=0.0).to(tl.float32)
        v = tl.load(gu_ptr + gu_base + I_i64, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dout_ptr + offs_r[:, None] * I_i64 + offs_i[None, :], mask=mask, other=0.0).to(
            tl.float32
        )
        sig = tl.sigmoid(g)
        silu_g = g * sig
        d_silu = sig * (1.0 + g * (1.0 - sig))
        tl.store(dgu_ptr + gu_base, dy * v * d_silu, mask=mask)
        tl.store(dgu_ptr + gu_base + I_i64, dy * silu_g, mask=mask)


class _FusedSiLUMul(torch.autograd.Function):
    @staticmethod
    def forward(ctx, gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        gate_c = gate.contiguous()
        val_c = value.contiguous()
        out_dtype = torch.promote_types(gate_c.dtype, val_c.dtype)
        out = torch.empty(gate_c.shape, device=gate_c.device, dtype=out_dtype)
        n_elements = gate_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            grid = (triton.cdiv(n_elements, BLOCK),)
            _silu_mul_fwd_kernel[grid](gate_c, val_c, out, n_elements, BLOCK=BLOCK, num_warps=4)
        ctx.save_for_backward(gate_c, val_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        gate_c, val_c = ctx.saved_tensors
        dout_c = grad_out.contiguous()
        d_gate = torch.empty_like(gate_c)
        d_val = torch.empty_like(val_c)
        n_elements = gate_c.numel()
        if n_elements > 0:
            BLOCK = 1024
            grid = (triton.cdiv(n_elements, BLOCK),)
            _silu_mul_bwd_kernel[grid](
                gate_c, val_c, dout_c, d_gate, d_val, n_elements, BLOCK=BLOCK, num_warps=4
            )
        return d_gate, d_val


class _FusedGateUpSiLUMul(torch.autograd.Function):
    """Fused 1-GEMM ``cat(W_gate, W_up)`` + zero-copy strided Triton ``SiLU(gate) * up``."""

    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        w_gate: torch.Tensor,
        w_up: torch.Tensor,
    ) -> torch.Tensor:
        amp_dtype = _cuda_autocast_dtype()
        gemm_dtype = (
            amp_dtype
            if amp_dtype is not None
            else torch.promote_types(
                hidden_states.dtype, torch.promote_types(w_gate.dtype, w_up.dtype)
            )
        )
        orig_shape = hidden_states.shape
        H = orig_shape[-1]
        I = w_gate.size(0)
        n_rows = hidden_states.numel() // H

        with torch.autocast(device_type="cuda", enabled=False):
            x_g = hidden_states.to(gemm_dtype).contiguous().view(n_rows, H)
            gu = torch.empty((n_rows, 2 * I), device=x_g.device, dtype=gemm_dtype)
            out = torch.empty((n_rows, I), device=x_g.device, dtype=gemm_dtype)
            if n_rows > 0 and I > 0:
                w_gu = torch.cat((w_gate.to(gemm_dtype), w_up.to(gemm_dtype)), dim=0).contiguous()
                torch.mm(x_g, w_gu.t(), out=gu)
                block_i = 256 if I >= 256 else max(16, triton.next_power_of_2(I))
                rows_per_cta = 4 if block_i <= 256 else 2
                grid = (triton.cdiv(n_rows, rows_per_cta), triton.cdiv(I, block_i))
                _silu_mul_packed_fwd_kernel[grid](
                    gu,
                    out,
                    n_rows,
                    I,
                    ROWS_PER_CTA=rows_per_cta,
                    BLOCK_I=block_i,
                    num_warps=4,
                )

        ctx.orig_shape = orig_shape
        ctx.x_dtype = hidden_states.dtype
        ctx.gemm_dtype = gemm_dtype
        ctx.save_for_backward(x_g, gu, w_gate, w_up)
        return out.view(*orig_shape[:-1], I)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor | None):
        if grad_out is None:
            return None, None, None
        x_g, gu, w_gate, w_up = ctx.saved_tensors
        n_rows, H = x_g.shape
        I = w_gate.size(0)
        gemm_dtype = ctx.gemm_dtype

        need_dx = ctx.needs_input_grad[0]
        need_dwg = ctx.needs_input_grad[1]
        need_dwu = ctx.needs_input_grad[2]
        if not need_dx and not need_dwg and not need_dwu:
            return None, None, None

        if n_rows == 0 or I == 0:
            dx = (
                torch.empty(ctx.orig_shape, device=x_g.device, dtype=ctx.x_dtype)
                if need_dx
                else None
            )
            dwg = torch.zeros_like(w_gate) if need_dwg else None
            dwu = torch.zeros_like(w_up) if need_dwu else None
            return dx, dwg, dwu

        with torch.autocast(device_type="cuda", enabled=False):
            dy_g = grad_out.to(gemm_dtype).contiguous().view(n_rows, I)
            d_gu = torch.empty_like(gu)
            block_i = 256 if I >= 256 else max(16, triton.next_power_of_2(I))
            rows_per_cta = 4 if block_i <= 256 else 2
            grid = (triton.cdiv(n_rows, rows_per_cta), triton.cdiv(I, block_i))
            _silu_mul_packed_bwd_kernel[grid](
                gu,
                dy_g,
                d_gu,
                n_rows,
                I,
                ROWS_PER_CTA=rows_per_cta,
                BLOCK_I=block_i,
                num_warps=4,
            )

            if need_dx:
                w_gu = torch.cat((w_gate.to(gemm_dtype), w_up.to(gemm_dtype)), dim=0).contiguous()
                dx = torch.mm(d_gu, w_gu).to(ctx.x_dtype).view(ctx.orig_shape)
            else:
                dx = None

            if need_dwg or need_dwu:
                d_w_gu = torch.mm(d_gu.t(), x_g)
                dwg = d_w_gu[:I].to(w_gate.dtype) if need_dwg else None
                dwu = d_w_gu[I:].to(w_up.dtype) if need_dwu else None
            else:
                dwg = None
                dwu = None

        return dx, dwg, dwu


def _fused_silu_mul(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * value`` using a fused Triton kernel on CUDA."""
    if (
        _HAS_TRITON
        and gate.is_cuda
        and value.is_cuda
        and gate.shape == value.shape
        and gate.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and value.dtype in (torch.float32, torch.bfloat16, torch.float16)
    ):
        return _FusedSiLUMul.apply(gate, value)
    return F.silu(gate) * value


class DenseSwiGLU(nn.Module):
    """Apply ``W_down(SiLU(W_gate(x)) * W_up(x))`` to the last axis."""

    def __init__(self, config_or_hidden_size, intermediate_size=None):
        super().__init__()
        if intermediate_size is None:
            config = config_or_hidden_size
            hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
            intermediate_size = (
                getattr(config, "intermediate_size", None)
                or getattr(config, "dense_inner")
            )
        else:
            hidden_size = config_or_hidden_size

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, hidden_states):
        if (
            _USE_FUSED_GATE_UP
            and _HAS_TRITON
            and hidden_states.is_cuda
            and self.gate_proj.weight.is_cuda
            and self.up_proj.weight.is_cuda
            and self.gate_proj.bias is None
            and self.up_proj.bias is None
            and not self.gate_proj._forward_hooks
            and not self.gate_proj._forward_pre_hooks
            and not self.gate_proj._backward_hooks
            and not self.gate_proj._backward_pre_hooks
            and not self.up_proj._forward_hooks
            and not self.up_proj._forward_pre_hooks
            and not self.up_proj._backward_hooks
            and not self.up_proj._backward_pre_hooks
            and self.gate_proj.weight.shape == self.up_proj.weight.shape
            and hidden_states.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and self.gate_proj.weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
            and self.up_proj.weight.dtype in (torch.float32, torch.bfloat16, torch.float16)
        ):
            act = _FusedGateUpSiLUMul.apply(
                hidden_states, self.gate_proj.weight, self.up_proj.weight
            )
            return self.down_proj(act)
        gate = self.gate_proj(hidden_states)
        value = self.up_proj(hidden_states)
        return self.down_proj(_fused_silu_mul(gate, value))
