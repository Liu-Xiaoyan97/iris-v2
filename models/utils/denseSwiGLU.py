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
        gate = self.gate_proj(hidden_states)
        value = self.up_proj(hidden_states)
        return self.down_proj(_fused_silu_mul(gate, value))
