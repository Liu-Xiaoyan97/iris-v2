"""Causal kernel mixer with strictly causal conv, FP32 scan, and per-head RMSNorm."""

import torch
from torch import nn
from torch.nn import functional as F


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

    Uses a non-inplace Hillis-Steele doubling scan over the affine monoid
    ``(a2, b2) o (a1, b1) = (a2 * a1, a2 * b1 + b2)``.

    Args:
        decay: ``(B, T, H, D)`` or broadcastable ``(B, T, H, 1)``, in ``[0, 1]``.
        update: ``(B, T, H, D)``.
        initial: Optional ``(B, H, D)`` state before step 0.

    Returns:
        Inclusive states ``h`` of shape ``(B, T, H, D)`` in ``torch.float32``.
    """
    a = decay.float().expand_as(update)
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
        self.expansion = getattr(config, "expansion", 2)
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

        self.gate_granularity = getattr(config, "gate_granularity", "head")
        if self.gate_granularity not in ("head", "element"):
            raise ValueError("gate_granularity must be 'head' or 'element'")
        self.gate_dim = (
            self.num_attention_heads if self.gate_granularity == "head" else self.mixer_dim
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
        with torch.no_grad():
            self.causalconv.weight.zero_()
            self.causalconv.weight[:, 0, -1] = 1.0

        self.kernel_proj = nn.Linear(self.hidden_size, 3 * self.gate_dim, bias=False)

    def _apply_causal_conv(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply strictly causal depthwise conv1d over ``(B, T, C)``."""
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

        conv_out = self.causalconv(conv_input)  # (B, C, T) — exact length T, no future leakage
        return conv_out.transpose(1, 2), next_past

    def forward(
        self,
        hidden_states: torch.Tensor,
        past_key_value: torch.Tensor | None = None,
        use_cache: bool = False,
    ):
        batch_size, seq_len, _ = hidden_states.shape
        hidden_states, next_past = self._apply_causal_conv(
            hidden_states, past_key_value=past_key_value
        )
        hidden_states = self.kernel_proj(hidden_states)

        # All 3 gates have equal width (gate_dim), so chunk(3) is exact.
        read_gate, write_gate, time_decay = hidden_states.chunk(3, dim=-1)

        gate_last = 1 if self.gate_granularity == "head" else self.head_dim
        read_gate = read_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        write_gate = write_gate.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)
        time_decay = time_decay.reshape(batch_size, seq_len, self.num_attention_heads, gate_last)

        outputs = (read_gate, write_gate, time_decay)
        if use_cache:
            return outputs, next_past
        return outputs


class Mixer(nn.Module):
    """Causal kernel mixer with FP32 gated linear recurrence and per-head RMSNorm."""

    def __init__(self, config):
        super().__init__()
        self.hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
        self.expansion = getattr(config, "expansion", 2)
        self.mixer_dim = getattr(config, "mixer_dim", None) or self.hidden_size * self.expansion
        self.num_attention_heads = (
            getattr(config, "num_attention_heads", None)
            or getattr(config, "num_groups", None)
            or getattr(config, "num_heads")
        )
        self.head_dim = self.mixer_dim // self.num_attention_heads
        self.eps = getattr(config, "layer_norm_epsilon", 1e-5)

        self.readout_mode = getattr(config, "readout_mode", "read_before_write")
        if self.readout_mode not in ("read_before_write", "read_after_write"):
            raise ValueError("readout_mode must be 'read_before_write' or 'read_after_write'")
        self.use_retention_prior = getattr(config, "use_retention_prior", True)

        self.causal_split_projection = CausalSplitProjection(config)
        self.ctx_proj = nn.Linear(self.hidden_size, self.mixer_dim, bias=False)

        # Multi-scale retention prior: tau spans 1 .. 128 tokens across heads.
        # Avoids collapsing initial decay to 0.5 (which forgets context in ~10 tokens).
        if self.use_retention_prior:
            if self.num_attention_heads == 1:
                scale = torch.zeros(1, dtype=torch.float64)
            else:
                scale = torch.linspace(0, 1, self.num_attention_heads, dtype=torch.float64)
            tau = 128.0 ** scale
            prior = torch.logit(torch.exp(-1.0 / tau)).float()
            self.retention_prior = nn.Parameter(prior.view(1, 1, self.num_attention_heads, 1))
        else:
            self.register_parameter("retention_prior", None)

        # Strictly per-token, per-head RMSNorm over head_dim (D); replaces nn.GroupNorm
        # to avoid normalizing across the sequence dimension T (which leaks future tokens).
        self.group_norm = RMSNorm(self.head_dim, eps=self.eps, elementwise_affine=False)

        # Split content and history output projections (per-head gating happens BEFORE mixing).
        self.out_proj = nn.Linear(self.mixer_dim, self.hidden_size, bias=False)
        self.history_proj = nn.Linear(self.mixer_dim, self.hidden_size, bias=False)

    def forward(
        self,
        ctx: torch.Tensor,
        past_key_value: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ):
        """Run mixer over ``(B, T, C)``.

        Cache format when ``use_cache=True`` is ``(conv_past, states_past)``:
          - ``conv_past``: ``(B, C, K - 1)`` input history before causal depthwise conv.
          - ``states_past``: FP32 ``(B, H, D)`` state after the final token's write.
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
            if states_past.shape != (batch_size, self.num_attention_heads, self.head_dim):
                raise ValueError(
                    f"Expected recurrent state shape "
                    f"{(batch_size, self.num_attention_heads, self.head_dim)}, "
                    f"got {tuple(states_past.shape)}"
                )
            if states_past.device != ctx.device or conv_past.device != ctx.device:
                raise ValueError("Cache tensors and input must be on the same device")
            states_past = states_past.float()

        proj_out = self.causal_split_projection(
            ctx, past_key_value=conv_past, use_cache=use_cache
        )
        if use_cache:
            (read_gate, write_gate, time_decay), next_conv_past = proj_out
        else:
            read_gate, write_gate, time_decay = proj_out

        ctx = self.ctx_proj(ctx).reshape(
            batch_size, seq_len, self.num_attention_heads, self.head_dim
        )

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

        if not use_cache:
            return mixed

        next_states_past = inclusive_states[:, -1].detach().clone()
        return mixed, (next_conv_past.detach().clone(), next_states_past)
