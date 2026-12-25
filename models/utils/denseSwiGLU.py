"""PyTorch implementation of a dense SwiGLU feed-forward layer."""

from torch import nn
from torch.nn import functional as F


class DenseSwiGLU(nn.Module):
    """Apply ``W_down(SiLU(W_gate(x)) * W_up(x))`` to the last axis."""

    def __init__(self, config_or_hidden_size, intermediate_size=None, bias=None):
        super().__init__()
        if intermediate_size is None:
            config = config_or_hidden_size
            hidden_size = getattr(config, "hidden_size", None) or getattr(config, "n_embd")
            intermediate_size = (
                getattr(config, "intermediate_size", None)
                or getattr(config, "dense_inner")
            )
            if bias is None:
                bias = getattr(config, "ffn_bias", False)
        else:
            hidden_size = config_or_hidden_size
            if bias is None:
                bias = False

        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=bias)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=bias)

    def forward(self, hidden_states):
        gate = self.gate_proj(hidden_states)
        value = self.up_proj(hidden_states)
        return self.down_proj(F.silu(gate) * value)
