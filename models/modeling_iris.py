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
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"{flag_name} must be a bool, got {flag_val!r}")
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

    def forward(
        self,
        x: torch.Tensor,
        past_key_value=None,
        use_cache: bool = False,
        value_first: torch.Tensor | None = None,
        return_value_first: bool = False,
    ):
        mixed = self.mixer(
            self.ln1(x),
            past_key_value=past_key_value,
            use_cache=use_cache,
            value_first=value_first,
            return_value_first=return_value_first,
        )
        cache = None
        next_value_first = value_first
        if use_cache and return_value_first:
            mixed, cache, next_value_first = mixed
        elif use_cache:
            mixed, cache = mixed
        elif return_value_first:
            mixed, next_value_first = mixed
        x = x + self.resid_drop(mixed)
        x = x + self.resid_drop(self.ffn(self.ln2(x)))
        if use_cache and return_value_first:
            return x, cache, next_value_first
        if use_cache:
            return x, cache
        if return_value_first:
            return x, next_value_first
        return x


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
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        self._init_rwkv7_weights()
        if config.tie_word_embeddings:
            self.tie_weights()

    @torch.no_grad()
    def _init_rwkv7_weights(self):
        """RWKV-7 style initialization."""
        # Embedding: small uniform range (paired with ln0 / norm_after_embedding).
        nn.init.uniform_(self.we.weight, a=-1e-4, b=1e-4)

        # Output head: scaled orthogonal init when untied (do not overwrite tied we.weight).
        if not self.config.tie_word_embeddings:
            vocab_size, hidden_size = self.config.vocab_size, self.config.hidden_size
            scale = 0.5 * math.sqrt(vocab_size / hidden_size) if vocab_size > hidden_size else 0.5
            nn.init.orthogonal_(self.lm_head.weight, gain=scale)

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

    def tie_weights(self):
        self.lm_head.weight = self.we.weight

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

        ce_sum = hidden_states.sum() * 0.0
        n_valid = torch.zeros((), dtype=torch.int64, device=hidden_states.device)
        chunk = self.config.ce_chunk_size
        for start in range(0, end, chunk):
            stop = min(start + chunk, end)
            logits = self.lm_head(hidden_states[:, start:stop]).float()
            targets = labels[:, start + offset : stop + offset]
            valid = targets != -100
            if not bool(valid.any()):
                continue
            token_ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                ignore_index=-100,
                reduction="sum",
            )
            ce_sum = ce_sum + token_ce
            n_valid = n_valid + valid.sum()
        return ce_sum / n_valid.clamp_min(1)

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

        x = self.norm_after_embedding(self.embd_drop(self.we(input_ids)))
        cache = [] if use_cache else None
        use_value_residual = bool(self.config.use_value_residual) and self.config.num_slots > 1
        value_first = None

        for i, block in enumerate(self.block):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            if use_value_residual:
                out = block(
                    x,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                    value_first=value_first,
                    return_value_first=True,
                )
                if use_cache:
                    x, block_cache, value_first = out
                    cache.append(block_cache)
                else:
                    x, value_first = out
            else:
                out = block(x, past_key_value=past_key_value, use_cache=use_cache)
                if use_cache:
                    x, block_cache = out
                    cache.append(block_cache)
                else:
                    x = out

        x = self.norm_before_lm_head(x)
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
        logits = self.lm_head(kept)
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
