"""μP (Maximal Update Parameterization) opt-in helpers for Iris-1C-v6.

默认不导入/不调用时对现有训练零影响；仅当 ``train.py`` 显式传入 ``--mup`` 时：
- 在模型构造后、``count_params``/``fingerprint`` 之前调用 :func:`apply_mup_init`，
  仅对三处权重做一次标量初始化缩放（不修改模型架构、forward 或配置类）；
- ``training/core.py`` 按 policy 中的 ``p["mup"]`` 拆分 AdamW 参数组。

锁定口径（base width = 512, hidden_size = 128）::

    width_mult   = hidden_size / base_width = 0.25
    width_factor = width_mult ** (-0.5) = 2.0
    init_scaled  = [causal_split_projection.kernel_proj.weight,
                    causal_split_projection.decay_up.weight,
                    we.weight]
    embed_lr_scale = state_lr_scale = width_factor = 2.0
"""
import math

import torch


_INIT_SCALED = [
    "causal_split_projection.kernel_proj.weight",
    "causal_split_projection.decay_up.weight",
    "we.weight",
]


def _positive_int(name, value):
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def warmup_steps_for(steps):
    """warmup = floor(0.10 * steps + 0.5): 3815 -> 382, 4 -> 0."""
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"steps must be a positive int, got {steps!r}")
    return math.floor(0.10 * steps + 0.5)


def mup_metadata(hidden_size, base_width):
    hidden_size = _positive_int("hidden_size", hidden_size)
    base_width = _positive_int("base_width", base_width)
    width_mult = hidden_size / base_width
    if not math.isfinite(width_mult) or width_mult <= 0:
        raise ValueError(f"invalid width_mult={width_mult!r}")
    width_factor = width_mult ** -0.5
    if not math.isfinite(width_factor) or width_factor <= 0:
        raise ValueError(f"invalid width_factor={width_factor!r}")
    return {
        "enabled": True,
        "base_width": int(base_width),
        "width_mult": float(width_mult),
        "width_factor": float(width_factor),
        "embed_lr_scale": float(width_factor),
        "state_lr_scale": float(width_factor),
        "init_scaled": list(_INIT_SCALED),
    }


def _match_target(name):
    if name == "we.weight":
        return "we.weight"
    if name == "causal_split_projection.kernel_proj.weight" or name.endswith(
        ".causal_split_projection.kernel_proj.weight"
    ):
        return "causal_split_projection.kernel_proj.weight"
    if name == "causal_split_projection.decay_up.weight" or name.endswith(
        ".causal_split_projection.decay_up.weight"
    ):
        return "causal_split_projection.decay_up.weight"
    return None


def apply_mup_init(model, base_width):
    """Scale exactly 34 kernel_proj.weight, 34 decay_up.weight and 1 we.weight by width_factor."""
    config = model.config
    if config.tie_word_embeddings is not True:
        raise ValueError("μP initialization requires config.tie_word_embeddings is True")
    if not hasattr(model, "we") or not hasattr(model, "lm_head"):
        raise ValueError("μP initialization expects IrisForCausalLM with we and lm_head")
    if model.we.weight is not model.lm_head.weight:
        raise ValueError("μP initialization requires tied we.weight/lm_head.weight (same tensor)")
    hidden_size = _positive_int("hidden_size", config.hidden_size)
    base_width = _positive_int("base_width", base_width)
    width_mult = hidden_size / base_width
    if not math.isfinite(width_mult) or width_mult <= 0:
        raise ValueError(f"invalid width_mult={width_mult!r}")
    width_factor = width_mult ** -0.5
    if not math.isfinite(width_factor) or width_factor <= 0:
        raise ValueError(f"invalid width_factor={width_factor!r}")
    num_layers = _positive_int("num_hidden_layers", config.num_hidden_layers)
    expected = {
        "causal_split_projection.kernel_proj.weight": num_layers,
        "causal_split_projection.decay_up.weight": num_layers,
        "we.weight": 1,
    }
    names = {key: [] for key in expected}
    selected = []
    seen = set()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if id(param) in seen:
                continue
            seen.add(id(param))
            key = _match_target(name)
            if key is None:
                continue
            names[key].append(name)
            selected.append((name, param))
        counts = {key: len(names[key]) for key in expected}
        if counts != expected:
            raise ValueError(f"μP init target counts mismatch: got {counts}, expected {expected}")
        if len({id(param) for _, param in selected}) != len(selected):
            raise ValueError("μP init matched duplicate tensor objects")
        # width_factor == 1.0 is still an exact identity transform; counts are verified first.
        for _, param in selected:
            param.mul_(width_factor)
    return {
        "hidden_size": int(hidden_size),
        "base_width": int(base_width),
        "width_mult": float(width_mult),
        "width_factor": float(width_factor),
        "init_scaled": list(_INIT_SCALED),
        "counts": counts,
        "names": names,
        "scaled_parameter_count": len(selected),
    }
