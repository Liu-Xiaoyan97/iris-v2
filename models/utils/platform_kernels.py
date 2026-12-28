"""Platform-aware compute capability detection and autonomous kernel routing.

Centralizes hardware capability probing so Iris selects the fastest numerically-safe
precision and Triton/cuBLAS kernel backends automatically for each GPU architecture:

- ``sm80_plus`` (Ampere / Ada / Hopper / Blackwell, CC >= 8.0, e.g. A800 / A100 / H100):
  Native BF16 AMP (``loss_scale=1.0``), SRAM-fused 5-kernel TF32/IEEE chunkwise scan,
  and FP32 Batched Muon Newton-Schulz (100% bitwise-compatible with existing A800 runs).
- ``sm70_volta`` (Volta / Turing, CC 7.x, e.g. Tesla V100-SXM2-32GB):
  Native FP16 AMP (Volta HMMA.884 Tensor Cores, dynamic loss scaling), zero-transpose
  scaled-FP16 HMMA L2-staged chunkwise scan during autocast (with 64x64 zero-spill IEEE
  fallback for exact FP32 eval), and FP16 Tensor Core Batched Muon Newton-Schulz.
- ``sm_legacy`` / ``cpu`` (CC < 7.0 or CPU):
  Safe FP32 / IEEE fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Literal

import torch

PlatformName = Literal["sm80_plus", "sm70_volta", "sm_legacy", "cpu"]
ScanBackend = Literal["sm80_sram", "sm70_volta_hmma", "ieee"]
AmpPrecision = Literal["bf16_amp", "fp16_amp", "fp32"]


@dataclass(frozen=True)
class PlatformProfile:
    """Resolved hardware capabilities and default kernel/precision routing."""

    name: PlatformName
    device_name: str
    capability: tuple[int, int]
    native_bf16: bool
    default_amp_precision: AmpPrecision
    default_amp_dtype: torch.dtype
    scan_backend: ScanBackend
    muon_ns_dtype: torch.dtype
    triton_num_stages_dot: int
    triton_num_stages_o: int

    def summary(self) -> str:
        cc = f"{self.capability[0]}.{self.capability[1]}"
        ns = "fp16" if self.muon_ns_dtype == torch.float16 else "fp32"
        return (
            f"profile={self.name} gpu={self.device_name!r} cc={cc} "
            f"default_precision={self.default_amp_precision} "
            f"scan_backend={self.scan_backend} muon_ns={ns}"
        )


_PROFILE_CACHE: dict[tuple[str, int], PlatformProfile] = {}

_VALID_SCAN_OVERRIDES = ("auto", "sm80_sram", "sm70_volta_hmma", "ieee")
_VALID_MUON_NS_OVERRIDES = ("auto", "fp32", "fp16")


def _parse_scan_override() -> str:
    raw = os.environ.get("IRIS_SCAN_BACKEND", "auto").strip().lower()
    if raw not in _VALID_SCAN_OVERRIDES:
        raise ValueError(
            f"Invalid IRIS_SCAN_BACKEND={raw!r}; expected one of {_VALID_SCAN_OVERRIDES}"
        )
    return raw


def _parse_muon_ns_override() -> str:
    raw = os.environ.get("IRIS_MUON_NS_DTYPE", "auto").strip().lower()
    if raw not in _VALID_MUON_NS_OVERRIDES:
        raise ValueError(
            f"Invalid IRIS_MUON_NS_DTYPE={raw!r}; expected one of {_VALID_MUON_NS_OVERRIDES}"
        )
    return raw


def _resolve_device_index(device: torch.device | str | int | None) -> tuple[str, int]:
    if device is None:
        if torch.cuda.is_available():
            return "cuda", torch.cuda.current_device()
        return "cpu", -1
    if isinstance(device, int):
        return "cuda", device
    dev = torch.device(device)
    if dev.type != "cuda":
        return dev.type, -1
    idx = torch.cuda.current_device() if dev.index is None else int(dev.index)
    return "cuda", idx


def get_platform_profile(device: torch.device | str | int | None = None) -> PlatformProfile:
    """Return the cached ``PlatformProfile`` for ``device`` (respecting env overrides)."""
    dev_type, dev_idx = _resolve_device_index(device)
    scan_override = _parse_scan_override()
    ns_override = _parse_muon_ns_override()

    base = _PROFILE_CACHE.get((dev_type, dev_idx))
    if base is None:
        if dev_type == "cuda" and torch.cuda.is_available():
            major, minor = torch.cuda.get_device_capability(dev_idx)
            gpu_name = torch.cuda.get_device_name(dev_idx)
            if major >= 8:
                base = PlatformProfile(
                    name="sm80_plus",
                    device_name=gpu_name,
                    capability=(major, minor),
                    native_bf16=True,
                    default_amp_precision="bf16_amp",
                    default_amp_dtype=torch.bfloat16,
                    scan_backend="sm80_sram",
                    muon_ns_dtype=torch.float32,
                    triton_num_stages_dot=2,
                    triton_num_stages_o=3,
                )
            elif major == 7:
                base = PlatformProfile(
                    name="sm70_volta",
                    device_name=gpu_name,
                    capability=(major, minor),
                    native_bf16=False,
                    default_amp_precision="fp16_amp",
                    default_amp_dtype=torch.float16,
                    scan_backend="sm70_volta_hmma",
                    muon_ns_dtype=torch.float16,
                    triton_num_stages_dot=1,
                    triton_num_stages_o=1,
                )
            else:
                base = PlatformProfile(
                    name="sm_legacy",
                    device_name=gpu_name,
                    capability=(major, minor),
                    native_bf16=False,
                    default_amp_precision="fp32",
                    default_amp_dtype=torch.float32,
                    scan_backend="ieee",
                    muon_ns_dtype=torch.float32,
                    triton_num_stages_dot=1,
                    triton_num_stages_o=1,
                )
        else:
            base = PlatformProfile(
                name="cpu",
                device_name="cpu",
                capability=(0, 0),
                native_bf16=False,
                default_amp_precision="fp32",
                default_amp_dtype=torch.float32,
                scan_backend="ieee",
                muon_ns_dtype=torch.float32,
                triton_num_stages_dot=1,
                triton_num_stages_o=1,
            )
        _PROFILE_CACHE[(dev_type, dev_idx)] = base

    if scan_override == "auto" and ns_override == "auto":
        return base

    resolved_scan: ScanBackend = base.scan_backend
    if scan_override != "auto":
        resolved_scan = scan_override  # type: ignore[assignment]
    resolved_ns = base.muon_ns_dtype
    if ns_override == "fp32":
        resolved_ns = torch.float32
    elif ns_override == "fp16":
        resolved_ns = torch.float16
    return PlatformProfile(
        name=base.name,
        device_name=base.device_name,
        capability=base.capability,
        native_bf16=base.native_bf16,
        default_amp_precision=base.default_amp_precision,
        default_amp_dtype=base.default_amp_dtype,
        scan_backend=resolved_scan,
        muon_ns_dtype=resolved_ns,
        triton_num_stages_dot=base.triton_num_stages_dot,
        triton_num_stages_o=base.triton_num_stages_o,
    )


def resolve_training_precision(
    requested: str,
    device: torch.device | str | int | None = None,
) -> tuple[str, float]:
    """Resolve CLI ``--precision`` to ``(precision, initial_loss_scale)``.

    - ``"auto"``: ``("bf16_amp", 1.0)`` on SM >= 8.0; ``("fp16_amp", 1024.0)`` on SM 7.x.
    - Explicit ``"bf16_amp"`` on SM < 8.0 raises a clear error because Triton SM70 PTX
      does not support ``.bf16`` instructions.
    """
    prof = get_platform_profile(device)
    if requested == "auto":
        if prof.default_amp_precision == "bf16_amp":
            return "bf16_amp", 1.0
        if prof.default_amp_precision == "fp16_amp":
            return "fp16_amp", 1024.0
        raise RuntimeError(
            f"Unsupported CUDA capability {prof.capability} ({prof.device_name}); "
            "training requires SM >= 7.0 (Volta V100 or newer)."
        )
    if requested == "bf16_amp":
        if not prof.native_bf16:
            raise RuntimeError(
                f"precision='bf16_amp' requires native BF16 hardware (SM >= 8.0), "
                f"but detected {prof.device_name} (CC {prof.capability[0]}.{prof.capability[1]}). "
                "Use --precision auto or --precision fp16_amp on Volta/Turing GPUs."
            )
        return "bf16_amp", 1.0
    if requested == "fp16_amp":
        return "fp16_amp", 1024.0
    raise ValueError(f"Unsupported precision={requested!r}; expected 'auto', 'bf16_amp', or 'fp16_amp'")
