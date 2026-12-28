#!/usr/bin/env python3
"""Muon 优化器（Momentum + Orthogonalization）。

参考 Keller Jordan 等 2024 的 Muon 实现。核心思想：对二维权重矩阵的动量缓冲做
Newton-Schulz 正交化后再更新，使每步更新近似正交矩阵（谱范数 ≈ 1），从而用与
矩阵形状无关的固定步长稳定训练，对 hidden 权重收敛快于 AdamW。

本实现把 Muon 与 AdamW 合并到单个 ``torch.optim.Optimizer`` 子类：
  - ``use_muon=True`` 的 param group（2D hidden 矩阵）走 Muon 更新；
  - ``use_muon=False`` 的 param group（embedding / lm_head / 1D bias / LayerNorm）
    走标准 AdamW 更新。
这样 Accelerate / DDP 只需 prepare 一个 optimizer，梯度累积与 all-reduce 语义不变。

Newton-Schulz 系数 ``(3.4445, -4.7750, 2.0315)`` 取自 Muon 官方调参，对矩阵
奇异值在 [0, 1] 区间做 5 次迭代近似正交化（X <- aX + b X X^T X + c X (X^T X)^2）。

更新缩放：``scale = sqrt(max(fan_out, fan_in) / fan_in)``，使 Muon 更新的有效
学习率与 AdamW 在量级上对齐（AdamW 更新 ~ O(1/sqrt(d))，Muon 正交更新 ~ O(1)，
需按 sqrt(d) 缩放）。
"""

from __future__ import annotations

import torch
from torch.optim.optimizer import Optimizer

from models.utils.platform_kernels import get_platform_profile


def _resolve_ns_dtype(device: torch.device) -> torch.dtype:
    """Resolve Newton-Schulz compute dtype autonomously by hardware platform.

    - SM >= 8.0 (A800/A100/H100): FP32 (unchanged, bitwise-identical to existing runs).
    - SM 7.x (Volta V100 / Turing): FP16 HMMA Tensor Cores (~3.4x faster, ~3e-3 rel diff
      on unit-norm orthogonal matrices, overridable via ``IRIS_MUON_NS_DTYPE=fp32``).
    """
    if device.type != "cuda":
        return torch.float32
    return get_platform_profile(device).muon_ns_dtype


def _newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """对矩阵 G 做 Newton-Schulz 正交化，返回谱范数 ≈ 1 的正交化矩阵。

    G 形状 (d_out, d_in)，迭代 ``X <- a X + b X X^T X + c X (X^T X)^2``。
    当 ``d_out > d_in`` 时先转置到 ``(d_in, d_out)`` 迭代再转置回，避免计算
    ``(d_out, d_out)`` 的大 Gram 矩阵。
    系数 ``(3.4445, -4.7750, 2.0315)`` 在 [0,1] 奇异值区间 5 步收敛。
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.t()
    # 归一化到谱范数 ≤ 1（避免迭代发散）；用 G 的 Frobenius 范数上界估计谱范数。
    X = X / (X.norm() + 1e-7)
    ns_dtype = _resolve_ns_dtype(G.device)
    if ns_dtype == torch.float16 and min(X.size(0), X.size(1)) >= 16:
        X16 = X.to(torch.float16)
        for _ in range(steps):
            A = X16 @ X16.t()          # (min_d, min_d)
            B = A @ X16                # (min_d, max_d)
            X16 = (a * X16 + b * B + c * (A @ B)).to(torch.float16)
        X = X16.float()
    else:
        for _ in range(steps):
            A = X @ X.t()          # (min_d, min_d)
            B = A @ X              # (min_d, max_d)
            X = a * X + b * B + c * (A @ B)
    if transposed:
        X = X.t()
    return X


def _newton_schulz_batched(G_batch: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """对一批 2D 矩阵 ``(N, r, c)`` 做 batched Newton-Schulz 正交化。

    优先在 ``r <= c`` 形状上执行 5 次 ``torch.bmm`` 迭代（若 ``r > c`` 则自动转置）。
    """
    assert G_batch.ndim == 3
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G_batch.float()
    transposed = X.size(1) > X.size(2)
    if transposed:
        X = X.transpose(1, 2).contiguous()
    norms = X.flatten(1).norm(dim=1).view(-1, 1, 1)
    X = X / (norms + 1e-7)
    ns_dtype = _resolve_ns_dtype(G_batch.device)
    if ns_dtype == torch.float16 and min(X.size(1), X.size(2)) >= 16:
        X16 = X.to(torch.float16)
        for _ in range(steps):
            A = torch.bmm(X16, X16.transpose(1, 2))  # (N, r, r)
            B = torch.bmm(A, X16)                    # (N, r, c)
            X16 = (a * X16 + b * B + c * torch.bmm(A, B)).to(torch.float16)
        X = X16.float()
    else:
        for _ in range(steps):
            A = torch.bmm(X, X.transpose(1, 2))  # (N, r, r)
            B = torch.bmm(A, X)                  # (N, r, c)
            X = a * X + b * B + c * torch.bmm(A, B)
    if transposed:
        X = X.transpose(1, 2)
    return X


class Muon(Optimizer):
    """Muon + AdamW 复合优化器。

    Args:
        params: 参数组列表，每组可带 ``use_muon``（bool，默认 True）和
            ``weight_decay``。``use_muon=False`` 的组走 AdamW。
        lr: Muon 组的基础学习率（AdamW 组用同一 lr）。
        momentum: Muon 动量系数（默认 0.95）。
        nesterov: Muon 是否用 Nesterov 动量（默认 True）。
        ns_steps: Newton-Schulz 迭代次数（默认 5）。
        adamw_betas: AdamW 组的 betas。
        adamw_eps: AdamW 组的 eps。
    """

    def __init__(
        self,
        params,
        lr: float = 0.02,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        adamw_betas=(0.9, 0.95),
        adamw_eps: float = 1e-8,
    ):
        if lr <= 0:
            raise ValueError(f"lr 必须为正: {lr}")
        defaults = dict(
            lr=lr,
            momentum=momentum,
            nesterov=nesterov,
            ns_steps=ns_steps,
            adamw_betas=adamw_betas,
            adamw_eps=adamw_eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group["lr"]
            momentum = group["momentum"]
            nesterov = group["nesterov"]
            ns_steps = group["ns_steps"]
            beta1, beta2 = group["adamw_betas"]
            adamw_eps = group["adamw_eps"]
            use_muon = group.get("use_muon", True)
            weight_decay = group.get("weight_decay", 0.0)
            muon_chunks = group.get("muon_chunks", 1)

            muon_params = []
            adamw_params = []
            for p in group["params"]:
                if p.grad is None:
                    continue
                if use_muon and p.ndim >= 2:
                    muon_params.append(p)
                else:
                    adamw_params.append(p)

            if muon_params:
                self._muon_group_step(
                    muon_params,
                    lr,
                    momentum,
                    nesterov,
                    ns_steps,
                    weight_decay,
                    chunks=muon_chunks,
                )
            if adamw_params:
                self._adamw_group_step(
                    adamw_params,
                    lr,
                    beta1,
                    beta2,
                    adamw_eps,
                    weight_decay,
                )

        return loss

    def _muon_group_step(
        self,
        params: list[torch.Tensor],
        lr: float,
        momentum: float,
        nesterov: bool,
        ns_steps: int,
        weight_decay: float,
        chunks: int = 1,
        grads_override: list[torch.Tensor] | None = None,
    ):
        """整组参数批量执行 Muon 更新（foreach 动量 + 按形状分桶 batched Newton-Schulz）。"""
        if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
            raise ValueError(f"muon_chunks 必须为正整数: {chunks!r}")

        if chunks > 1:
            for p in params:
                if p.ndim != 2 or p.shape[0] % chunks != 0:
                    raise ValueError(
                        f"muon_chunks={chunks} 需要 2D 且第 0 维可整除 {chunks} 的参数，"
                        f"实际形状 {tuple(p.shape)}"
                    )

        # 按 (device, dtype) 分组执行 foreach 动量与 Nesterov 更新，保持精确的 per-param state dict。
        by_dev_dtype: dict[tuple[torch.device, torch.dtype], list[int]] = {}
        bufs: list[torch.Tensor] = []
        grads: list[torch.Tensor] = []
        for idx, p in enumerate(params):
            g = grads_override[idx] if grads_override is not None else p.grad
            state = self.state[p]
            if "momentum_buffer" not in state:
                state["momentum_buffer"] = torch.zeros_like(g)
            bufs.append(state["momentum_buffer"])
            grads.append(g)
            by_dev_dtype.setdefault((p.device, p.dtype), []).append(idx)

        g_effs: list[torch.Tensor | None] = [None] * len(params)
        for indices in by_dev_dtype.values():
            sub_bufs = [bufs[i] for i in indices]
            sub_grads = [grads[i] for i in indices]
            torch._foreach_mul_(sub_bufs, momentum)
            torch._foreach_add_(sub_bufs, sub_grads)
            if nesterov:
                sub_eff = torch._foreach_add(sub_grads, sub_bufs, alpha=momentum)
                for i, eff in zip(indices, sub_eff):
                    g_effs[i] = eff
            else:
                for i, buf in zip(indices, sub_bufs):
                    g_effs[i] = buf

        # 拆块并展平为 2D 矩阵，高矩阵转置后按 (min_d, max_d, device) 分桶批量正交化。
        buckets: dict[tuple[int, int, torch.device], list[tuple[torch.Tensor, int, int, bool]]] = {}
        scales: list[float] = [1.0] * len(params)
        param_parts: list[list[torch.Tensor | None]] = [[None] * chunks for _ in range(len(params))]

        for idx, p in enumerate(params):
            g_eff = g_effs[idx]
            orig_shape = g_eff.shape
            if chunks == 1:
                mat = g_eff.view(orig_shape[0], -1) if g_eff.ndim > 2 else g_eff
                r, c = mat.shape
                is_tall = r > c
                slice_2d = mat.t() if is_tall else mat
                key = (c, r, p.device) if is_tall else (r, c, p.device)
                buckets.setdefault(key, []).append((slice_2d, idx, 0, is_tall))
                d_out = orig_shape[0]
                d_in = p.numel() // d_out
                scales[idx] = max(1.0, (d_out / d_in) ** 0.5)
            else:
                parts = g_eff.chunk(chunks, dim=0)
                part_out, part_in = parts[0].shape
                scales[idx] = max(1.0, (part_out / part_in) ** 0.5)
                is_tall = part_out > part_in
                key = (part_in, part_out, p.device) if is_tall else (part_out, part_in, p.device)
                bucket = buckets.setdefault(key, [])
                for ci, part in enumerate(parts):
                    slice_2d = part.t() if is_tall else part
                    bucket.append((slice_2d, idx, ci, is_tall))

        for items in buckets.values():
            G_batch = torch.stack([it[0] for it in items], dim=0)
            ortho_batch = _newton_schulz_batched(G_batch, steps=ns_steps)
            for ortho, (_, idx, ci, is_tall) in zip(ortho_batch.unbind(dim=0), items):
                param_parts[idx][ci] = ortho.t() if is_tall else ortho

        # 拼回各参数更新张量，按 (device, dtype) 应用解耦 weight decay，按 scale 应用更新。
        updates: list[torch.Tensor] = []
        for idx, p in enumerate(params):
            if chunks == 1:
                G = param_parts[idx][0].to(p.dtype).reshape_as(p)
            else:
                G = torch.cat(param_parts[idx], dim=0).to(p.dtype)
            updates.append(G)

        if weight_decay != 0:
            wd_factor = 1.0 - lr * weight_decay
            for indices in by_dev_dtype.values():
                torch._foreach_mul_([params[i] for i in indices], wd_factor)

        by_scale: dict[tuple[float, torch.device, torch.dtype], list[int]] = {}
        for idx, p in enumerate(params):
            by_scale.setdefault((scales[idx], p.device, p.dtype), []).append(idx)

        for (scale, _, _), indices in by_scale.items():
            torch._foreach_add_(
                [params[i] for i in indices],
                [updates[i] for i in indices],
                alpha=-lr * scale,
            )

    def _adamw_group_step(
        self,
        params: list[torch.Tensor],
        lr: float,
        beta1: float,
        beta2: float,
        eps: float,
        weight_decay: float,
        grads_override: list[torch.Tensor] | None = None,
    ):
        """整组参数批量执行标准解耦 AdamW 更新（foreach 融合，state dict 100% 兼容）。"""
        by_key: dict[
            tuple[int, torch.device, torch.dtype],
            tuple[list[torch.Tensor], list[torch.Tensor], list[torch.Tensor], list[torch.Tensor]],
        ] = {}

        for idx, p in enumerate(params):
            g = grads_override[idx] if grads_override is not None else p.grad
            state = self.state[p]
            if "step" not in state:
                state["step"] = 0
                state["exp_avg"] = torch.zeros_like(g)
                state["exp_avg_sq"] = torch.zeros_like(g)
            state["step"] += 1
            step = state["step"]
            key = (step, p.device, p.dtype)
            if key not in by_key:
                by_key[key] = ([], [], [], [])
            ps, gs, avgs, sqs = by_key[key]
            ps.append(p)
            gs.append(g)
            avgs.append(state["exp_avg"])
            sqs.append(state["exp_avg_sq"])

        wd_factor = 1.0 - lr * weight_decay
        for (step, _, _), (ps, gs, avgs, sqs) in by_key.items():
            torch._foreach_mul_(avgs, beta1)
            torch._foreach_add_(avgs, gs, alpha=1.0 - beta1)
            torch._foreach_mul_(sqs, beta2)
            torch._foreach_addcmul_(sqs, gs, gs, value=1.0 - beta2)

            bias_c1 = 1.0 - beta1 ** step
            bias_c2 = 1.0 - beta2 ** step
            denoms = torch._foreach_sqrt(sqs)
            torch._foreach_div_(denoms, bias_c2 ** 0.5)
            torch._foreach_add_(denoms, eps)

            if weight_decay != 0:
                torch._foreach_mul_(ps, wd_factor)
            torch._foreach_addcdiv_(ps, avgs, denoms, value=-lr / bias_c1)

    def _muon_update(self, p, g, lr, momentum, nesterov, ns_steps, weight_decay, chunks=1):
        """单个参数的 Muon 更新（保留兼容接口）。"""
        self._muon_group_step(
            [p], lr, momentum, nesterov, ns_steps, weight_decay, chunks=chunks, grads_override=[g]
        )

    def _adamw_update(self, p, g, lr, beta1, beta2, eps, weight_decay):
        """单个参数的 AdamW 更新（保留兼容接口）。"""
        self._adamw_group_step([p], lr, beta1, beta2, eps, weight_decay, grads_override=[g])
