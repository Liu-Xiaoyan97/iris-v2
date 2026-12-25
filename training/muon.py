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


def _newton_schulz(G: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """对矩阵 G 做 Newton-Schulz 正交化，返回谱范数 ≈ 1 的正交化矩阵。

    G 形状 (d_out, d_in)，迭代 ``X <- a X + b X X^T X + c X (X^T X)^2``。
    系数 ``(3.4445, -4.7750, 2.0315)`` 在 [0,1] 奇异值区间 5 步收敛。
    """
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    # 归一化到谱范数 ≤ 1（避免迭代发散）；用 G 的 Frobenius 范数上界估计谱范数。
    X = X / (X.norm() + 1e-7)
    for _ in range(steps):
        A = X @ X.t()          # (d_out, d_out)
        B = A @ X              # (d_out, d_in)
        X = a * X + b * B + c * (A @ B)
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

            for p in group["params"]:
                if p.grad is None:
                    continue

                g = p.grad

                if use_muon and p.ndim >= 2:
                    self._muon_update(
                        p, g, lr, momentum, nesterov, ns_steps, weight_decay, chunks=muon_chunks
                    )
                else:
                    self._adamw_update(p, g, lr, beta1, beta2, adamw_eps, weight_decay)

        return loss

    def _muon_update(self, p, g, lr, momentum, nesterov, ns_steps, weight_decay, chunks=1):
        """Muon 更新：momentum buffer -> 正交化 -> 缩放 -> 减去。"""
        if isinstance(chunks, bool) or not isinstance(chunks, int) or chunks < 1:
            raise ValueError(f"muon_chunks 必须为正整数: {chunks!r}")
        state = self.state[p]
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros_like(g)
        buf = state["momentum_buffer"]

        buf.mul_(momentum).add_(g)
        if nesterov:
            g_eff = g.add(buf, alpha=momentum)
        else:
            g_eff = buf

        # Newton-Schulz 正交化（需要 2D）。>2D 参数把前两维外的维度合并；
        # chunks > 1 时沿 dim=0 分块独立正交化（例如 kernel_proj 拆为 read/write/decay）。
        orig_shape = g_eff.shape
        if chunks == 1:
            if g_eff.ndim > 2:
                g_eff = g_eff.view(g_eff.shape[0], -1)
            G = _newton_schulz(g_eff, steps=ns_steps)
            G = G.to(p.dtype).view_as(p)

            # 更新缩放：sqrt(max(fan_out, fan_in) / fan_in) 对齐 AdamW 量级。
            d_out = orig_shape[0]
            d_in = p.numel() // d_out
            scale = max(1.0, (d_out / d_in) ** 0.5)
        else:
            if p.ndim != 2 or orig_shape[0] % chunks != 0:
                raise ValueError(
                    f"muon_chunks={chunks} 需要 2D 且第 0 维可整除 {chunks} 的参数，"
                    f"实际形状 {tuple(orig_shape)}"
                )
            parts = g_eff.chunk(chunks, dim=0)
            ortho_parts = [_newton_schulz(part, steps=ns_steps) for part in parts]
            G = torch.cat(ortho_parts, dim=0).to(p.dtype)
            part_out, part_in = parts[0].shape
            scale = max(1.0, (part_out / part_in) ** 0.5)

        if weight_decay != 0:
            p.mul_(1 - lr * weight_decay)
        p.add_(G, alpha=-lr * scale)

    def _adamw_update(self, p, g, lr, beta1, beta2, eps, weight_decay):
        """标准 AdamW 更新（解耦 weight decay）。"""
        state = self.state[p]
        if "step" not in state:
            state["step"] = 0
            state["exp_avg"] = torch.zeros_like(g)
            state["exp_avg_sq"] = torch.zeros_like(g)
        state["step"] += 1
        exp_avg = state["exp_avg"]
        exp_avg_sq = state["exp_avg_sq"]
        step = state["step"]

        exp_avg.mul_(beta1).add_(g, alpha=1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(g, g, value=1 - beta2)

        bias_c1 = 1 - beta1 ** step
        bias_c2 = 1 - beta2 ** step
        denom = (exp_avg_sq.sqrt() / (bias_c2 ** 0.5)).add_(eps)
        update = (exp_avg / bias_c1) / denom

        if weight_decay != 0:
            p.mul_(1 - lr * weight_decay)
        p.add_(update, alpha=-lr)
