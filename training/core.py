"""IRIS-147M 的优化器分组、学习率日程和顺序分片。"""
import hashlib
import math

import torch

from .muon import Muon


def fingerprint(model):
    h = hashlib.sha256()
    for name, value in model.named_parameters():
        h.update(name.encode() + b"\0")
        h.update(str(tuple(value.shape)).encode() + b"\0")
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class CountedMuon(Muon):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.successful_steps = 0

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None or any(
            x.grad is None for group in self.param_groups for x in group["params"]
        ):
            raise RuntimeError("Missing gradient or unsupported closure")
        super().step()
        self.successful_steps += 1


def make_optimizer(model, p):
    hidden, local, adam = [], [], []
    for name, value in model.named_parameters():
        embedding = any(k in name for k in ("embed", "wte", "wpe", "lm_head")) or name.endswith("head")
        if value.ndim >= 2 and not embedding:
            (hidden if value.ndim == 2 else local).append(value)
        else:
            adam.append(value)
    wd = p["optimizer"]["weight_decay"]
    groups = [
        dict(params=hidden, use_muon=True, weight_decay=wd, lr_scale=2, role="hidden_muon"),
        dict(params=local, use_muon=True, weight_decay=wd, lr_scale=1, role="local_muon"),
        dict(params=adam, use_muon=False, weight_decay=0., lr_scale=1, role="adamw"),
    ]
    ids = [id(x) for group in groups for x in group["params"]]
    count = len(list(model.parameters()))
    if len(ids) != len(set(ids)) or len(ids) != count:
        raise RuntimeError("Optimizer groups must cover every parameter exactly once")
    if p.get("optimizer_state_count", count) != count:
        raise RuntimeError("Prepared optimizer parameter tensor count changed")
    p["optimizer_state_count"] = count
    if model.wte.weight is not model.lm_head.weight:
        raise RuntimeError("Input/output embeddings must be tied")
    if any(q.dtype != torch.float32 for q in model.parameters()):
        raise RuntimeError("Optimizer requires FP32 model parameters")
    o = p["optimizer"]
    return CountedMuon(
        groups, lr=o["learning_rate"], momentum=o["momentum"], nesterov=o["nesterov"],
        ns_steps=o["ns_steps"], adamw_betas=(o["beta1"], o["beta2"]), adamw_eps=o["epsilon"])


def lr_at(step, p):
    warmup, total, peak = p["warmup_steps"], p["steps"], p["peak_lr"]
    low = peak * p["min_lr_ratio"]
    if step < warmup:
        return low + (peak - low) * (step + 1) / warmup
    return low + .5 * (peak - low) * (1 + math.cos((step - warmup) / (total - warmup) * math.pi))


def micro_plan(mini, local):
    if type(mini) is not int or not 1 <= mini <= local:
        raise ValueError("Invalid microbatch")
    full, tail = divmod(local, mini)
    return [mini] * full + ([tail] if tail else [])


class RankBatchSampler:
    def __init__(self, total, steps, global_batch, rank, world, start_step=0):
        assert (global_batch % world == 0 and total >= steps * global_batch
                and 0 <= rank < world and 0 <= start_step <= steps)
        self.steps, self.start_step = steps, start_step
        self.batch, self.rank, self.local = global_batch, rank, global_batch // world

    def __iter__(self):
        for step in range(self.start_step, self.steps):
            start = step * self.batch + self.rank * self.local
            yield list(range(start, start + self.local))

    def __len__(self):
        return self.steps - self.start_step


def collate(rows):
    return {key: torch.tensor([row[key] for row in rows], dtype=torch.long) for key in rows[0]}


class IndexedData(torch.utils.data.Dataset):
    def __init__(self, path, seq):
        from .data import ChunkDataset
        self.base = ChunkDataset(path, seq_len=seq)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        return {**self.base[index], "global_index": index}


def finite(values):
    checks = [torch.isfinite(x).all() for x in values if isinstance(x, torch.Tensor) and x.is_floating_point()]
    return not checks or bool(torch.stack(checks).all().item())
