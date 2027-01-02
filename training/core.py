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
    token_emb = getattr(model, "we", None) or getattr(model, "wte", None)
    if token_emb is None:
        raise RuntimeError("Model must define token embedding `we` or `wte`")
    token_weight = token_emb.weight
    if getattr(model.config, "tie_word_embeddings", True) and token_weight is not model.lm_head.weight:
        raise RuntimeError("Input/output embeddings must be tied when tie_word_embeddings=True")
    mup_enabled = bool(p.get("mup"))
    hidden, gate, local, adam = [], [], [], []
    adamw_embed, adamw_state = [], []
    multi_slot = getattr(model.config, "num_slots", 1) > 1
    gate_chunks = 2 if getattr(model.config, "decay_lora_rank", 0) > 0 else 3
    seen = set()
    for name, value in model.named_parameters():
        if not value.requires_grad or id(value) in seen:
            continue
        seen.add(id(value))
        embedding = (
            value is token_weight
            or value is model.lm_head.weight
            or any(k in name for k in ("embed", "wte", "wpe", "lm_head"))
            or name == "we.weight"
            or name.endswith(".we.weight")
            or name.endswith("head")
            or name.endswith("head.weight")
        )
        is_retention_prior = (
            name == "retention_prior" or name.endswith(".retention_prior")
        )
        is_v5_adam = (
            name
            in (
                "r_bias",
                "w_bias",
                "replenish_scale_h47",
                "state_gate_w",
                "state_energy_proj.weight",
                "res_xm_scale",
                "res_xf_scale",
                "res_ffn_scale",
                "res_hist_scale",
                "res_out_scale",
                "content_norm_weight",
                "agree_energy_proj.weight",
                "cg_direct_skip.weight",
                "og_direct_skip.weight",
                "prev_ec_beta_proj.weight",
                "prev_ec_erase_proj.weight",
                "prev_ec_og_proj.weight",
                "prev_ec_decay_proj.weight",
                "prev_ec_vg_proj.weight",
                "prev_ec_og_skip.weight",
                "prev_ec_cg_skip.weight",
                "prev_og_beta_proj.weight",
                "prev_og_erase_proj.weight",
                "ec_bus_alpha",
                "ec_alpha_proj.weight",
                "ffn_res_gate_ec.weight",
                "ffn_res_gate_og.weight",
                "vprev_gate.weight",
            )
            or name.endswith(
                (
                    ".r_bias",
                    ".w_bias",
                    ".replenish_scale_h47",
                    ".state_gate_w",
                    ".state_energy_proj.weight",
                    ".res_xm_scale",
                    ".res_xf_scale",
                    ".res_ffn_scale",
                    ".res_hist_scale",
                    ".res_out_scale",
                    ".content_norm_weight",
                    ".agree_energy_proj.weight",
                    ".cg_direct_skip.weight",
                    ".og_direct_skip.weight",
                    ".prev_ec_beta_proj.weight",
                    ".prev_ec_erase_proj.weight",
                    ".prev_ec_og_proj.weight",
                    ".prev_ec_decay_proj.weight",
                    ".prev_ec_vg_proj.weight",
                    ".prev_ec_og_skip.weight",
                    ".prev_ec_cg_skip.weight",
                    ".prev_og_beta_proj.weight",
                    ".prev_og_erase_proj.weight",
                    ".ec_bus_alpha",
                    ".ec_alpha_proj.weight",
                    ".ffn_res_gate_ec.weight",
                    ".ffn_res_gate_og.weight",
                    ".vprev_gate.weight",
                )
            )
        )
        is_gate_proj = (
            multi_slot
            and value.ndim == 2
            and value.shape[0] % gate_chunks == 0
            and (name == "kernel_proj.weight" or name.endswith(".kernel_proj.weight"))
        )
        is_matrix = sum(d > 1 for d in value.shape) >= 2
        if is_matrix and not embedding and not is_retention_prior and not is_v5_adam:
            if is_gate_proj:
                gate.append(value)
            elif value.ndim == 2:
                hidden.append(value)
            else:
                local.append(value)
        else:
            if mup_enabled:
                is_token_embedding = (
                    value is token_weight
                    or value is model.lm_head.weight
                    or name == "we.weight"
                    or name.endswith(".we.weight")
                    or name in ("lm_head.weight",)
                )
                is_state_gate = name == "state_gate_w" or name.endswith(".state_gate_w")
                if is_token_embedding:
                    adamw_embed.append(value)
                elif is_state_gate:
                    adamw_state.append(value)
                else:
                    adam.append(value)
            else:
                adam.append(value)
    wd = p["optimizer"]["weight_decay"]
    if mup_enabled:
        mp = p["mup"]
        if mp.get("enabled") is not True:
            raise RuntimeError("MuP policy metadata must have enabled=True")
        embed_lr_scale = mp["embed_lr_scale"]
        state_lr_scale = mp["state_lr_scale"]
        if not (
            math.isfinite(embed_lr_scale)
            and embed_lr_scale > 0
            and math.isfinite(state_lr_scale)
            and state_lr_scale > 0
        ):
            raise RuntimeError("MuP LR scales must be positive finite numbers")
        if mp.get("width_mult") == 0.25:
            if embed_lr_scale != 2.0 or state_lr_scale != 2.0:
                raise RuntimeError("MuP d128 requires embed_lr_scale==state_lr_scale==2.0")
            if not all((hidden, gate, local, adamw_embed, adamw_state, adam)):
                raise RuntimeError("MuP d128 optimizer groups must all be non-empty")
        groups = [
            dict(
                params=hidden,
                use_muon=True,
                weight_decay=wd,
                lr_scale=p.get("hidden_lr_multiplier", 2),
                muon_chunks=1,
                role="hidden_muon",
            ),
        ]
        if gate:
            groups.append(
                dict(
                    params=gate,
                    use_muon=True,
                    weight_decay=wd,
                    lr_scale=p.get("hidden_lr_multiplier", 2),
                    muon_chunks=gate_chunks,
                    role="gate_muon",
                )
            )
        groups.extend([
            dict(params=local, use_muon=True, weight_decay=wd, lr_scale=1, muon_chunks=1, role="local_muon"),
            dict(params=adamw_embed, use_muon=False, weight_decay=0., lr_scale=embed_lr_scale, role="adamw_embed"),
            dict(params=adamw_state, use_muon=False, weight_decay=0., lr_scale=state_lr_scale, role="adamw_state"),
            dict(params=adam, use_muon=False, weight_decay=0., lr_scale=1, role="adamw"),
        ])
    else:
        groups = [
            dict(
                params=hidden,
                use_muon=True,
                weight_decay=wd,
                lr_scale=p.get("hidden_lr_multiplier", 2),
                muon_chunks=1,
                role="hidden_muon",
            ),
        ]
        if gate:
            groups.append(
                dict(
                    params=gate,
                    use_muon=True,
                    weight_decay=wd,
                    lr_scale=p.get("hidden_lr_multiplier", 2),
                    muon_chunks=gate_chunks,
                    role="gate_muon",
                )
            )
        groups.extend([
            dict(params=local, use_muon=True, weight_decay=wd, lr_scale=1, muon_chunks=1, role="local_muon"),
            dict(params=adam, use_muon=False, weight_decay=0., lr_scale=1, role="adamw"),
        ])
    ids = [id(x) for group in groups for x in group["params"]]
    count = sum(1 for q in model.parameters() if q.requires_grad)
    if len(ids) != len(set(ids)) or len(ids) != count:
        raise RuntimeError("Optimizer groups must cover every parameter exactly once")
    if p.get("optimizer_state_count", count) != count:
        raise RuntimeError("Prepared optimizer parameter tensor count changed")
    p["optimizer_state_count"] = count
    if any(q.dtype != torch.float32 for q in model.parameters()):
        raise RuntimeError("Optimizer requires FP32 model parameters")
    o = p["optimizer"]
    return CountedMuon(
        groups, lr=o["learning_rate"], momentum=o["momentum"], nesterov=o["nesterov"],
        ns_steps=o["ns_steps"], adamw_betas=(o["beta1"], o["beta2"]), adamw_eps=o["epsilon"])


def lr_at(step, p):
    warmup, total, peak = p["warmup_steps"], p["steps"], p["peak_lr"]
    low = p["min_lr"] if "min_lr" in p else peak * p["min_lr_ratio"]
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
