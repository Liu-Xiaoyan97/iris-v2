"""BF16 AMP；FP32 权重、梯度、优化器状态；完整有效步，无重试。"""
from contextlib import nullcontext
import hashlib
import math
import random
import time

import numpy as np
import torch
import torch.distributed as dist

from .core import finite, lr_at, micro_plan


def collective_ok(ok, device, message):
    value = torch.tensor(int(ok), device=device, dtype=torch.int32)
    if dist.is_initialized():
        dist.all_reduce(value, op=dist.ReduceOp.MIN)
    if not value.item():
        raise RuntimeError(message)


def train(model, opt, loader, device, p, mini, steps, on_step=None, *, start_step=0,
          initial_ema=0.0, initial_grad_history=None, rng_state=None):
    if p["precision"] != "bf16_amp" or p["loss_scale"] != 1.0:
        raise ValueError("The engine requires BF16 AMP with loss_scale=1.0")
    if not 0 <= start_step <= steps:
        raise ValueError("Invalid resume step")
    world = dist.get_world_size() if dist.is_initialized() else 1
    rank = dist.get_rank() if dist.is_initialized() else 0
    collective_ok(world == p["world_size"] and p["effective_batch"] % world == 0,
                  device, "World size or global batch changed")
    local = p["effective_batch"] // world
    sizes = micro_plan(mini, local)
    target = local * (p["seq_len"] - 1)
    raw = model.module if hasattr(model, "module") else model
    trace, ema, bad_run = [], float(initial_ema), 0
    history = list(initial_grad_history or [])[-50:]
    iterator = iter(loader)
    if rng_state is not None:
        random.setstate(rng_state["python"])
        np.random.set_state(rng_state["numpy"])
        torch.set_rng_state(rng_state["torch"])
        torch.cuda.set_rng_state(rng_state["cuda"], device=device)
    model.train()
    opt.zero_grad(set_to_none=True)
    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize(device)
    begin = time.perf_counter()
    for step in range(start_step, steps):
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        batch = next(iterator)
        x = batch["input_ids"].to(device, non_blocking=True)
        y = batch["labels"].to(device, non_blocking=True)
        expected_start = step * p["effective_batch"] + rank * local
        indices_ok = torch.equal(batch["global_index"], torch.arange(expected_start, expected_start + local))
        collective_ok(
            tuple(x.shape) == (local, p["seq_len"]) and torch.equal(x, y)
            and bool(y[:, 1:].ne(-100).all()) and indices_ok,
            device, "Global data partition, label shift or mask changed")
        eta = lr_at(step, p)
        for group in opt.param_groups:
            group["lr"] = eta * group["lr_scale"]
        opt.zero_grad(set_to_none=True)
        loss_sum = torch.zeros((), device=device, dtype=torch.float32)
        pos, valid_seen, weights = 0, 0, []
        for j, size in enumerate(sizes):
            end = pos + size
            valid = int(y[pos:end, 1:].ne(-100).sum().item())
            valid_seen += valid
            weights.append(valid / target)
            sync = model.no_sync() if hasattr(model, "no_sync") and j < len(sizes) - 1 else nullcontext()
            with sync:
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    loss = model(input_ids=x[pos:end], labels=y[pos:end]).loss * (valid / target)
                collective_ok(loss.dtype == torch.float32 and bool(torch.isfinite(loss)), device,
                              "Nonfinite or non-FP32 loss")
                loss.backward()
                loss_sum += loss.detach()
            pos = end
        collective_ok(pos == local and valid_seen == target and abs(sum(weights) - 1) < 1e-12,
                      device, "Incomplete optimizer-step supervision")
        grads = [q.grad for q in raw.parameters()]
        collective_ok(all(g is not None and g.dtype == torch.float32 for g in grads)
                      and finite(grads), device, "Missing, nonfinite or non-FP32 gradient")
        norm = torch.stack(torch._foreach_norm(grads)).float().square().sum().sqrt().item()
        maximum = torch.stack([g.detach().abs().max() for g in grads]).max().item()
        collective_ok(
            math.isfinite(norm) and math.isfinite(maximum)
            and norm <= p["hard_raw_grad_norm"] and maximum <= p["hard_max_abs_grad"],
            device, f"BF16 gradient failed at step {step + 1}; norm={norm}, max={maximum}")
        if len(history) >= 10:
            ordered = sorted(history[-50:])
            ref = ordered[len(ordered) // 2]
            bad = norm > p["relative_grad_absolute_floor"] and norm / max(ref, 1e-3) > p["relative_grad_ratio"]
            bad_run = bad_run + 1 if bad else 0
            collective_ok(bad_run < p["consecutive_anomaly_steps"], device, "Sustained gradient divergence")
        ema = norm if step == 0 else .9 * ema + .1 * norm
        clip = 5. if step < p["warmup_steps"] else min(5., max(1., 2 * ema))
        torch.nn.utils.clip_grad_norm_(raw.parameters(), clip, error_if_nonfinite=True)
        if torch.is_autocast_enabled():
            raise RuntimeError("Optimizer must run outside autocast")
        # A small weight sample proves that a successful counted step also updates weights.
        blocks = getattr(raw, "block", None) or getattr(raw, "blocks")
        mixer0 = blocks[0].mixer
        probe = getattr(mixer0, "out_proj", getattr(mixer0, "in_proj", None)).weight
        before = probe.detach().reshape(-1)[:256].clone()
        previous = opt.successful_steps
        opt.step()
        changed = not torch.equal(before, probe.detach().reshape(-1)[:256])
        collective_ok(opt.successful_steps == previous + 1 and changed, device,
                      "Optimizer step skipped or sampled weights did not update")
        params = list(raw.parameters())
        states = [v for state in opt.state.values() for v in state.values() if isinstance(v, torch.Tensor)]
        collective_ok(
            len(opt.state) == len(params) == p["optimizer_state_count"]
            and all(q.dtype == torch.float32 for q in params)
            and all(not v.is_floating_point() or v.dtype == torch.float32 for v in states)
            and finite(params) and finite(states),
            device, "Nonfinite or non-FP32 model/optimizer state")
        collective_ok(all(state.get("step", step + 1) == step + 1 for state in opt.state.values()),
                      device, "Adam optimizer step counter mismatch")
        opt.zero_grad(set_to_none=True)
        if dist.is_initialized():
            dist.all_reduce(loss_sum)
            loss_sum /= world
        torch.cuda.synchronize(device)
        duration = torch.tensor(time.perf_counter() - started, device=device, dtype=torch.float64)
        if dist.is_initialized():
            dist.all_reduce(duration, op=dist.ReduceOp.MAX)
        free, total = torch.cuda.mem_get_info(device)
        row = dict(
            step=step + 1, loss=loss_sum.item(), raw_grad_norm=norm, max_abs_grad=maximum,
            clip_threshold=clip, grad_norm_ema=ema, lr=eta,
            group_lrs=[g["lr"] for g in opt.param_groups],
            samples_seen=(step + 1) * p["effective_batch"],
            input_tokens=(step + 1) * p["effective_batch"] * p["seq_len"],
            supervised_tokens=(step + 1) * p["effective_batch"] * (p["seq_len"] - 1),
            rank=rank, world_size=world, rank_samples_seen=(step + 1) * local,
            rank_global_start=expected_start, rank_global_end_exclusive=expected_start + local,
            rank_input_sha256=hashlib.sha256(batch["input_ids"].contiguous().numpy().tobytes()).hexdigest(),
            micro_plan=sizes, micro_loss_weights=weights, rank_valid_tokens=valid_seen,
            global_valid_tokens=valid_seen * world, optimizer_successful_steps=opt.successful_steps,
            precision="bf16_amp", amp_dtype="torch.bfloat16", loss_scale=1.0,
            weight_dtype="torch.float32", gradient_dtype="torch.float32",
            optimizer_state_dtype="torch.float32", sampled_parameter_updated=changed,
            optimizer_step_skipped=False, grads_finite=True, parameters_finite=True, optimizer_finite=True,
            seconds=duration.item(),
            input_tokens_per_second=p["effective_batch"] * p["seq_len"] / duration.item(),
            allocated_peak_GiB=torch.cuda.max_memory_allocated(device) / 2**30,
            reserved_peak_GiB=torch.cuda.max_memory_reserved(device) / 2**30,
            free_GiB=free / 2**30,
            nonallocator_GiB=max(0, total - free - torch.cuda.memory_reserved(device)) / 2**30,
            total_GiB=torch.cuda.get_device_properties(device).total_memory / 2**30)
        trace.append(row)
        history.append(norm)
        history = history[-50:]
        if on_step:
            on_step(row, raw, opt)
    torch.cuda.synchronize(device)
    return trace, time.perf_counter() - begin
