"""从独立日程训练 IRIS-147M，或恢复本入口生成的同日程检查点。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from iris import IrisConfig, IrisForCausalLM, count_params
from training import core, engine

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    with path.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def arguments():
    budgets = read(ROOT / "configs/budgets.json")
    variants = read(ROOT / "configs/variants.json")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, required=True, help="含 train/*.parquet 的目录")
    cli.add_argument("--output", type=Path, required=True, help="全新运行目录，恢复时也使用新目录")
    cli.add_argument("--budget", choices=budgets, required=True)
    cli.add_argument("--variant", choices=variants, default="B0")
    cli.add_argument("--microbatch", type=int, required=True, help="每卡微批大小")
    cli.add_argument("--seed", type=int, default=2026)
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--save-every", type=int, default=0, help="保存间隔步数，0 表示每约 1B tokens 保存")
    cli.add_argument("--resume", type=Path)
    args = cli.parse_args()
    if args.save_every < 0 or args.workers < 0:
        cli.error("保存间隔和 worker 数不能为负")
    p = read(ROOT / "configs/training.json")
    p.update(budgets[args.budget])
    p.update(variant=args.variant, seed=args.seed, budget=args.budget,
             world_size=int(os.environ.get("WORLD_SIZE", 1)), microbatch=args.microbatch)
    if not 0 < p["warmup_steps"] < p["steps"] or p["effective_batch"] % p["world_size"]:
        cli.error("预热步数须小于总步数，全局批量须能被进程数整除")
    core.micro_plan(args.microbatch, p["effective_batch"] // p["world_size"])
    variant = variants[args.variant]
    cfg = read(ROOT / "iris/config.json")
    if variant["overrides"].keys() - cfg.keys():
        cli.error("变体含模型配置未声明的字段")
    cfg.update(variant["overrides"], ffn_backend=p["ffn_backend"])
    if cfg["main_variant"] != "split-readout" or cfg["max_position_embeddings"] != p["seq_len"]:
        cli.error("当前入口使用 SR 和固定训练长度")
    p.update(config=cfg, parameters=variant["parameters"])
    return args, p


def source_digest():
    files = [ROOT / "train.py"]
    for folder in ("iris", "training"):
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def revision():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def enable_recompute(model, n):
    if not 0 <= n <= len(model.blocks):
        raise ValueError("重算层数超出模型深度")
    for block in model.blocks[:n]:
        original = block.forward

        def recompute(h, past_key_value=None, use_cache=False, _forward=original):
            if torch.is_grad_enabled() and not use_cache and past_key_value is None:
                return checkpoint(_forward, h, use_reentrant=False, preserve_rng_state=True)
            return _forward(h, past_key_value, use_cache)

        block.forward = recompute


def capture_rng(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(python=random.getstate(), numpy=(name, keys.tolist(), pos, gaussian, cached),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state(device))


def run(args, p, device, rank):
    world = p["world_size"]
    out = args.output.resolve()
    if rank == 0:
        out.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    torch.manual_seed(p["seed"])
    random.seed(p["seed"] + rank)
    np.random.seed(p["seed"] + rank)
    model = IrisForCausalLM(IrisConfig.from_dict(p["config"]))
    if count_params(model) != p["parameters"]:
        raise ValueError("实际参数量与 variants.json 不符")
    p["initial_sha256"] = core.fingerprint(model)
    p["source"] = source_digest()
    data = core.IndexedData(args.data, p["seq_len"])
    need = p["steps"] * p["effective_batch"]
    if len(data) < need:
        raise ValueError(f"数据只有 {len(data)} 行，当前预算需要 {need} 行")
    p["prefix_manifest"] = data.base.manifest_prefix_hash(need)
    p["input_tokens"] = need * p["seq_len"]
    p["supervised_tokens"] = need * (p["seq_len"] - 1)
    torch.cuda.manual_seed(p["seed"] + rank)
    model.to(device)
    enable_recompute(model, p["recompute_blocks"])
    optimizer = core.make_optimizer(model, p)
    start, ema, history, rng = 0, 0., [], None
    if args.resume:
        if read(args.resume / "policy.json") != p:
            raise ValueError("恢复需要相同的模型、数据前缀清单、进程数、代码和训练日程")
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=True)
        start, ema, history = state["step"], state["ema"], state["history"]
        if not 0 < start < p["steps"]:
            raise ValueError("检查点已完成或不属于这个日程")
        model.load_state_dict(torch.load(args.resume / "pytorch_model.bin",
                                         map_location="cpu", weights_only=True), strict=True)
        optimizer.load_state_dict(state["optimizer"])
        optimizer.successful_steps = start
        rng = state["rng"][rank]
        name, keys, pos, gaussian, cached = rng["numpy"]
        rng["numpy"] = (name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached)
        del state
    if rank == 0:
        write(out / "run.json", dict(policy=p, revision=revision(), data=str(args.data.resolve()),
                                     resume=str(args.resume.resolve()) if args.resume else None,
                                     start_step=start, torch=str(torch.__version__), cuda=torch.version.cuda,
                                     gpu=torch.cuda.get_device_name(device), save_every=args.save_every))
    sampler = core.RankBatchSampler(len(data), p["steps"], p["effective_batch"], rank, world, start)
    loader = torch.utils.data.DataLoader(data, batch_sampler=sampler, collate_fn=core.collate,
                                         num_workers=args.workers, pin_memory=True)
    net = model
    if world > 1:
        net = DistributedDataParallel(model, device_ids=[device.index], broadcast_buffers=False,
                                      gradient_as_bucket_view=True)
    per_step = p["effective_batch"] * p["seq_len"]
    with (out / f"rank{rank}.jsonl").open("x", encoding="utf-8") as log:
        def on_step(row, raw, opt):
            step = row["step"]
            history.append(row["raw_grad_norm"])
            del history[:-50]
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if rank == 0 and (step == 1 or step % 10 == 0 or step == p["steps"]):
                print(step, row["input_tokens"], row["loss"], row["input_tokens_per_second"], flush=True)
            due = (step % args.save_every == 0 if args.save_every else
                   step * per_step // 10**9 > (step - 1) * per_step // 10**9)
            if not due and step != p["steps"]:
                return
            states = [capture_rng(device)]
            if world > 1:
                local = states[0]
                states = [None] * world
                dist.all_gather_object(states, local)
            if rank == 0:
                tmp = out / f".checkpoint-{step}.tmp"
                tmp.mkdir()
                raw.save_pretrained(tmp)
                write(tmp / "policy.json", p)
                torch.save(dict(step=step, ema=row["grad_norm_ema"], history=history,
                                optimizer=opt.state_dict(), rng=states), tmp / "training_state.pt")
                tmp.rename(out / f"checkpoint-{step}")
            if world > 1:
                dist.barrier()

        rows, elapsed = engine.train(net, optimizer, loader, device, p, args.microbatch,
                                     p["steps"], on_step, start_step=start, initial_ema=ema,
                                     initial_grad_history=history, rng_state=rng)
    if rank == 0:
        write(out / "result.json", dict(start_step=start, last=rows[-1], elapsed_s=elapsed,
              checkpoint=f"checkpoint-{p['steps']}", steps_this_segment=len(rows),
              tokens_per_s=len(rows) * per_step / sum(r["seconds"] for r in rows)))


if __name__ == "__main__":
    args, policy = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要 NVIDIA CUDA 和 Triton")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    if policy["world_size"] > 1:
        dist.init_process_group("nccl")
    try:
        run(args, policy, device, dist.get_rank() if dist.is_initialized() else 0)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
