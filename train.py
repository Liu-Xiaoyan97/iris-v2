"""训练 Iris 模型（对齐 RWKV-7 native 的 Muon + Warmup-Cosine 配方，支持保存与精确断点续训）。"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.checkpoint import checkpoint

from models import IrisConfig, IrisForCausalLM, count_params
from models.utils.platform_kernels import get_platform_profile, resolve_training_precision
from training import core, engine, mup

ROOT = Path(__file__).resolve().parent


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, data):
    with Path(path).open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")


def arguments():
    cli = argparse.ArgumentParser(description=__doc__)
    # 数据与输出
    cli.add_argument("--data", type=Path, required=True, help="含 train/*.parquet 的 SlimPajama 目录")
    cli.add_argument("--output", type=Path, required=True, help="全新运行目录（续训时也使用新目录）")
    cli.add_argument("--resume", type=Path, default=None, help="中途检查点目录，例如 runs/xxx/checkpoint-200")
    cli.add_argument(
        "--allow-code-change",
        action="store_true",
        help="允许在 --resume 时仅忽略源码哈希差异（模型、数据前缀、优化器与训练日程仍必须完全一致）",
    )
    cli.add_argument("--workers", type=int, default=2)
    cli.add_argument("--save-every", type=int, default=200, help="保存间隔步数（0 表示仅在末步保存）")
    cli.add_argument("--keep-checkpoints", type=int, default=2, help="最多保留最近多少个中途检查点（0 表示全部保留）")

    # 训练预算与优化器/规划器（默认对齐 RWKV-7 native 0.25B 配方）
    cli.add_argument("--steps", type=int, default=954, help="总优化步数（0.25B 对应 954）")
    cli.add_argument("--warmup-steps", type=int, default=25, help="线性预热步数")
    cli.add_argument("--effective-batch", type=int, default=256, help="全局有效批大小")
    cli.add_argument("--microbatch", type=int, required=True, help="每卡微批大小")
    cli.add_argument("--seq-len", type=int, default=1024, help="序列长度")
    cli.add_argument("--seed", type=int, default=2027, help="随机种子")
    cli.add_argument("--recompute-blocks", type=int, default=0, help="激活重算前 N 层")
    cli.add_argument(
        "--precision",
        choices=("auto", "bf16_amp", "fp16_amp"),
        default="auto",
        help="混合精度模式：auto 根据 GPU 算力自主选择（SM>=8.0 选 bf16_amp，SM 7.x 如 V100 选 fp16_amp）",
    )

    cli.add_argument("--peak-lr", type=float, default=0.002)
    cli.add_argument(
        "--min-lr",
        type=float,
        default=None,
        help="余弦最低点/尾端目标 LR（现有离散公式末步按公式略高，约 1e-5+2e-10~1e-9）；"
        "优先于 --min-lr-ratio，须 0<min_lr<peak_lr；与显式 --min-lr-ratio 互斥",
    )
    cli.add_argument(
        "--min-lr-ratio",
        type=float,
        default=None,
        help="最低 LR 相对峰值比例（未给 --min-lr 且未显式给本项时默认 0.03；与 --min-lr 互斥）",
    )
    cli.add_argument("--weight-decay", type=float, default=0.1)
    cli.add_argument("--hidden-lr-multiplier", type=float, default=2.0)
    cli.add_argument("--mup", action="store_true", help="启用 μP 宽度缩放（默认关闭，不改变模型架构）")
    cli.add_argument("--mup-base-width", type=int, default=512, help="μP base width（默认 512）")

    # 模型结构（默认 Iris-1C-v4 Plan 1：26 层 × 512 维，8 头 × 64 槽，expansion=1，等参渐宽 FFN）
    cli.add_argument("--vocab-size", type=int, default=50257)
    cli.add_argument("--hidden-size", type=int, default=512)
    cli.add_argument("--n-layer", type=int, default=26)
    cli.add_argument("--num-heads", type=int, default=8)
    cli.add_argument("--expansion", type=int, default=1)
    cli.add_argument("--num-slots", type=int, default=64)
    cli.add_argument("--intermediate-size", type=int, default=None, help="默认 4 * hidden_size")
    cli.add_argument("--ffn-taper-ratio", type=float, default=0.3333333333333333)
    cli.add_argument("--local-kernel-size", type=int, default=4)
    cli.add_argument("--state-norm-eps", type=float, default=0.25)
    cli.add_argument("--decay-lora-rank", type=int, default=64)
    cli.add_argument("--out-gate-rank", type=int, default=96)
    cli.add_argument("--value-gate-rank", type=int, default=64)
    cli.add_argument("--no-value-residual", action="store_true")
    cli.add_argument("--no-write-strength", action="store_true")
    slot_erase_group = cli.add_mutually_exclusive_group()
    slot_erase_group.add_argument("--slot-erase", dest="no_slot_erase", action="store_false")
    slot_erase_group.add_argument("--no-slot-erase", dest="no_slot_erase", action="store_true")
    cli.set_defaults(no_slot_erase=False)
    cli.add_argument("--readout-mode", choices=("read_before_write", "read_after_write"), default="read_before_write")
    cli.add_argument("--gate-granularity", choices=("head", "element"), default="head")
    cli.add_argument("--no-tie-embeddings", action="store_true")
    cli.add_argument("--no-ln0", action="store_true")
    cli.add_argument("--no-retention-prior", action="store_true")
    cli.add_argument(
        "--retention-prior-mode",
        choices=("uniform", "head_stratified"),
        default="head_stratified",
    )
    # Iris-1C-v5 opt-in enhancements (all default False for v3/v4 backward compatibility)
    cli.add_argument("--bandsplit-conv", action="store_true")
    cli.add_argument("--kernel-slot-bias", action="store_true")
    cli.add_argument("--h47-sparse-coupled-erase", action="store_true")
    cli.add_argument("--short-dc-scan", action="store_true")
    cli.add_argument("--state-aware-out-gate", action="store_true")
    # Iris-1C-v6 opt-in enhancements (all default False / 1.0 for v3/v4/v5 backward compatibility)
    cli.add_argument("--use-decoupled-residual-stream", action="store_true")
    cli.add_argument("--residual-x-init", type=float, default=1.0)
    cli.add_argument("--use-content-aware-write-erase", action="store_true")
    # Iris-1C-v7 opt-in enhancements (all default False / "head" for v3..v6 backward compatibility)
    cli.add_argument("--coord-content-gate", action="store_true")
    cli.add_argument("--coord-content-gate-mode", choices=("head", "channel"), default="head")
    cli.add_argument("--dual-key-softerase", action="store_true")
    # Iris-1C-v8 opt-in enhancements (all default False for v3..v7 backward compatibility)
    cli.add_argument("--h47-steep-shifted-erase", action="store_true")
    cli.add_argument("--lm-head-bias", action="store_true")
    cli.add_argument("--agree-sym-skips", action="store_true")
    cli.add_argument("--cross-layer-control-bus", action="store_true")
    cli.add_argument("--ec-cumulative-bus", action="store_true")
    cli.add_argument("--leaky-silu-slot", action="store_true")
    # Iris-1C-v9 opt-in enhancements (all default off/legacy for v3..v8 backward compatibility)
    cli.add_argument(
        "--tied-lm-head-norm-mode",
        choices=("none", "unit_inv_sqrt_c", "mean_rms"),
        default="none",
    )
    cli.add_argument(
        "--we-init-mode",
        choices=("rwkv7_1e4", "std_inv_sqrt_c"),
        default="rwkv7_1e4",
    )
    cli.add_argument("--pre-head-adapter", action="store_true")
    cli.add_argument("--prev-og-to-decay-vg", action="store_true")
    cli.add_argument("--h47-leaky-silu-slot", action="store_true")
    cli.add_argument("--ffn-res-gate", action="store_true")
    cli.add_argument("--normed-dynamic-ec-bus", action="store_true")
    cli.add_argument("--dynamic-logit-temp", action="store_true")
    cli.add_argument("--dynamic-logit-temp-bound", type=float, default=1.0)
    cli.add_argument("--stacked-head-mlp-rank", type=int, default=0)
    # Iris-1C-v11 opt-in enhancements (all default False for v3..v10 backward compatibility)
    cli.add_argument("--dual-anchor-value-residual", action="store_true")
    cli.add_argument("--h47-antijensen-decay", action="store_true")

    args = cli.parse_args()
    if args.min_lr is not None and args.min_lr_ratio is not None:
        cli.error("--min-lr 与 --min-lr-ratio 互斥，不能同时指定")
    if args.min_lr_ratio is None:
        args.min_lr_ratio = 0.03
    if args.min_lr is not None:
        if not math.isfinite(args.min_lr) or not (0.0 < args.min_lr < args.peak_lr):
            cli.error("min-lr 须为有限数且满足 0 < min-lr < peak-lr")
    if args.mup:
        if args.mup_base_width <= 0 or args.hidden_size <= 0:
            cli.error("mup-base-width 与 hidden-size 必须为正整数")
        width_mult = args.hidden_size / args.mup_base_width
        if not math.isfinite(width_mult) or width_mult <= 0:
            cli.error("hidden-size / mup-base-width 必须为有限正数")
    if args.save_every < 0 or args.workers < 0 or args.keep_checkpoints < 0:
        cli.error("save-every、workers、keep-checkpoints 不能为负")
    if not math.isfinite(args.state_norm_eps) or args.state_norm_eps <= 0:
        cli.error("state-norm-eps 必须为正有限数")
    if not math.isfinite(args.ffn_taper_ratio) or not (0.0 <= args.ffn_taper_ratio <= 0.75):
        cli.error("ffn-taper-ratio 须为 [0.0, 0.75] 内的有限数")
    if not math.isfinite(args.residual_x_init) or (
        args.use_decoupled_residual_stream and args.residual_x_init <= 0
    ):
        cli.error("residual-x-init 须为有限数，且启用 use-decoupled-residual-stream 时必须 > 0")
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    if not 0 < args.warmup_steps < args.steps or args.effective_batch % world_size:
        cli.error("预热步数须小于总步数，全局有效批量须能被进程数整除")
    core.micro_plan(args.microbatch, args.effective_batch // world_size)

    cfg = IrisConfig(
        vocab_size=args.vocab_size,
        hidden_size=args.hidden_size,
        num_hidden_layers=args.n_layer,
        num_attention_heads=args.num_heads,
        expansion=args.expansion,
        num_slots=args.num_slots,
        intermediate_size=args.intermediate_size,
        ffn_taper_ratio=args.ffn_taper_ratio,
        local_kernel_size=args.local_kernel_size,
        state_norm_eps=args.state_norm_eps,
        max_position_embeddings=args.seq_len,
        tie_word_embeddings=not args.no_tie_embeddings,
        use_norm_after_embedding=not args.no_ln0,
        readout_mode=args.readout_mode,
        gate_granularity=args.gate_granularity,
        use_retention_prior=not args.no_retention_prior,
        retention_prior_mode=args.retention_prior_mode,
        decay_lora_rank=args.decay_lora_rank,
        out_gate_rank=args.out_gate_rank,
        value_gate_rank=args.value_gate_rank,
        use_value_residual=not args.no_value_residual,
        use_write_strength=not args.no_write_strength,
        use_slot_erase=not args.no_slot_erase,
        use_bandsplit_conv=args.bandsplit_conv,
        use_kernel_slot_bias=args.kernel_slot_bias,
        use_h47_sparse_coupled_erase=args.h47_sparse_coupled_erase,
        use_short_dc_scan=args.short_dc_scan,
        use_state_aware_out_gate=args.state_aware_out_gate,
        use_decoupled_residual_stream=args.use_decoupled_residual_stream,
        residual_x_init=args.residual_x_init,
        use_content_aware_write_erase=args.use_content_aware_write_erase,
        use_coord_content_gate=args.coord_content_gate,
        coord_content_gate_mode=args.coord_content_gate_mode,
        use_dual_key_softerase=args.dual_key_softerase,
        use_h47_steep_shifted_erase=args.h47_steep_shifted_erase,
        use_lm_head_bias=args.lm_head_bias,
        use_agree_sym_skips=args.agree_sym_skips,
        use_cross_layer_control_bus=args.cross_layer_control_bus,
        use_ec_cumulative_bus=args.ec_cumulative_bus,
        use_leaky_silu_slot=args.leaky_silu_slot,
        tied_lm_head_norm_mode=args.tied_lm_head_norm_mode,
        we_init_mode=args.we_init_mode,
        use_pre_head_adapter=args.pre_head_adapter,
        use_prev_og_to_decay_vg=args.prev_og_to_decay_vg,
        use_h47_leaky_silu_slot=args.h47_leaky_silu_slot,
        use_ffn_res_gate=args.ffn_res_gate,
        use_normed_dynamic_ec_bus=args.normed_dynamic_ec_bus,
        use_dynamic_logit_temp=args.dynamic_logit_temp,
        dynamic_logit_temp_bound=args.dynamic_logit_temp_bound,
        stacked_head_mlp_rank=args.stacked_head_mlp_rank,
        use_dual_anchor_value_residual=args.dual_anchor_value_residual,
        use_h47_antijensen_decay=args.h47_antijensen_decay,
    )

    p = dict(
        seq_len=args.seq_len,
        precision="bf16_amp",
        loss_scale=1.0,
        steps=args.steps,
        warmup_steps=args.warmup_steps,
        effective_batch=args.effective_batch,
        world_size=world_size,
        microbatch=args.microbatch,
        recompute_blocks=args.recompute_blocks,
        seed=args.seed,
        peak_lr=args.peak_lr,
        min_lr_ratio=args.min_lr_ratio,
        hidden_lr_multiplier=args.hidden_lr_multiplier,
        optimizer=dict(
            learning_rate=args.peak_lr,
            weight_decay=args.weight_decay,
            momentum=0.95,
            nesterov=True,
            ns_steps=5,
            beta1=0.9,
            beta2=0.95,
            epsilon=1e-8,
        ),
        hard_raw_grad_norm=1000,
        hard_max_abs_grad=1000,
        relative_grad_absolute_floor=100,
        relative_grad_ratio=10,
        consecutive_anomaly_steps=3,
        config=json.loads(json.dumps(cfg.to_dict())),
    )
    if args.min_lr is not None:
        p["min_lr"] = float(args.min_lr)
    if args.mup:
        p["mup"] = mup.mup_metadata(args.hidden_size, args.mup_base_width)
    return args, p


def source_digest():
    files = [ROOT / "train.py"]
    for folder in ("models", "training"):
        files.extend(sorted((ROOT / folder).rglob("*.py")))
    return {str(f.relative_to(ROOT)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}


def revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def enable_recompute(model, n):
    if not 0 <= n <= len(model.block):
        raise ValueError("重算层数超出模型深度")
    for block in model.block[:n]:
        original = block.forward

        def recompute(
            x,
            past_key_value=None,
            use_cache=False,
            value_first=None,
            return_value_first=False,
            prev_ec=None,
            prev_ec_bus=None,
            prev_og=None,
            return_bus_state=False,
            prev_ec_in=None,
            value_prev=None,
            return_value_prev=False,
            _forward=original,
        ):
            if torch.is_grad_enabled() and not use_cache and past_key_value is None:
                opt_names = []
                opt_vals = []
                for nm, val in (
                    ("value_first", value_first),
                    ("prev_ec", prev_ec),
                    ("prev_ec_bus", prev_ec_bus),
                    ("prev_og", prev_og),
                    ("prev_ec_in", prev_ec_in),
                    ("value_prev", value_prev),
                ):
                    if val is not None:
                        opt_names.append(nm)
                        opt_vals.append(val)

                def _fn(x_, *extras):
                    kw = dict(zip(opt_names, extras))
                    return _forward(
                        x_,
                        past_key_value=None,
                        use_cache=False,
                        value_first=kw.get("value_first"),
                        return_value_first=return_value_first,
                        prev_ec=kw.get("prev_ec"),
                        prev_ec_bus=kw.get("prev_ec_bus"),
                        prev_og=kw.get("prev_og"),
                        return_bus_state=return_bus_state,
                        prev_ec_in=kw.get("prev_ec_in"),
                        value_prev=kw.get("value_prev"),
                        return_value_prev=return_value_prev,
                    )

                return checkpoint(
                    _fn,
                    x,
                    *opt_vals,
                    use_reentrant=False,
                    preserve_rng_state=True,
                )
            return _forward(
                x,
                past_key_value=past_key_value,
                use_cache=use_cache,
                value_first=value_first,
                return_value_first=return_value_first,
                prev_ec=prev_ec,
                prev_ec_bus=prev_ec_bus,
                prev_og=prev_og,
                return_bus_state=return_bus_state,
                prev_ec_in=prev_ec_in,
                value_prev=value_prev,
                return_value_prev=return_value_prev,
            )

        block.forward = recompute


def capture_rng(device):
    name, keys, pos, gaussian, cached = np.random.get_state()
    return dict(
        python=random.getstate(),
        numpy=(name, keys.tolist(), pos, gaussian, cached),
        torch=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state(device),
    )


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
    if args.mup:
        mup_info = mup.apply_mup_init(model, args.mup_base_width)
        if rank == 0:
            print(
                f"MuP init scaled {mup_info['scaled_parameter_count']} tensors "
                f"(width_mult={mup_info['width_mult']:.6g}, width_factor={mup_info['width_factor']:.6g})",
                flush=True,
            )
    p["parameters"] = count_params(model)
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

    start, ema, history, rng = 0, 0.0, [], None
    resumed_from_source_diff = None
    if args.resume:
        saved_policy = read(args.resume / "policy.json")
        if args.allow_code_change:
            saved_non_source = {k: v for k, v in saved_policy.items() if k != "source"}
            curr_non_source = {k: v for k, v in p.items() if k != "source"}
            if saved_non_source != curr_non_source:
                diffs = sorted(
                    k
                    for k in set(saved_non_source) | set(curr_non_source)
                    if saved_non_source.get(k) != curr_non_source.get(k)
                )
                raise ValueError(
                    f"恢复需要相同的模型、数据前缀和训练日程（--allow-code-change 仅允许代码变更）；差异字段: {diffs}"
                )
            saved_src = saved_policy.get("source") or {}
            curr_src = p.get("source") or {}
            if saved_src != curr_src:
                resumed_from_source_diff = sorted(
                    f for f in set(saved_src) | set(curr_src) if saved_src.get(f) != curr_src.get(f)
                )
                if rank == 0:
                    print(
                        f"Resuming with --allow-code-change; changed source files: {resumed_from_source_diff}",
                        flush=True,
                    )
        else:
            if saved_policy != p:
                diffs = [k for k in set(saved_policy) | set(p) if saved_policy.get(k) != p.get(k)]
                raise ValueError(f"恢复需要相同的模型、数据前缀、代码和训练日程；差异字段: {diffs}")
        state = torch.load(args.resume / "training_state.pt", map_location="cpu", weights_only=True)
        start, ema, history = state["step"], state["ema"], state["history"]
        if not 0 < start < p["steps"]:
            raise ValueError("检查点已完成或不属于这个日程")
        model.load_state_dict(
            torch.load(args.resume / "pytorch_model.bin", map_location="cpu", weights_only=True),
            strict=True,
        )
        if model.config.tie_word_embeddings:
            model.tie_weights()
        optimizer.load_state_dict(state["optimizer"])
        optimizer.successful_steps = start
        rng = state["rng"][rank]
        name, keys, pos, gaussian, cached = rng["numpy"]
        rng["numpy"] = (name, np.asarray(keys, dtype=np.uint32), pos, gaussian, cached)
        del state

    if rank == 0:
        profile = get_platform_profile(device)
        run_meta = dict(
            policy=p,
            revision=revision(),
            data=str(args.data.resolve()),
            resume=str(args.resume.resolve()) if args.resume else None,
            start_step=start,
            torch=str(torch.__version__),
            cuda=torch.version.cuda,
            gpu=torch.cuda.get_device_name(device),
            platform_profile=dict(
                name=profile.name,
                capability=list(profile.capability),
                scan_backend=profile.scan_backend,
                muon_ns_dtype=str(profile.muon_ns_dtype),
            ),
            save_every=args.save_every,
            keep_checkpoints=args.keep_checkpoints,
        )
        if resumed_from_source_diff is not None:
            run_meta["resumed_from_source_diff"] = resumed_from_source_diff
        write(out / "run.json", run_meta)
        print(
            f"Platform {profile.summary()} | training_precision={p['precision']} "
            f"loss_scale={p['loss_scale']}",
            flush=True,
        )
        print(
            f"Model params={p['parameters']:,} start_step={start}/{p['steps']} "
            f"effective_batch={p['effective_batch']} microbatch={args.microbatch} "
            f"tokens={p['input_tokens']:,}",
            flush=True,
        )

    sampler = core.RankBatchSampler(len(data), p["steps"], p["effective_batch"], rank, world, start)
    loader = torch.utils.data.DataLoader(
        data,
        batch_sampler=sampler,
        collate_fn=core.collate,
        num_workers=args.workers,
        pin_memory=True,
    )
    net = model
    if world > 1:
        net = DistributedDataParallel(
            model,
            device_ids=[device.index],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )

    per_step = p["effective_batch"] * p["seq_len"]
    saved_ckpts = []
    with (out / f"rank{rank}.jsonl").open("x", encoding="utf-8") as log:
        def on_step(row, raw, opt):
            step = row["step"]
            history.append(row["raw_grad_norm"])
            del history[:-50]
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
            if rank == 0 and (step == start + 1 or step % 10 == 0 or step == p["steps"]):
                print(
                    f"step={step}/{p['steps']} tokens={row['input_tokens']} "
                    f"loss={row['loss']:.4f} grad={row['raw_grad_norm']:.3f} "
                    f"lr={row['lr']:.6g} tok/s={row['input_tokens_per_second']:.0f} "
                    f"peak={row['allocated_peak_GiB']:.2f}GiB",
                    flush=True,
                )
            due = args.save_every > 0 and step % args.save_every == 0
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
                torch.save(
                    dict(
                        step=step,
                        ema=row["grad_norm_ema"],
                        history=history,
                        optimizer=opt.state_dict(),
                        rng=states,
                    ),
                    tmp / "training_state.pt",
                )
                ckpt_dir = out / f"checkpoint-{step}"
                tmp.rename(ckpt_dir)
                saved_ckpts.append(ckpt_dir)
                if args.keep_checkpoints > 0 and step != p["steps"]:
                    while len(saved_ckpts) > args.keep_checkpoints:
                        old = saved_ckpts.pop(0)
                        if old.exists():
                            shutil.rmtree(old)
                if step == p["steps"] and args.keep_checkpoints > 0:
                    while len(saved_ckpts) > args.keep_checkpoints:
                        old = saved_ckpts.pop(0)
                        if old != ckpt_dir and old.exists():
                            shutil.rmtree(old)
            if world > 1:
                dist.barrier()

        rows, elapsed = engine.train(
            net,
            optimizer,
            loader,
            device,
            p,
            args.microbatch,
            p["steps"],
            on_step,
            start_step=start,
            initial_ema=ema,
            initial_grad_history=history,
            rng_state=rng,
        )

    if rank == 0:
        write(
            out / "result.json",
            dict(
                start_step=start,
                last=rows[-1],
                elapsed_s=elapsed,
                checkpoint=f"checkpoint-{p['steps']}",
                steps_this_segment=len(rows),
                tokens_per_s=len(rows) * per_step / sum(r["seconds"] for r in rows),
            ),
        )


if __name__ == "__main__":
    args, policy = arguments()
    if not torch.cuda.is_available():
        raise RuntimeError("训练需要 NVIDIA CUDA GPU")
    device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", 0)))
    torch.cuda.set_device(device)
    policy["precision"], policy["loss_scale"] = resolve_training_precision(args.precision, device)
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
