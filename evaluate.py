"""对 Iris 检查点进行离线 FP32 评测，输出 WikiText-2 word_ppl、SlimPajama token_ppl 或 OpenAI LAMBADA word_ppl/acc。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluation.inputs import PROTOCOL, lambada, slim, wiki
from models import IrisForCausalLM, count_params


@torch.inference_mode()
def score(model, arrays, batch_size, device):
    x, y, unit, counts = arrays
    scores = np.zeros(len(counts), dtype=np.float64)
    for i in range(0, len(x), batch_size):
        sl = slice(i, i + batch_size)
        inputs = torch.from_numpy(x[sl]).to(device)
        labels = torch.from_numpy(y[sl]).to(device)
        h, _ = model.forward_hidden(inputs)
        mask = labels.ne(-100)
        ll = torch.zeros_like(labels, dtype=torch.float64)
        # 分块算词表投影，避免整批保留 50257 维 logits。
        project = getattr(model, "project_logits", model.lm_head)
        parts = []
        for a, b in zip(h[mask].split(256), labels[mask].split(256)):
            logp = torch.log_softmax(project(a), dim=-1, dtype=torch.float64)
            parts.append(logp.gather(1, b[:, None]).squeeze(1))
        ll[mask] = torch.cat(parts)
        np.add.at(scores, unit[sl], ll.sum(1).cpu().numpy())
    return dict(
        ppl=math.exp(-math.fsum(scores) / int(counts.sum())),
        denominator=int(counts.sum()),
        targets=int((y != -100).sum()),
        log_likelihood=scores.tolist(),
        counts=counts.tolist(),
    )


@torch.inference_mode()
def score_lambada(model, arrays, batch_size, device):
    x, y, ctx_len, tgt_len = arrays
    n_examples = len(ctx_len)
    seq_len = 1 + ctx_len + tgt_len
    # 按序列长度排序以减少右侧填充，结果按原始样本下标回填。
    order = sorted(range(n_examples), key=lambda i: int(seq_len[i]))
    lls = np.zeros(n_examples, dtype=np.float64)
    correct = np.zeros(n_examples, dtype=np.bool_)
    first_tok_correct = np.zeros(n_examples, dtype=np.bool_)

    for start in range(0, n_examples, batch_size):
        batch_idx = order[start : start + batch_size]
        mlen = int(seq_len[batch_idx].max())
        inputs = torch.from_numpy(x[batch_idx, :mlen]).to(device)
        labels = torch.from_numpy(y[batch_idx, :mlen]).to(device)
        h, _ = model.forward_hidden(inputs)
        mask = labels.ne(-100)
        # 仅对目标 token 位置做词表投影，显存占用低且支持大批量评测。
        project = getattr(model, "project_logits", model.lm_head)
        target_h = h[mask]
        target_y = labels[mask]
        logp_parts, pred_parts = [], []
        for a, b in zip(target_h.split(256), target_y.split(256)):
            logits = project(a)
            logp = torch.log_softmax(logits, dim=-1, dtype=torch.float64)
            logp_parts.append(logp.gather(1, b[:, None]).squeeze(1))
            pred_parts.append(logits.argmax(dim=-1))
        tok_ll = torch.cat(logp_parts).cpu().numpy()
        tok_match = (torch.cat(pred_parts) == target_y).cpu().numpy()

        offset = 0
        for ei in batch_idx:
            k = int(tgt_len[ei])
            lls[ei] = math.fsum(tok_ll[offset : offset + k])
            correct[ei] = bool(tok_match[offset : offset + k].all())
            first_tok_correct[ei] = bool(tok_match[offset])
            offset += k
        if offset != len(tok_ll):
            raise RuntimeError(f"LAMBADA 目标 token 数量不匹配: {offset} != {len(tok_ll)}")

    total_ll = math.fsum(lls)
    total_targets = int(tgt_len.sum())
    correct_count = int(correct.sum())
    acc = correct_count / n_examples
    first_token_acc = int(first_tok_correct.sum()) / n_examples
    return dict(
        ppl=math.exp(-total_ll / n_examples),
        token_ppl=math.exp(-total_ll / total_targets),
        acc=acc,
        acc_pct=acc * 100.0,
        correct_count=correct_count,
        first_token_acc=first_token_acc,
        denominator=n_examples,
        targets=total_targets,
        log_likelihood=lls.tolist(),
        correct=correct.astype(int).tolist(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=4)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--slim", type=Path)
    group.add_argument("--wiki-samples", type=Path)
    group.add_argument("--lambada", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="GPT-2 tokenizer.json")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("请使用正的批量大小和未占用的输出路径")
    if args.wiki_samples:
        if not args.tokenizer:
            parser.error("WikiText-2 需要 --tokenizer")
        name, metric = "wikitext", "word_ppl"
        arrays = wiki(args.wiki_samples, args.tokenizer)
    elif args.lambada:
        if not args.tokenizer:
            parser.error("OpenAI LAMBADA 需要 --tokenizer")
        name, metric = "lambada", "word_ppl"
        arrays = lambada(args.lambada, args.tokenizer)
    else:
        name, metric = "slimpajama", "token_ppl"
        arrays = slim(args.slim)

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = IrisForCausalLM.from_pretrained(args.checkpoint, device=args.device).float().eval()
    if name == "lambada":
        result = score_lambada(model, arrays, args.batch_size, args.device)
    else:
        result = score(model, arrays, args.batch_size, args.device)
    result.update(
        dataset=name,
        metric=metric,
        protocol=PROTOCOL[name],
        checkpoint=str(args.checkpoint.resolve()),
        parameters=count_params(model),
        device=args.device,
        batch_size=args.batch_size,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    if name == "lambada":
        print(f"{metric} {result['ppl']} acc {result['acc_pct']:.2f}%")
    else:
        print(metric, result["ppl"])


if __name__ == "__main__":
    main()
