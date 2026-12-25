"""对现有检查点进行离线 FP32 评测，保留文档或窗口级似然。"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch

from evaluation.inputs import PROTOCOL, slim, wiki
from iris import IrisForCausalLM, count_params


@torch.inference_mode()
def score(model, arrays, batch_size, device):
    x, y, unit, counts = arrays
    scores = np.zeros(len(counts), dtype=np.float64)
    for i in range(0, len(x), batch_size):
        sl = slice(i, i + batch_size)
        inputs = torch.from_numpy(x[sl]).to(device)
        labels = torch.from_numpy(y[sl]).to(device)
        h = model.wte(inputs)
        for block in model.blocks:
            h = block(h)
        h = model.ln_f(h)
        mask = labels.ne(-100)
        ll = torch.zeros_like(labels, dtype=torch.float64)
        # 分块算词表投影，避免整批保留 50257 维 logits。
        parts = []
        for a, b in zip(h[mask].split(256), labels[mask].split(256)):
            logp = torch.log_softmax(model.lm_head(a), dim=-1, dtype=torch.float64)
            parts.append(logp.gather(1, b[:, None]).squeeze(1))
        ll[mask] = torch.cat(parts)
        np.add.at(scores, unit[sl], ll.sum(1).cpu().numpy())
    return dict(ppl=math.exp(-math.fsum(scores) / int(counts.sum())),
                denominator=int(counts.sum()), targets=int((y != -100).sum()),
                log_likelihood=scores.tolist(), counts=counts.tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--slim", type=Path)
    group.add_argument("--wiki-samples", type=Path)
    parser.add_argument("--tokenizer", type=Path, help="原始 GPT-2 tokenizer.json")
    args = parser.parse_args()
    if args.batch_size < 1 or args.output.exists():
        parser.error("请使用正的批量大小和未占用的输出路径")
    if args.wiki_samples:
        if not args.tokenizer:
            parser.error("WikiText-2 需要 --tokenizer")
        name, metric = "wikitext", "word_ppl"
        arrays = wiki(args.wiki_samples, args.tokenizer)
    else:
        name, metric = "slimpajama", "token_ppl"
        arrays = slim(args.slim)
    source = args.checkpoint / "modeling_iris.py"
    if source.exists() and source.read_bytes() != (Path(__file__).parent / "iris/modeling_iris.py").read_bytes():
        parser.error("请使用与检查点模型源码相同的 Git 版本评测")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = IrisForCausalLM.from_pretrained(args.checkpoint, device=args.device).float().eval()
    result = score(model, arrays, args.batch_size, args.device)
    result.update(dataset=name, metric=metric, protocol=PROTOCOL[name],
                  checkpoint=str(args.checkpoint.resolve()), parameters=count_params(model),
                  device=args.device, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(metric, result["ppl"])


if __name__ == "__main__":
    main()
