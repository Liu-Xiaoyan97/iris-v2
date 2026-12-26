"""按历史记录重建固定评测窗口，文件由命令行提供。"""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

PROTOCOL = json.loads(Path(__file__).with_name("protocol.json").read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def slim(path):
    p = PROTOCOL["slimpajama"]
    if digest(path.read_bytes()) != p["npz_sha256"]:
        raise ValueError("需要历史验证集 shards 3 和 4 的原始 npz")
    with np.load(path, allow_pickle=False) as z:
        x = z["x"].astype(np.int64)
        y = np.full_like(x, -100)
        y[:, :-1] = z["y"]
    if x.shape != (p["n_windows"], p["context"]) or not np.array_equal(y[:, :-1], x[:, 1:]):
        raise ValueError("SlimPajama 窗口或目标错位")
    return x, y, np.arange(len(x)), np.full(len(x), p["targets_per_window"])


def wiki(samples, tokenizer):
    from tokenizers import Tokenizer
    p = PROTOCOL["wikitext"]
    raw = samples.read_bytes()
    if digest(tokenizer.read_bytes()) != p["tokenizer_sha256"]:
        raise ValueError("GPT-2 分词器与协议清单不一致")
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_truncation()
    tok.no_padding()
    docs = sorted(map(json.loads, raw.splitlines()), key=lambda r: r["doc_id"])
    prefix, length = p["prefix"], p["context"]
    x, y, doc, words = [], [], [], []
    for i, row in enumerate(docs):
        ids = tok.encode(row["target"], add_special_tokens=False).ids
        words.append(len(re.split(r"\s+", row["doc"]["page"])))
        # 最后的短窗口复用左侧上下文，每个目标恰好计分一次。
        stream = [prefix] + ids
        for start in range(0, len(ids), length):
            end = min(start + length, len(ids))
            window = stream[max(0, end - length):end]
            left = len(window) - (end - start)
            pad = length - len(window)
            x.append(window + [prefix] * pad)
            y.append([-100] * left + ids[start:end] + [-100] * pad)
            doc.append(i)
    arrays = dict(x=x, y=y, doc=doc, words=words)
    for name, values in arrays.items():
        a = np.asarray(values, dtype="<i8")
        if digest(a.tobytes()) != p["arrays"][name]:
            raise ValueError(f"与原始 WikiText-2 评测窗口不一致，字段为 {name}")
        arrays[name] = a
    return arrays["x"], arrays["y"], arrays["doc"], arrays["words"]


def lambada(samples: Path, tokenizer: Path):
    from tokenizers import Tokenizer
    samples, tokenizer = Path(samples), Path(tokenizer)
    p = PROTOCOL["lambada"]
    raw = samples.read_bytes()
    if digest(raw) != p["samples_sha256"]:
        raise ValueError("OpenAI LAMBADA 样本文件与协议清单不一致")
    if digest(tokenizer.read_bytes()) != p["tokenizer_sha256"]:
        raise ValueError("GPT-2 分词器与协议清单不一致")
    tok = Tokenizer.from_file(str(tokenizer))
    tok.no_truncation()
    tok.no_padding()
    prefix = p["prefix"]
    seqs, ctx_lens, tgt_lens, tgts = [], [], [], []
    for line in raw.splitlines():
        ctx_str, last_word = json.loads(line)["text"].rsplit(" ", 1)
        tgt_str = " " + last_word
        ctx_ids = tok.encode(ctx_str, add_special_tokens=False).ids
        tgt_ids = tok.encode(tgt_str, add_special_tokens=False).ids
        if not tgt_ids:
            raise ValueError("OpenAI LAMBADA 目标词编码为空")
        seqs.append([prefix] + ctx_ids + tgt_ids)
        ctx_lens.append(len(ctx_ids))
        tgt_lens.append(len(tgt_ids))
        tgts.append(tgt_ids)
    if len(seqs) != p["examples"]:
        raise ValueError(f"OpenAI LAMBADA 样本数与协议清单不一致: {len(seqs)} != {p['examples']}")
    max_len = max(len(s) for s in seqs)
    total_targets = sum(tgt_lens)
    if total_targets != p["targets"] or max_len != p["max_seq_len"]:
        raise ValueError(
            f"OpenAI LAMBADA 目标统计与协议清单不一致: "
            f"targets={total_targets}, max_seq_len={max_len}"
        )
    x = np.full((len(seqs), max_len), prefix, dtype="<i8")
    y = np.full((len(seqs), max_len), -100, dtype="<i8")
    for i, (s, c, t) in enumerate(zip(seqs, ctx_lens, tgts)):
        x[i, :len(s)] = s
        y[i, c:c + len(t)] = t
    arrays = dict(
        x=x,
        y=y,
        ctx_len=np.asarray(ctx_lens, dtype="<i8"),
        tgt_len=np.asarray(tgt_lens, dtype="<i8"),
    )
    for name, a in arrays.items():
        if digest(a.tobytes()) != p["arrays"][name]:
            raise ValueError(f"与原始 OpenAI LAMBADA 评测数组不一致，字段为 {name}")
    return arrays["x"], arrays["y"], arrays["ctx_len"], arrays["tgt_len"]
