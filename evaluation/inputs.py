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
    if digest(raw) != p["samples_sha256"] or digest(tokenizer.read_bytes()) != p["tokenizer_sha256"]:
        raise ValueError("WikiText-2 原始样本文件或 GPT-2 分词器与历史清单不一致")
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
