#!/usr/bin/env python3
"""Token-length census of the LRB pool under the Qwen2.5 tokenizer (no truncation)."""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "routing" / "llmrouterbench"))
from pareto_macro import _load_jsonl  # noqa: E402

d = REPO / "routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7"
rows = _load_jsonl(d / "train.jsonl") + _load_jsonl(d / "test.jsonl")


def qtext(r):
    for k in ("query", "prompt", "question", "text", "input"):
        if k in r and isinstance(r[k], str):
            return k, r[k]
    raise KeyError(f"no text field in {list(r)}")


keys = {qtext(r)[0] for r in rows}
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-1.5B")
L = np.array([len(tok(qtext(r)[1])["input_ids"]) for r in rows])
ds = np.array([r["dataset"] for r in rows])
out = {"n": int(len(L)), "text_keys": sorted(keys), "total_tokens": int(L.sum()),
       "pct": {p: float(np.percentile(L, p)) for p in (50, 90, 95, 99, 99.9, 100)},
       "n_gt": {k: int((L > k).sum()) for k in (512, 2048, 4096, 8192, 16384, 32768)},
       "per_dataset": {d_: dict(n=int((ds == d_).sum()), p50=float(np.median(L[ds == d_])),
                                max=int(L[ds == d_].max()), tokens=int(L[ds == d_].sum()))
                       for d_ in sorted(set(ds))}}
print(json.dumps(out, indent=1))
