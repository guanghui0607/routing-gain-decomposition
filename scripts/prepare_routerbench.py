#!/usr/bin/env python3
"""Convert RouterBench (Hu et al. 2024, arXiv:2403.12031) 0-shot pkl into
jsonl format matching our LLMRouterBench pipeline:

    {"query": <prompt>, "dataset": <eval_name>, "index": <int>,
     "records": {model: score_bin}, "usages": {model: {"cost": float}}}

Score binarisation: >=0.5 -> 1, else 0 (RouterBench uses partial credit
floats in {0, 0.1, ..., 1.0}; binarisation matches LLMRouterBench
convention for per-model correctness).

Dataset filter: drop eval_names with <100 queries to give Macro Acc
(unweighted per-dataset mean) a reasonable small-sample floor. This cuts
86 -> 32 datasets but keeps >95% of queries.

Split: 70/30 stratified by eval_name, seed=42.
"""
from __future__ import annotations

import json
import os
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

MODELS = [
    'WizardLM/WizardLM-13B-V1.2', 'claude-instant-v1', 'claude-v1', 'claude-v2',
    'gpt-3.5-turbo-1106', 'gpt-4-1106-preview', 'meta/code-llama-instruct-34b-chat',
    'meta/llama-2-70b-chat', 'mistralai/mistral-7b-chat',
    'mistralai/mixtral-8x7b-chat', 'zero-one-ai/Yi-34B-Chat',
]

# RouterBench 0-shot pkl: override via env ROUTERBENCH_PKL, else default to the
# HuggingFace hub cache (download withmartian/routerbench first).
CACHE = os.environ.get(
    "ROUTERBENCH_PKL",
    str(Path.home() / ".cache/huggingface/hub/datasets--withmartian--routerbench"
        "/snapshots/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl"),
)
_REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = _REPO_ROOT / "routing/llmrouterbench/baselines/RouterBench/data/seed42_split0.7"
MIN_DS_SIZE = 100


def main():
    import hashlib
    digest = hashlib.sha256(open(CACHE, "rb").read()).hexdigest()
    assert digest == "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d", (
        "unexpected RouterBench file: expected routerbench_0shot.pkl of withmartian/routerbench at "
        "revision 784021482c3f320c6619ed4b3bb3b41a21424fcb, got sha256 " + digest)
    df = pickle.load(open(CACHE, "rb"))
    print(f"[+] loaded {len(df)} rows, {df['eval_name'].nunique()} eval_names")

    counts = df['eval_name'].value_counts()
    keep = counts[counts >= MIN_DS_SIZE].index.tolist()
    df = df[df['eval_name'].isin(keep)].reset_index(drop=True)
    print(f"[+] filtered to {len(keep)} eval_names with >={MIN_DS_SIZE} queries: {len(df)} rows remain")

    # Stratified 70/30 split by eval_name, seed=42
    rng = np.random.RandomState(42)
    train_idx, test_idx = [], []
    for ds in keep:
        m = df['eval_name'] == ds
        idx = df.index[m].to_numpy().copy()
        rng.shuffle(idx)
        cut = int(0.7 * len(idx))
        train_idx.extend(idx[:cut].tolist())
        test_idx.extend(idx[cut:].tolist())
    print(f"[+] split: train={len(train_idx)}  test={len(test_idx)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for name, idx_list in [("train.jsonl", train_idx), ("test.jsonl", test_idx)]:
        out = OUT_DIR / name
        with out.open("w") as f:
            for i, orig_i in enumerate(idx_list):
                row = df.iloc[orig_i]
                records = {}
                usages = {}
                for m in MODELS:
                    s = float(row[m])
                    records[m] = 1 if s >= 0.5 else 0
                    c = float(row[f"{m}|total_cost"])
                    usages[m] = {"cost": c}
                rec = {
                    "query": row["prompt"],
                    "dataset": row["eval_name"],
                    "index": i,
                    "records": records,
                    "usages": usages,
                }
                f.write(json.dumps(rec) + "\n")
        print(f"[+] wrote {out} ({len(idx_list)} rows)")


if __name__ == "__main__":
    main()
