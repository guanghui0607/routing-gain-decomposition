#!/usr/bin/env python3
"""Convert OpenRouterBench-mixed slice to our jsonl format.

Slice: 13 frontier models + 4 small open-weight models (17 total) on 8 subsets
where all models ran. Real USD costs from API runs (no synthesis).
Cost spread: per-MODEL mean ~$0.0005/q (small) to ~$0.10/q (gemini-2.5-pro)
~200x; per-QUERY extremes $4e-6 to $0.60 ~1.6e5x.
"""
import json, os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path("/tmp/openrouterbench/bench-release")
OUT_TRAIN = HERE / "data" / "seed42_split0.7" / "train.jsonl"
OUT_TEST  = HERE / "data" / "seed42_split0.7" / "test.jsonl"
OUT_EMB   = HERE / "emb_minilm_384d.npy"

FRONTIER_MODELS = [
    "claude-sonnet-4",
    "deepseek-r1-0528", "deepseek-v3-0324", "deepseek-v3.1-terminus",
    "gemini-2.5-flash", "gemini-2.5-pro",
    "glm-4.6",
    "gpt-5", "gpt-5-chat",
    "intern-s1",
    "kimi-k2-0905",
    "qwen3-235b-a22b-2507", "qwen3-235b-a22b-thinking-2507",
]
SMALL_MODELS = ["Qwen3-8B", "DeepSeek-R1-0528-Qwen3-8B", "gemma-2-9b-it", "glm-4-9b-chat"]
ALL_MODELS = FRONTIER_MODELS + SMALL_MODELS  # 17 total

SUBSETS = [
    ("aime", "hybrid"),
    ("arenahard", "-"),
    ("arenahard_coding", "-"),
    ("arenahard_creative_writing", "-"),
    ("arenahard_math", "-"),
    ("gpqa", "test"),
    ("livecodebench", "test"),
    ("livemathbench", "test"),
]

SEED = 42
SPLIT = 0.7


def find_json(sub_dir, model_dir):
    p = sub_dir / model_dir
    if not p.is_dir(): return None
    for f in sorted(p.iterdir()):
        if f.suffix == ".json":
            return f
    return None


def main():
    print(f"Loading from {SRC}...")
    if not SRC.is_dir():
        raise SystemExit(f"missing source dir {SRC}")

    all_records = []
    for sub, split in SUBSETS:
        sub_dir = SRC / sub if split == "-" else SRC / sub / split
        model_to_records = {}
        for m in ALL_MODELS:
            jf = find_json(sub_dir, m)
            if jf is None:
                raise SystemExit(f"missing {sub}/{split}/{m}")
            with jf.open() as fh:
                d = json.load(fh)
            for r in d['records']:
                model_to_records.setdefault(r['index'], {})[m] = (
                    r.get('score'), r.get('cost'), r.get('origin_query', r.get('prompt', '')))
        all_indexes = sorted(model_to_records.keys())
        for idx in all_indexes:
            row = model_to_records[idx]
            query_str = ""
            for m in ALL_MODELS:
                if m in row and row[m][2]:
                    query_str = row[m][2]
                    break
            records, usages = {}, {}
            for m in ALL_MODELS:
                if m not in row: continue
                sc, co, _ = row[m]
                if sc is None or co is None:
                    continue
                records[m] = float(sc)
                usages[m] = {"cost": float(co)}
            # Skip query if any model has missing data (we want a complete table)
            if len(records) < len(ALL_MODELS):
                continue
            all_records.append({
                "query": query_str,
                "dataset": f"{sub}/{split}" if split != "-" else sub,
                "index": int(idx),
                "records": records,
                "usages": usages,
            })
        print(f"  {sub}/{split}: kept {sum(1 for r in all_records if r['dataset'] == (f'{sub}/{split}' if split != '-' else sub))} queries (of {len(all_indexes)})")

    print(f"\nTotal queries: {len(all_records)}")

    rng = np.random.default_rng(SEED)
    by_ds = {}
    for i, r in enumerate(all_records):
        by_ds.setdefault(r['dataset'], []).append(i)
    train_idx, test_idx = [], []
    for ds, idxs in by_ds.items():
        rng.shuffle(idxs)
        n = len(idxs); n_tr = int(n * SPLIT)
        train_idx.extend(idxs[:n_tr])
        test_idx.extend(idxs[n_tr:])
    rng.shuffle(train_idx); rng.shuffle(test_idx)

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRAIN.open('w') as f:
        for i in train_idx:
            f.write(json.dumps(all_records[i]) + "\n")
    with OUT_TEST.open('w') as f:
        for i in test_idx:
            f.write(json.dumps(all_records[i]) + "\n")
    print(f"Train: {len(train_idx)} -> {OUT_TRAIN}")
    print(f"Test:  {len(test_idx)} -> {OUT_TEST}")

    # MiniLM embeddings
    print(f"\nComputing MiniLM embeddings (concat train+test order)...")
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qs = [all_records[i]['query'] for i in train_idx] + [all_records[i]['query'] for i in test_idx]
    embs = enc.encode(qs, batch_size=64, show_progress_bar=False, convert_to_numpy=True).astype(np.float32)
    np.save(OUT_EMB, embs)
    print(f"Embeddings: {embs.shape} -> {OUT_EMB}")

    # Sanity
    print("\nPer-model overall accuracy and avg cost:")
    for m in ALL_MODELS:
        accs, costs = [], []
        for r in all_records:
            if m in r['records']:
                accs.append(r['records'][m]); costs.append(r['usages'][m]['cost'])
        print(f"  {m:<42} acc={np.mean(accs):.3f} cost=${np.mean(costs):.5f}/q")


if __name__ == "__main__":
    main()
