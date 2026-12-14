#!/usr/bin/env python3
"""Convert OpenRouterBench-small slice to our jsonl format.

Slice definition: 20 small open-weight models (~7-9B parameters) that ran on
22 subsets. Real USD costs and scores from API runs (no synthesis).

Outputs:
  data/seed42_split0.7/{train,test}.jsonl
  emb_minilm_384d.npy   (computed below; uses sentence-transformers MiniLM-L6)
"""
import json
import os
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SRC = Path("/tmp/openrouterbench/bench-release")
OUT_TRAIN = HERE / "data" / "seed42_split0.7" / "train.jsonl"
OUT_TEST  = HERE / "data" / "seed42_split0.7" / "test.jsonl"
OUT_EMB   = HERE / "emb_minilm_384d.npy"

SMALL_MODELS = [
    "DeepHermes-3-Llama-3-8B-Preview",
    "DeepSeek-R1-0528-Qwen3-8B",
    "DeepSeek-R1-Distill-Qwen-7B",
    "Fin-R1",
    "GLM-Z1-9B-0414",
    "Intern-S1-mini",
    "Llama-3.1-8B-Instruct",
    "Llama-3.1-8B-UltraMedical",
    "Llama-3.1-Nemotron-Nano-8B-v1",
    "MiMo-7B-RL-0530",
    "MiniCPM4.1-8B",
    "NVIDIA-Nemotron-Nano-9B-v2",
    "OpenThinker3-7B",
    "Qwen2.5-Coder-7B-Instruct",
    "Qwen3-8B",
    "cogito-v1-preview-llama-8B",
    "gemma-2-9b-it",
    "glm-4-9b-chat",
    "granite-3.3-8b-instruct",
    "internlm3-8b-instruct",
]

# (subset, split) tuples where all 20 small models ran
SMALL_SUBSETS = [
    ("aime", "hybrid"),
    ("arcc", "test"),
    ("arenahard", "-"),
    ("arenahard_coding", "-"),
    ("arenahard_creative_writing", "-"),
    ("arenahard_math", "-"),
    ("bbh", "test"),
    ("emorynlp", "test"),
    ("finqa", "test"),
    ("gpqa", "test"),
    ("humaneval", "test"),
    ("kandk", "test"),
    ("korbench", "test"),
    ("livecodebench", "test"),
    ("livemathbench", "test"),
    ("math500", "test"),
    ("mathbench", "test"),
    ("mbpp", "test"),
    ("medqa", "test"),
    ("meld", "test"),
    ("mmlupro", "test_1000"),
    ("winogrande", "valid"),
]

SEED = 42
SPLIT = 0.7


def find_json(sub_dir, model_dir):
    """Find first .json under sub_dir/model_dir/"""
    p = sub_dir / model_dir
    if not p.is_dir():
        return None
    for f in sorted(p.iterdir()):
        if f.suffix == ".json":
            return f
    return None


def main():
    print(f"Loading from {SRC}...")
    if not SRC.is_dir():
        raise SystemExit(f"missing source dir {SRC}")

    # For each (subset, split), load each model's records.
    # Records are in deterministic order within a single file (by `index`).
    # Confirm `index` aligns across all models per subset.
    all_records = []
    for sub, split in SMALL_SUBSETS:
        sub_dir = SRC / sub if split == "-" else SRC / sub / split
        # Per-model records, keyed by index
        model_to_records = {}
        for m in SMALL_MODELS:
            jf = find_json(sub_dir, m)
            if jf is None:
                raise SystemExit(f"missing {sub}/{split}/{m}")
            with jf.open() as fh:
                d = json.load(fh)
            for r in d['records']:
                model_to_records.setdefault(r['index'], {})[m] = (r['score'], r['cost'], r.get('origin_query', r.get('prompt', '')))
        # Build per-query records
        all_indexes = sorted(model_to_records.keys())
        for idx in all_indexes:
            row = model_to_records[idx]
            # Find query string (use any model's, they should all be the same query)
            query_str = ""
            for m in SMALL_MODELS:
                if m in row and row[m][2]:
                    query_str = row[m][2]
                    break
            records = {}
            usages = {}
            for m in SMALL_MODELS:
                if m not in row:
                    continue
                sc, co, _ = row[m]
                if sc is None or co is None:
                    continue
                records[m] = float(sc)
                usages[m] = {"cost": float(co)}
            all_records.append({
                "query": query_str,
                "dataset": f"{sub}/{split}" if split != "-" else sub,
                "index": int(idx),
                "records": records,
                "usages": usages,
            })
        print(f"  {sub}/{split}: {len(all_indexes)} queries × {len(SMALL_MODELS)} models")

    print(f"\nTotal queries: {len(all_records)}")

    # Train/test split (stratified by dataset, deterministic)
    rng = np.random.default_rng(SEED)
    by_ds = {}
    for i, r in enumerate(all_records):
        by_ds.setdefault(r['dataset'], []).append(i)
    train_idx, test_idx = [], []
    for ds, idxs in by_ds.items():
        rng.shuffle(idxs)
        n = len(idxs)
        n_tr = int(n * SPLIT)
        train_idx.extend(idxs[:n_tr])
        test_idx.extend(idxs[n_tr:])
    rng.shuffle(train_idx)
    rng.shuffle(test_idx)

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRAIN.open('w') as f:
        for i in train_idx:
            f.write(json.dumps(all_records[i]) + "\n")
    with OUT_TEST.open('w') as f:
        for i in test_idx:
            f.write(json.dumps(all_records[i]) + "\n")
    print(f"Train: {len(train_idx)} -> {OUT_TRAIN}")
    print(f"Test:  {len(test_idx)} -> {OUT_TEST}")

    # Compute MiniLM-L6 embeddings (matches LLMRouterBench/RouterBench)
    print(f"\nComputing MiniLM embeddings (concat train+test order)...")
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    queries_train = [all_records[i]['query'] for i in train_idx]
    queries_test = [all_records[i]['query'] for i in test_idx]
    queries = queries_train + queries_test
    embs = enc.encode(queries, batch_size=64, show_progress_bar=True, convert_to_numpy=True)
    embs = embs.astype(np.float32)
    np.save(OUT_EMB, embs)
    print(f"Embeddings: {embs.shape} -> {OUT_EMB}")

    # Sanity: per-model overall accuracy + cost
    print("\nPer-model overall test-set accuracy and avg cost:")
    full_score = np.array([[r['records'].get(m, np.nan) for m in SMALL_MODELS]
                            for r in all_records[len(all_records)-len(test_idx):]])  # rough
    for j, m in enumerate(SMALL_MODELS):
        accs = []
        costs = []
        for r in all_records:
            if m in r['records']:
                accs.append(r['records'][m])
                costs.append(r['usages'][m]['cost'])
        print(f"  {m:<40} acc={np.mean(accs):.3f} cost=${np.mean(costs):.5f}/q")


if __name__ == "__main__":
    main()
