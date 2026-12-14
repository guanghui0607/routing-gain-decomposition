#!/usr/bin/env python3
"""Convert Shnitzer benchmark to our jsonl format + cache embeddings.

Outputs:
  data/seed42_split0.7/{train,test}.jsonl   — records with `dataset`, `records`, `usages`
  emb_768d.npy                              — per-query 768-d embeddings (rows aligned with train+test)

Synthetic per-call costs are assigned per model (see MODEL_COSTS.md).
"""
import json
import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "generated_data.npy"
OUT_TRAIN = HERE / "data" / "seed42_split0.7" / "train.jsonl"
OUT_TEST  = HERE / "data" / "seed42_split0.7" / "test.jsonl"
OUT_EMB   = HERE / "emb_768d.npy"

# Synthetic per-call cost in USD per query (constant per model).
# Roughly proportional to active parameter count.
COSTS = {
    'google/flan-t5-xl':            0.10,
    'prakharz/dial-flant5-xl':      0.10,
    'google/ul2':                   0.20,
    'google/flan-ul2':              0.20,
    'meta-llama/llama-2-7b':        0.20,
    'meta-llama/llama-2-7b-chat':   0.20,
    'ibm/mpt-7b-instruct':          0.20,
    'togethercomputer/gpt-jt-6b-v1':0.20,
    'google/flan-t5-xxl':           0.30,
    'bigscience/mt0-xxl':           0.30,
    'meta-llama/llama-2-13b':       0.30,
    'meta-llama/llama-2-13b-chat':  0.30,
    'meta-llama/llama-2-13b-chat-beam': 0.30,
    'eleutherai/gpt-neox-20b':      0.40,
    'salesforce/codegen-16b-mono':  0.40,
    'bigcode/starcoder':            0.40,
    'tiiuae/falcon-40b':            0.80,
    'meta-llama/llama-2-70b':       1.40,
    'meta-llama/llama-2-70b-chat':  1.40,
}

SEED = 42
SPLIT = 0.7


def main():
    print(f"Loading {SRC}...")
    d = np.load(SRC, allow_pickle=True).item()
    models = list(d['models'])
    M = len(models)
    assert M == 19, f"expected 19 models, got {M}"
    for m in models:
        assert m in COSTS, f"missing cost for {m}"
    print(f"  {len(d['data'])} datasets, {M} models")

    # Flatten: one record per (dataset, query)
    rng = np.random.default_rng(SEED)
    all_records = []
    all_embs = []
    for ds_name, sub in d['data'].items():
        N = sub['correctness'].shape[0]
        c_arr = sub['correctness']  # (N, M) binary
        e_arr = sub['embeddings']   # (N, 768)
        for i in range(N):
            recs = {m: float(c_arr[i, j]) for j, m in enumerate(models)}
            usages = {m: {'cost': float(COSTS[m])} for m in models}
            all_records.append({
                'dataset': ds_name,
                'query_idx': int(i),
                'records': recs,
                'usages': usages,
            })
            all_embs.append(e_arr[i])
    all_embs = np.stack(all_embs).astype(np.float32)
    N_total = len(all_records)
    print(f"  Total queries: {N_total} (embeddings shape: {all_embs.shape})")

    # Shuffle and split
    perm = rng.permutation(N_total)
    n_train = int(N_total * SPLIT)
    tr_idx = perm[:n_train]
    te_idx = perm[n_train:]
    # Sort each sub-perm so the embedding row order is deterministic given the perm
    # (we'll write embeddings in [train; test] order to match the jsonl)
    train_records = [all_records[i] for i in tr_idx]
    test_records  = [all_records[i] for i in te_idx]
    train_embs = all_embs[tr_idx]
    test_embs  = all_embs[te_idx]
    embs_split_order = np.concatenate([train_embs, test_embs], axis=0)

    OUT_TRAIN.parent.mkdir(parents=True, exist_ok=True)
    with OUT_TRAIN.open('w') as f:
        for r in train_records:
            f.write(json.dumps(r) + "\n")
    with OUT_TEST.open('w') as f:
        for r in test_records:
            f.write(json.dumps(r) + "\n")
    np.save(OUT_EMB, embs_split_order)
    print(f"  Train: {len(train_records)} → {OUT_TRAIN}")
    print(f"  Test:  {len(test_records)} → {OUT_TEST}")
    print(f"  Embeddings: {embs_split_order.shape} → {OUT_EMB}")

    # Sanity: per-model overall accuracy
    print("\nPer-model overall accuracy + cost:")
    full_corr = np.array([[r['records'][m] for m in models] for r in all_records])
    full_cost = np.array([[r['usages'][m]['cost'] for m in models] for r in all_records])
    for j, m in enumerate(models):
        acc = full_corr[:, j].mean()
        cost = full_cost[0, j]
        print(f"  {m:<40} acc={acc:.3f}  cost=${cost:.2f}")


if __name__ == "__main__":
    main()
