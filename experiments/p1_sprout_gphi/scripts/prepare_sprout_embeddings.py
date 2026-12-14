#!/usr/bin/env python3
"""Build the leak-free MiniLM cache for the official SPROUT train/test splits.

The output order is exactly [train parquet shards in lexical order; test shard],
matching sprout_matrix.npz. Validation is deliberately excluded because the
matrix-based audits use the official train and test arrays only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


REPO = Path(__file__).resolve().parents[3]
SPROUT = REPO / "routing" / "llmrouterbench" / "baselines" / "sprout"
MATRIX = SPROUT / "sprout_matrix.npz"
OUT = REPO / "routing_artifacts" / "sprout_minilm_384d.npy"


def read_prompts(files):
    rows = []
    for path in files:
        table = pq.read_table(path, columns=["prompt"])
        rows.extend(str(x) for x in table.column("prompt").to_pylist())
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--device", default=None)
    ap.add_argument("--check-only", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()

    train_files = sorted(SPROUT.glob("train-*.parquet"))
    test_files = sorted(SPROUT.glob("test-*.parquet"))
    prompts = read_prompts(train_files) + read_prompts(test_files)
    z = np.load(MATRIX, allow_pickle=True)
    expected = len(z["tr_score"]) + len(z["te_score"])
    if len(prompts) != expected:
        raise RuntimeError(f"prompt rows {len(prompts)} != matrix rows {expected}")
    print(f"alignment OK: {len(z['tr_score'])} train + {len(z['te_score'])} "
          f"test = {expected} prompts", flush=True)
    if a.check_only:
        return

    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(a.model, device=a.device)
    emb = model.encode(
        prompts,
        batch_size=a.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    ).astype(np.float32)
    if emb.shape != (expected, 384):
        raise RuntimeError(f"unexpected embedding shape {emb.shape}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, emb)
    print(f"wrote {out} {emb.shape} {emb.dtype}", flush=True)


if __name__ == "__main__":
    main()
