#!/usr/bin/env python3
"""Regenerate the MiniLM query embeddings used by the paper's headline numbers,
from a benchmark's train+test jsonl (concatenation order: train then test).

Usage:
  python3 make_embeddings.py \
      --train routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/train.jsonl \
      --test  routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/test.jsonl \
      --out   routing_artifacts/ec2_minilm_384d.npy

Reproduces the *.npy embeddings documented in reproduce/DATA.md. Offline,
CPU-ok. Titan/Cohere variants need their respective APIs and are not required
for the headline (MiniLM) results.
"""
import argparse, json, numpy as np

def queries(path):
    out = []
    for line in open(path):
        line = line.strip()
        if not line:
            continue
        r = json.loads(line)
        q = r.get("query") or r.get("prompt") or r.get("question") or ""
        out.append(str(q) if not isinstance(q, list) else " ".join(map(str, q)))
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer
    qs = queries(a.train) + queries(a.test)          # train+test concat order
    enc = SentenceTransformer(a.model, device="cpu")
    E = enc.encode(qs, batch_size=64, show_progress_bar=True,
                   convert_to_numpy=True).astype(np.float32)
    np.save(a.out, E)
    print(f"saved {a.out}  shape={E.shape}  (model={a.model})")

if __name__ == "__main__":
    main()
