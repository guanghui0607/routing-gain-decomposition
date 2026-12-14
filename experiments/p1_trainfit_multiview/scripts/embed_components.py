#!/usr/bin/env python3
"""Regenerate the raw seven-view LRB representation with checkpoints.

Each component is written separately so encoder jobs can run in parallel and a
failed job can resume without repeating completed models.  Output row order is
the committed LRB train JSONL followed by its test JSONL, matching every
existing routing artifact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[3]
ROUTING = REPO / "routing" / "llmrouterbench"
sys.path.insert(0, str(REPO))

from routing.embeddings.extractors import embed_e5_mistral  # noqa: E402


SPECS = {
    "e5_mistral": {
        "model": "intfloat/e5-mistral-7b-instruct",
        "dim": 4096,
        "kind": "e5",
        "max_length": 512,
        "prompt": None,
    },
    "bge_large": {
        "model": "BAAI/bge-large-en-v1.5",
        "dim": 1024,
        "kind": "sentence_transformer",
        "max_length": 512,
        "prompt": None,
    },
    "mini_lm": {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "dim": 384,
        "kind": "sentence_transformer",
        "max_length": 256,
        "prompt": None,
    },
    "mpnet_base": {
        "model": "sentence-transformers/all-mpnet-base-v2",
        "dim": 768,
        "kind": "sentence_transformer",
        "max_length": 512,
        "prompt": None,
    },
    "nomic_v1p5": {
        "model": "nomic-ai/nomic-embed-text-v1.5",
        "dim": 768,
        "kind": "sentence_transformer",
        "max_length": 512,
        "prompt": "search_query: ",
    },
    "bge_m3": {
        "model": "BAAI/bge-m3",
        "dim": 1024,
        "kind": "sentence_transformer",
        "max_length": 1024,
        "prompt": None,
    },
    "ml_e5_large": {
        "model": "intfloat/multilingual-e5-large-instruct",
        "dim": 1024,
        "kind": "sentence_transformer",
        "max_length": 512,
        "prompt": "Instruct: Given a query, retrieve relevant passages\nQuery: ",
    },
}


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open() as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def query_digest(queries: list[str]) -> str:
    digest = hashlib.sha256()
    for query in queries:
        digest.update(query.encode("utf-8"))
        digest.update(b"\0")
    return digest.hexdigest()


def encode_sentence_transformer(spec: dict, queries: list[str], batch_size: int):
    import torch
    from sentence_transformers import SentenceTransformer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        spec["model"], device=device, trust_remote_code=spec["model"].startswith("nomic-ai/")
    )
    model.max_seq_length = spec["max_length"]
    kwargs = {
        "batch_size": batch_size,
        "normalize_embeddings": True,
        "show_progress_bar": True,
        "convert_to_numpy": True,
    }
    if spec["prompt"] is not None:
        kwargs["prompt"] = spec["prompt"]
    return model.encode(queries, **kwargs).astype(np.float32)


def normalize_rows(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train-jsonl",
        type=Path,
        default=ROUTING
        / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
    )
    parser.add_argument(
        "--test-jsonl",
        type=Path,
        default=ROUTING
        / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO
        / "experiments/p1_trainfit_multiview/results/components",
    )
    parser.add_argument("--only", nargs="+", choices=sorted(SPECS))
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    train = load_jsonl(args.train_jsonl)
    test = load_jsonl(args.test_jsonl)
    queries = [str(row["query"]) for row in train + test]
    digest = query_digest(queries)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    selected = args.only or list(SPECS)

    manifest = {
        "row_order": "committed_train_then_committed_test",
        "n_train": len(train),
        "n_test": len(test),
        "n_total": len(queries),
        "query_sha256": digest,
        "components": {},
    }
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("query_sha256") != digest:
            raise RuntimeError("Existing component directory has different queries")
        manifest["components"].update(previous.get("components", {}))

    for name in selected:
        spec = SPECS[name]
        destination = args.output_dir / f"{name}.npy"
        if destination.exists() and not args.force:
            matrix = np.load(destination, mmap_mode="r")
            if matrix.shape != (len(queries), spec["dim"]):
                raise RuntimeError(
                    f"{destination}: shape {matrix.shape}, expected "
                    f"{(len(queries), spec['dim'])}"
                )
            print(f"[skip] {name}: existing {matrix.shape}", flush=True)
        else:
            print(f"[run] {name}: {spec['model']}", flush=True)
            if spec["kind"] == "e5":
                matrix = embed_e5_mistral(
                    queries,
                    batch_size=args.batch_size,
                    max_length=spec["max_length"],
                )
            else:
                matrix = encode_sentence_transformer(
                    spec, queries, args.batch_size
                )
            matrix = normalize_rows(np.asarray(matrix, dtype=np.float32))
            if matrix.shape != (len(queries), spec["dim"]):
                raise RuntimeError(
                    f"{name}: produced {matrix.shape}, expected "
                    f"{(len(queries), spec['dim'])}"
                )
            np.save(destination, matrix)
            print(f"[done] {name}: {matrix.shape} -> {destination}", flush=True)

        manifest["components"][name] = {
            "model": spec["model"],
            "dim": spec["dim"],
            "max_length": spec["max_length"],
            "prompt": spec["prompt"],
            "path": destination.name,
            "l2_normalized": True,
        }
        manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    print(f"manifest -> {manifest_path}", flush=True)


if __name__ == "__main__":
    main()

