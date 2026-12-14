"""Embedding extractors for unique queries.

Two sources:
  - Cohere Embed v4 (1536d) via Bedrock
  - e5-mistral-7B-instruct (4096d) self-hosted on one GPU

Each extractor writes `embeddings_{source}_{dim}d_{N}.npy` + `query_ids.json` to S3.
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterable

import boto3
import numpy as np
from botocore.config import Config as BotoConfig

COHERE_MODEL_ID = "cohere.embed-v4:0"
E5_MODEL_ID = "intfloat/e5-mistral-7b-instruct"


def _bedrock_client(region: str):
    # Bedrock enforces quotas per account; bump boto retry budget so bursts don't throw.
    cfg = BotoConfig(
        retries={"max_attempts": 8, "mode": "adaptive"},
        max_pool_connections=64,
        read_timeout=60,
    )
    return boto3.client("bedrock-runtime", region_name=region, config=cfg)


def embed_cohere_v4(prompts: list[str], region: str = "us-east-1",
                    batch_size: int = 24, input_type: str = "search_document",
                    max_workers: int = 2,
                    max_chars_per_batch: int = 40_000,
                    checkpoint_dir: Path | None = None) -> np.ndarray:
    """Embed via Bedrock InvokeModel. Returns (N, 1536) float32.

    Throttle-tolerant design:
      - Bedrock Cohere v4 enforces a tokens-per-minute quota that is easy to
        exceed on bursty batches. We cap per-batch character count (~40K ≈ 10K
        tokens) and use only 2 concurrent workers.
      - Retries are exponential up to 20 attempts with cap ~2 min. Once we
        exhaust them we raise; checkpointed batches let the job resume without
        re-paying for successful calls.
      - `checkpoint_dir` stores per-batch `.npy` + an index file so a crash
        (throttle exhaustion, network flake) can be recovered by re-running.
    """
    client = _bedrock_client(region)

    batches: list[tuple[int, int]] = []
    i = 0
    while i < len(prompts):
        j = min(i + batch_size, len(prompts))
        char_sum = 0
        for k in range(i, j):
            char_sum += len(prompts[k])
            if char_sum > max_chars_per_batch and k > i:
                j = k
                break
        batches.append((i, j))
        i = j

    ckpt_dir: Path | None = Path(checkpoint_dir) if checkpoint_dir else None
    if ckpt_dir is not None:
        ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _batch_path(bi: int) -> Path | None:
        return ckpt_dir / f"batch_{bi:06d}.npy" if ckpt_dir else None

    done_idx = set()
    if ckpt_dir is not None:
        for p in ckpt_dir.glob("batch_*.npy"):
            done_idx.add(int(p.stem.split("_")[1]))
        if done_idx:
            print(f"    cohere: resuming — {len(done_idx)}/{len(batches)} batches done",
                  flush=True)

    results: dict[int, np.ndarray] = {}

    def _call(bi: int) -> int:
        if bi in done_idx:
            return bi
        a, b = batches[bi]
        body = json.dumps({
            "texts": prompts[a:b],
            "input_type": input_type,
            "embedding_types": ["float"],
        })
        delay = 3.0
        for attempt in range(20):
            try:
                # NOTE (2026-07-17 converse-migration audit): this stays on
                # invoke_model DELIBERATELY. Bedrock's converse API supports
                # text-generation (chat) models only — it has no embeddings
                # support, so cohere.embed-* models MUST be called via
                # invoke_model. Do not flag/migrate this call site.
                resp = client.invoke_model(modelId=COHERE_MODEL_ID, body=body,
                                           contentType="application/json", accept="application/json")
                payload = json.loads(resp["body"].read())
                vec = np.asarray(payload["embeddings"]["float"], dtype=np.float32)
                results[bi] = vec
                p = _batch_path(bi)
                if p is not None:
                    np.save(p, vec)
                return bi
            except client.exceptions.ThrottlingException:
                time.sleep(delay)
                delay = min(delay * 1.6, 120.0)
            except Exception as e:
                print(f"    cohere batch {bi} [{a}:{b}] failed: {e}", flush=True)
                raise
        raise RuntimeError(f"cohere batch {bi} exhausted retries")

    t0 = time.time()
    pending = [bi for bi in range(len(batches)) if bi not in done_idx]
    completed = 0
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for _ in pool.map(_call, pending):
            completed += 1
            if completed % 10 == 0 or completed == len(pending):
                done = sum(batches[bi][1] - batches[bi][0]
                           for bi in range(len(batches))
                           if bi in results or bi in done_idx)
                rate = done / max(time.time() - t0, 1e-9)
                print(f"    cohere: {done:,}/{len(prompts):,} "
                      f"({rate:.0f} prompts/s)", flush=True)

    out = np.empty((len(prompts), 1536), dtype=np.float32)
    for bi, (a, b) in enumerate(batches):
        if bi in results:
            out[a:b] = results[bi]
        else:
            p = _batch_path(bi)
            if p is None or not p.exists():
                raise RuntimeError(f"batch {bi} missing from results and checkpoint")
            out[a:b] = np.load(p)
    return out


def embed_e5_mistral(prompts: list[str], batch_size: int = 16,
                     instruction: str = "Given a query, retrieve relevant passages",
                     max_length: int = 512) -> np.ndarray:
    """Embed with intfloat/e5-mistral-7b-instruct. Requires a single GPU with >= 22 GB.

    Uses bf16 + torch inference_mode; batch_size=16 fits in 22 GB (A10G). Prompts are
    sorted by length so each micro-batch has similar padding (saves ~20-30% wall time).
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(E5_MODEL_ID)
    model = AutoModel.from_pretrained(E5_MODEL_ID, torch_dtype=torch.bfloat16,
                                      device_map="auto",
                                      attn_implementation="sdpa")
    model.eval()

    def _pool_last_token(hidden_states: torch.Tensor, attn_mask: torch.Tensor) -> torch.Tensor:
        seq_lens = attn_mask.sum(dim=1) - 1
        bsz = hidden_states.size(0)
        return hidden_states[torch.arange(bsz, device=hidden_states.device), seq_lens]

    device = next(model.parameters()).device
    # Length-sorted indices -> less padding per batch; we re-permute at the end.
    lengths = [len(p) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: lengths[i])
    inverse = [0] * len(prompts)
    for new_i, old_i in enumerate(order):
        inverse[old_i] = new_i
    sorted_prompts = [prompts[i] for i in order]

    out_sorted: list[np.ndarray] = []
    t0 = time.time()
    for i in range(0, len(sorted_prompts), batch_size):
        batch = [f"Instruct: {instruction}\nQuery: {p}" for p in sorted_prompts[i:i + batch_size]]
        enc = tok(batch, padding=True, truncation=True, max_length=max_length,
                  return_tensors="pt").to(device)
        with torch.inference_mode():
            last_hidden = model(**enc).last_hidden_state
        pooled = _pool_last_token(last_hidden, enc["attention_mask"])
        pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
        out_sorted.append(pooled.float().cpu().numpy())
        if (i // batch_size) % 25 == 0 or i + batch_size >= len(sorted_prompts):
            done = min(i + batch_size, len(sorted_prompts))
            rate = done / max(time.time() - t0, 1e-9)
            print(f"    e5-mistral: {done:,}/{len(sorted_prompts):,} "
                  f"({rate:.1f} prompts/s)", flush=True)
    sorted_mat = np.vstack(out_sorted).astype(np.float32)
    # Permute back to original order.
    return sorted_mat[inverse]


def save_embeddings(vectors: np.ndarray, query_ids: list[str], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_path, vectors)
    meta_path = out_path.with_suffix(".ids.json")
    with meta_path.open("w") as f:
        json.dump(query_ids, f)


def load_embeddings(emb_path: Path) -> tuple[np.ndarray, list[str]]:
    vectors = np.load(emb_path)
    with emb_path.with_suffix(".ids.json").open() as f:
        query_ids = json.load(f)
    return vectors, query_ids


def concat_embeddings(*arrays: np.ndarray) -> np.ndarray:
    """Multi-embedding concatenation (proposal §6.1)."""
    return np.concatenate(arrays, axis=1)
