#!/usr/bin/env python3
"""Query x model-capability-descriptor cross-encoder, packed with a block attention mask (experiment E).

Each query is followed in ONE sequence by a descriptor suffix for each of the 13 candidate models. The
attention mask lets query tokens attend causally to the query, and lets every token of suffix k attend
to the whole query and causally to suffix k only; suffixes never see each other, and several queries can
share one packed sequence without seeing each other. Position ids restart after the query for every
suffix, so each (query, model) representation equals a separate forward of [query + descriptor_k], at
the cost of one sequence per query instead of 13. The masked mean of suffix k's final hidden states goes
through a small head to the correctness logit of model k.

Protocol identical to ft_scale.py (LRB; 70/30 redraws, 42 = committed split; validation carve-out;
32,768-token chunks, no truncation; 32 queries per optimizer step; 10% warmup + linear decay over
max_epochs; epoch chosen by validation BCE; residual on the fixed-budget hull; within-task AUC). A query
longer than --max-chunk is split; each chunk carries the suffixes and pair embeddings are the
token-weighted mean over chunks, with ft_scale's two-pass gradient (approximate under LoRA dropout,
because the two passes draw different dropout masks, as in ft_scale.py).

Data parallel (launch with torchrun --nproc_per_node G): each optimizer step's 32 queries are split over the
G GPUs by token cost (same deterministic assignment on every rank), each rank backpropagates its share of
the step loss with the GLOBAL valid-pair denominator, gradients are summed by all-reduce, and every rank
takes the same optimizer step. The step gradient therefore equals the single-GPU gradient (up to
floating-point summation order; dropout masks differ). Evaluation is sharded and gathered; rank 0 writes.
With one process nothing changes.

Descriptor (`--descriptor capability`): model name, price rank and the model's accuracy on each dataset
computed on the split's inner-train rows (validation and test excluded). `--descriptor name` keeps only
name and price. Run on EC2 (GPU).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ft_scale", HERE / "ft_scale.py")
FS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FS)
FH, SSH, MH = FS.FH, FS.SSH, FS.MH

AMP = True   # bf16 autocast in real runs; unit tests switch it off to compare in fp32


class PairHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def descriptor_texts(models, costs, scores_inner, valid_inner, labels_inner, mode, tail=True):
    """Pre-generation information only: name, price rank, $ per 1K queries (train-mean cost) and, for
    'capability', accuracy per dataset over the valid inner-train rows passed in."""
    rank = {j: r + 1 for r, j in enumerate(np.argsort(costs))}
    tasks = sorted(set(labels_inner.tolist()))
    out = []
    for j, m in enumerate(models):
        s = f"\n\nCandidate: {m} | price rank {rank[j]}/{len(models)} | ${1000 * costs[j]:.3f} per 1K queries"
        if mode == "capability":
            acc = []
            for t in tasks:
                r = labels_inner == t
                v = valid_inner[r, j].sum()
                acc.append(f"{t} {(scores_inner[r, j] * valid_inner[r, j]).sum() / v:.2f}" if v > 0 else f"{t} n/a")
            s += " | train accuracy " + ", ".join(acc)
        out.append(s + (" | correct?" if tail else ""))
    return out


def task_accuracy(scores_inner, valid_inner, labels_inner):
    """{dataset: (M,) valid-masked inner-train accuracy, NaN where a model has no valid row}."""
    out = {}
    for t in sorted(set(labels_inner.tolist())):
        r = labels_inner == t
        v = valid_inner[r].sum(0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out[t] = np.where(v > 0, (scores_inner[r] * valid_inner[r]).sum(0) / v, np.nan)
    return out


EMB = {"LRB": "routing_artifacts/ec2_minilm_384d.npy", "RB": "routing_artifacts/routerbench_minilm_384d.npy"}


def build_suffixes(mode, tok, models, costs, scores, valid, labels, ti, query_idx, k, emb_path):
    """Suffixes for every query plus a JSON-able summary. capability / name: one shared text per model (E).
    knn: E's capability text + ' | accuracy on the k most similar training questions v' (knn_accuracy).
    owntask: name/price + the model's inner-train accuracy on the query's own dataset (RB)."""
    enc = lambda x: tok(x, add_special_tokens=False)["input_ids"]
    if mode in ("capability", "name"):
        desc = descriptor_texts(models, costs, scores[ti], valid[ti], labels[ti], mode)
        return Suffixes(shared=[enc(x) for x in desc]), {"example": desc[0]}
    tail = enc(" | correct?")
    n, M = scores.shape
    if mode == "knn":
        base_txt = descriptor_texts(models, costs, scores[ti], valid[ti], labels[ti], "capability", tail=False)
        emb = np.load(emb_path).astype(np.float32)
        assert len(emb) == n, (len(emb), n)
        acc = knn_accuracy(emb, labels, scores, valid, ti, query_idx, k=k)
        fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v:.2f}"
        keys = [[fmt(acc[i, j]) for j in range(M)] for i in range(n)]
        mid = {v: enc(f" | accuracy on the {k} most similar training questions {v}") for v in {x for r in keys for x in r}}
        used = np.concatenate([ti, query_idx])
        info = {"k": k, "embedding": str(emb_path), "embedding_note": "precomputed MiniLM-L6 384-d file; the encoder truncates long inputs",
                "nan_fraction_used_rows": float(np.isnan(acc[used]).mean()),
                "example": base_txt[0] + f" | accuracy on the {k} most similar training questions {keys[int(query_idx[0])][0]} | correct?"}
    else:  # owntask
        base_txt = descriptor_texts(models, costs, scores[ti], valid[ti], labels[ti], "name", tail=False)
        tacc = task_accuracy(scores[ti], valid[ti], labels[ti])
        fmt = lambda v: "n/a" if not np.isfinite(v) else f"{v:.2f}"
        keys = [[(labels[i], fmt(tacc[labels[i]][j]) if labels[i] in tacc else "n/a") for j in range(M)] for i in range(n)]
        mid = {kk: enc(f" | train accuracy on this question's dataset ({kk[0]}) {kk[1]}") for kk in {x for r in keys for x in r}}
        info = {"example": base_txt[0] + f" | train accuracy on this question's dataset ({keys[int(query_idx[0])][0][0]}) "
                f"{keys[int(query_idx[0])][0][1]} | correct?"}
    return Suffixes(base=[enc(x) for x in base_txt], mid=mid, keys=keys, tail=tail), info


class Suffixes:
    """Descriptor suffix token lists per query (M lists each). Either one shared list for every query, or
    assembled per query from cached token fragments: base[j] + mid[key[i, j]] + tail."""

    def __init__(self, shared=None, base=None, mid=None, keys=None, tail=None):
        self.shared, self.base, self.mid, self.keys, self.tail = shared, base, mid, keys, tail
        self._shared_total = sum(len(x) for x in shared) if shared is not None else None

    def __getitem__(self, i):
        if self.shared is not None:
            return self.shared
        return [self.base[j] + self.mid[self.keys[i][j]] + self.tail for j in range(len(self.base))]

    def total(self, i):
        if self.shared is not None:
            return self._shared_total
        return sum(len(self.base[j]) + len(self.mid[self.keys[i][j]]) + len(self.tail) for j in range(len(self.base)))

    def max_total(self, n):
        return self._shared_total if self.shared is not None else max(self.total(i) for i in range(n))

    @property
    def M(self):
        return len(self.shared if self.shared is not None else self.base)


def as_suffixes(x):
    return x if isinstance(x, Suffixes) else Suffixes(shared=x)


def build_pack(items, item_sufs, device):
    """items: list of query-chunk token lists; item_sufs: the M suffix token lists of each item. Returns
    input_ids (1,T), position_ids (1,T), boolean 4D mask (1,1,T,T) (True = may attend) and, per item, the
    (start, end) span of each model's suffix."""
    ids, pos, seg, blk = [], [], [], []
    spans = []
    for g, (prefix, suf) in enumerate(zip(items, item_sufs)):
        P = len(prefix)
        ids += prefix; pos += list(range(P)); seg += [g] * P; blk += [0] * P
        item_spans = []
        for k, s in enumerate(suf):
            start = len(ids)
            ids += s; pos += list(range(P, P + len(s))); seg += [g] * len(s); blk += [k + 1] * len(s)
            item_spans.append((start, start + len(s)))
        spans.append(item_spans)
    T = len(ids)
    seg_t = torch.tensor(seg, device=device)
    blk_t = torch.tensor(blk, device=device)
    order = torch.arange(T, device=device)
    mask = seg_t[:, None] == seg_t[None, :]                    # built in place: one T x T buffer
    mask &= order[None, :] <= order[:, None]
    mask &= (blk_t[None, :] == 0) | (blk_t[None, :] == blk_t[:, None])
    return (torch.tensor([ids], device=device), torch.tensor([pos], device=device),
            mask[None, None], spans)


def pack_embeddings(bb, items, sufs, device, shared=False):
    """(len(items), M, hidden) float32 mean final hidden state of each suffix, one packed forward. sufs is one
    suffix list per item, or (shared=True) a single suffix list used for every item."""
    if shared:
        sufs = [sufs] * len(items)
    ids, pos, mask, spans = build_pack(items, sufs, device)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        hs = bb(input_ids=ids, position_ids=pos, attention_mask=mask, use_cache=False).last_hidden_state[0]
    hs = hs.float()
    return torch.stack([torch.stack([hs[a:b].mean(0) for a, b in item]) for item in spans])


def chunk_weights(query_chunks, query_len):
    return [len(c) / float(query_len) for c in query_chunks]


def pooled_embedding(bb, query_chunks, query_len, suf, device):
    """(M, hidden) token-weighted mean over chunks of one query (suf = that query's M suffixes); one packed
    forward per chunk; differentiable."""
    w = chunk_weights(query_chunks, query_len)
    return sum(wk * pack_embeddings(bb, [c], [suf], device)[0] for wk, c in zip(w, query_chunks))


def pack_groups(idx, chunks, S, budget):
    """Group single-chunk queries into packs of <= budget tokens (query + all its suffixes)."""
    S = as_suffixes(S)
    order = sorted(idx, key=lambda i: len(chunks[i][0]))
    packs, cur, cur_t = [], [], 0
    for i in order:
        t = len(chunks[i][0]) + S.total(i)
        if cur and cur_t + t > budget:
            packs.append(cur); cur, cur_t = [], 0
        cur.append(i); cur_t += t
    if cur:
        packs.append(cur)
    return packs


def bce_sum(head, emb, y, v):
    return (nn.functional.binary_cross_entropy_with_logits(head(emb), y, reduction="none") * v).sum()


def step_backward(bb, head, sl, chunks, lengths, Y, V, S, budget, device, denom=None):
    """Accumulate gradients of the step's mean masked pair BCE (denominator = valid pairs in the whole step;
    pass it when sl is one rank's share). Returns the loss value."""
    S = as_suffixes(S)
    denom = float(V[sl].sum()) + 1e-8 if denom is None else denom
    single = [int(i) for i in sl if len(chunks[int(i)]) == 1]
    multi = [int(i) for i in sl if len(chunks[int(i)]) > 1]
    total = 0.0
    for pk in pack_groups(single, chunks, S, budget):
        emb = pack_embeddings(bb, [chunks[i][0] for i in pk], [S[i] for i in pk], device)
        loss = sum(bce_sum(head, emb[n], Y[i].to(device), V[i].to(device)) for n, i in enumerate(pk)) / denom
        loss.backward()
        total += float(loss)
    for i in multi:
        w = chunk_weights(chunks[i], lengths[i])
        with torch.no_grad():
            pooled = pooled_embedding(bb, chunks[i], lengths[i], S[i], device)
        pooled = pooled.detach().requires_grad_(True)
        loss = bce_sum(head, pooled, Y[i].to(device), V[i].to(device)) / denom
        loss.backward()
        g = pooled.grad
        for wk, c in zip(w, chunks[i]):
            pack_embeddings(bb, [c], [S[i]], device)[0].backward(wk * g)
        total += float(loss)
    return total


@torch.no_grad()
def predict_logits(bb, head, ix, chunks, lengths, S, budget, device):
    """(len(ix), M) logits in eval mode; restores the previous train/eval mode of bb and head."""
    S = as_suffixes(S)
    was_bb, was_head = bb.training, head.training
    bb.eval(); head.eval()
    out = torch.zeros((len(ix), S.M))
    pos = {int(i): n for n, i in enumerate(ix)}
    single = [int(i) for i in ix if len(chunks[int(i)]) == 1]
    for pk in pack_groups(single, chunks, S, budget):
        emb = pack_embeddings(bb, [chunks[i][0] for i in pk], [S[i] for i in pk], device)
        for n, i in enumerate(pk):
            out[pos[i]] = head(emb[n]).float().cpu()
    for i in [int(i) for i in ix if len(chunks[int(i)]) > 1]:
        out[pos[i]] = head(pooled_embedding(bb, chunks[i], lengths[i], S[i], device)).float().cpu()
    bb.train(was_bb); head.train(was_head)
    return out


def query_cost(i, chunks, S):
    return sum(len(c) for c in chunks[i]) + S.total(i) * len(chunks[i])


def shard_step(sl, chunks, S, world):
    """Deterministic longest-first greedy assignment of a step's queries to ranks by token cost."""
    S = as_suffixes(S)
    loads, parts = [0] * world, [[] for _ in range(world)]
    for i in sorted((int(i) for i in sl), key=lambda i: (-query_cost(i, chunks, S), i)):
        r = min(range(world), key=lambda r: (loads[r], r))
        parts[r].append(i); loads[r] += query_cost(i, chunks, S)
    return parts


def allreduce_grads(params, bucket=64 * 2**20):
    """Sum gradients over ranks, in buckets of <= `bucket` elements per dtype (element-wise sums, so the
    result equals one flat all-reduce; buckets keep the 7B full-FT case from doubling gradient memory)."""
    import torch.distributed as dist
    for p in params:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
    cur, n = [], 0

    def flush():
        if not cur:
            return
        flat = torch.cat([p.grad.flatten() for p in cur])
        dist.all_reduce(flat)
        o = 0
        for p in cur:
            k = p.numel(); p.grad.copy_(flat[o:o + k].view_as(p)); o += k
        cur.clear()

    for p in params:
        if cur and (n + p.numel() > bucket or p.grad.dtype != cur[0].grad.dtype):
            flush(); n = 0
        cur.append(p); n += p.numel()
    flush()


def predict_sharded(bb, head, ix, chunks, lengths, S, budget, device, rank, world):
    """predict_logits on this rank's shard of ix (balanced by cost), gathered to every rank in ix order."""
    S = as_suffixes(S)
    if world == 1:
        return predict_logits(bb, head, ix, chunks, lengths, S, budget, device)
    import torch.distributed as dist
    parts = shard_step(ix, chunks, S, world)
    mine = parts[rank]
    out = torch.zeros((len(ix), S.M), device=device)
    if mine:
        pos = {int(i): n for n, i in enumerate(ix)}
        local = predict_logits(bb, head, mine, chunks, lengths, S, budget, device).to(device)
        out[torch.tensor([pos[i] for i in mine], device=device)] = local
    dist.all_reduce(out)
    return out.cpu()


def knn_accuracy(emb, labels, scores, valid, ti, query_idx, k=32, folds=5, seed=0):
    """(n, M) valid-masked mean score of each model over a query's k nearest inner-train neighbours from the
    same dataset (cosine on L2-normalised emb); NaN where no valid neighbour and for rows outside
    ti | query_idx. Inner-train rows (ti) use 5-fold cross-fitting inside ti, stratified by dataset: the
    neighbour pool of a row in fold f is the other four folds, so no query is its own neighbour. query_idx
    rows (validation, test) get the mean of the five values computed against each of the same five
    four-fold pools, so train-time and test-time values come from neighbour pools of the same size. No row
    outside ti is ever a neighbour."""
    E = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    n, M = scores.shape
    out = np.full((n, M), np.nan)
    rng = np.random.RandomState(seed)
    fold = np.empty(len(ti), int)
    for t in sorted(set(labels[ti].tolist())):
        w = np.where(labels[ti] == t)[0]
        fold[w] = rng.permutation(len(w)) % folds
    fold_of = dict(zip(ti.tolist(), fold.tolist()))

    def value(rows, pool_rows):
        res = np.full((len(rows), M), np.nan)
        if len(rows) == 0 or len(pool_rows) == 0:
            return res
        sim = E[rows] @ E[pool_rows].T
        kk = min(k, len(pool_rows))
        nb = np.argpartition(-sim, kk - 1, axis=1)[:, :kk]
        P = pool_rows[nb]                                       # (len(rows), kk) neighbour ids
        v = valid[P]; s = scores[P] * v
        den = v.sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            res[:] = np.where(den > 0, s.sum(1) / den, np.nan)
        return res

    qi = np.asarray(query_idx, int)
    for t in sorted(set(labels[ti].tolist())):
        tt = ti[labels[ti] == t]
        ft = np.array([fold_of[i] for i in tt])
        q = qi[labels[qi] == t] if len(qi) else qi
        qvals = []
        for f in range(folds):
            pool_f = tt[ft != f]
            out[tt[ft == f]] = value(tt[ft == f], pool_f)
            qvals.append(value(q, pool_f))
        if len(q):
            with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
                __import__("warnings").simplefilter("ignore", RuntimeWarning)
                out[q] = np.nanmean(np.stack(qvals), axis=0)
    return out


def run_tag(args):
    short = {"Qwen/Qwen2.5-7B": "q7b", "Qwen/Qwen2.5-1.5B": "q1.5b", "Qwen/Qwen2.5-14B": "q14b"}.get(
        args.backbone, args.backbone.split("/")[-1])
    return ("" if args.pool == "LRB" else f"{args.pool}_") + (f"{short}_xencpack_{args.descriptor}_split_{args.split_seed}_seed_{args.seed}_lr{args.bb_lr:g}" + (f"_r{args.lora_r}" if args.arm == "lora" else "_fullft")
            + (f"_trend{args.max_epochs}" if args.no_early_stop else "") + args.tag_suffix)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="Qwen/Qwen2.5-7B")
    ap.add_argument("--pool", choices=["LRB", "RB"], default="LRB")
    ap.add_argument("--descriptor", choices=["capability", "name", "knn", "owntask"], default="capability")
    ap.add_argument("--knn-k", type=int, default=32)
    ap.add_argument("--split-seed", type=int, required=True, help="42 = committed split")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--bb-lr", type=float, default=1e-4)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--lora-r", type=int, default=8, help="8 = arm A")
    ap.add_argument("--arm", choices=["lora", "ft"], default="lora",
                    help="ft = full fine-tune (fp32 weights, bf16 autocast, AdamW8bit, as ft_scale.py --arm ft)")
    ap.add_argument("--max-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--no-early-stop", action="store_true")
    ap.add_argument("--step-queries", type=int, default=32)
    ap.add_argument("--max-chunk", type=int, default=32768)
    ap.add_argument("--pack-budget", type=int, default=36000, help="max tokens per packed sequence")
    ap.add_argument("--train-fraction", type=float, default=0.7)
    ap.add_argument("--smoke", type=int, default=0, help="stress step + this many random steps, predict 64 val queries, exit")
    ap.add_argument("--tag-suffix", default="")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    tag = run_tag(args)
    if not args.smoke and (out_dir / f"{tag}.json").exists():
        raise SystemExit(f"refusing to overwrite {out_dir / tag}.json")
    import os
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    if world > 1:
        import torch.distributed as dist
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dist.init_process_group("nccl")
    device = f"cuda:{torch.cuda.current_device()}"
    log = print if rank == 0 else (lambda *a, **k: None)
    torch.backends.cuda.enable_math_sdp(False)   # an arbitrary mask must use the mem-efficient kernel; never the T^2 x heads math path
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    pool = SSH.load_pool(args.pool)
    d = FS.ROUTING / SSH.POOLS[args.pool]["split_dir"]
    rows = FS._load_jsonl(d / "train.jsonl") + FS._load_jsonl(d / "test.jsonl")
    queries = [r["query"] for r in rows]
    assert len(queries) == len(pool["labels"])
    n = len(queries)
    if args.split_seed == 42:
        tr, te = np.arange(pool["n_train"]), np.arange(pool["n_train"], n)
    else:
        tr, te = SSH.stratified_split(pool["labels"], args.train_fraction, args.split_seed)
    labels = np.asarray(pool["labels"])
    a, b = SSH.stratified_split(labels[tr], 1.0 - args.val_frac, args.val_seed)
    ti, vi = tr[a], tr[b]
    assert not (set(ti) & set(vi)) and not (set(ti) & set(te)) and not (set(vi) & set(te))
    scores = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
    valid = pool["valid"].astype(np.float32)
    models, costs = list(pool["models"]), np.asarray(pool["costs"], float)

    tok = AutoTokenizer.from_pretrained(args.backbone)
    S, dinfo = build_suffixes(args.descriptor, tok, models, costs, scores, valid, labels, ti,
                              np.concatenate([vi, te]), args.knn_k, FS.REPO / EMB[args.pool])
    suf_max = S.max_total(n)
    chunks, lengths, tokinfo = FS.tokenize(queries, tok, args.max_chunk)
    tokinfo.update(descriptor=args.descriptor, descriptor_tokens_max_per_query=int(suf_max),
                   descriptor_tokens_mean_per_query=float(np.mean([S.total(i) for i in range(n)])))
    if args.max_chunk + suf_max > args.pack_budget:
        raise SystemExit(f"pack budget {args.pack_budget} < max chunk {args.max_chunk} + suffixes {suf_max}")
    log(json.dumps(tokinfo), "| descriptor", json.dumps({k: v for k, v in dinfo.items() if k != "example"}), flush=True)
    log("descriptor example:", dinfo["example"][:400], flush=True)

    bb = AutoModel.from_pretrained(args.backbone, torch_dtype=torch.float32 if args.arm == "ft" else torch.bfloat16,
                                   attn_implementation="sdpa").to(device)
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bb.config.use_cache = False
    if args.arm == "lora":
        bb.enable_input_require_grads()
        bb = get_peft_model(bb, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    head = PairHead(bb.config.hidden_size).to(device)
    bb_params = [p for p in bb.parameters() if p.requires_grad]
    if world > 1:                                   # identical start on every rank, then rank-specific dropout
        for p in list(head.parameters()) + bb_params:
            dist.broadcast(p.data, 0)
        torch.manual_seed(args.seed + 1000 * rank)
    groups = [{"params": list(head.parameters()), "lr": args.head_lr}, {"params": bb_params, "lr": args.bb_lr}]
    if args.arm == "ft":
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(ti) / args.step_queries)
    total = steps_per_epoch * args.max_epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    Y, V = torch.tensor(scores), torch.tensor(valid)


    def step(sl):
        if world == 1:
            loss = step_backward(bb, head, sl, chunks, lengths, Y, V, S, args.pack_budget, device)
        else:
            mine = shard_step(sl, chunks, S, world)[rank]
            loss = step_backward(bb, head, mine, chunks, lengths, Y, V, S, args.pack_budget, device,
                                 denom=float(V[[int(i) for i in sl]].sum()) + 1e-8) if mine else 0.0
            allreduce_grads(list(head.parameters()) + bb_params)
            t = torch.tensor([loss], device=device); dist.all_reduce(t); loss = float(t)
        torch.nn.utils.clip_grad_norm_(list(head.parameters()) + bb_params, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        return loss

    predict = lambda ix: predict_sharded(bb, head, ix, chunks, lengths, S, args.pack_budget, device, rank, world)

    if args.smoke:
        bb.train(); head.train()
        single = sorted([i for i in ti if len(chunks[i]) == 1], key=lambda i: -lengths[i])
        multi = sorted([i for i in ti if len(chunks[i]) > 1], key=lambda i: -len(chunks[i]))
        stress = np.array(single[:4] + multi[:1])
        t1 = time.time()
        step(stress)
        log(f"  stress step (lengths {[int(lengths[i]) for i in stress]}): {time.time() - t1:.1f}s "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        order = np.random.permutation(len(ti))
        times = []
        for k in range(args.smoke):
            t1 = time.time()
            step(ti[order[k * args.step_queries:(k + 1) * args.step_queries]])
            times.append(time.time() - t1)
            log(f"  smoke step {k + 1}: {times[-1]:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        t2 = time.time()
        pv = predict(vi[:64])
        log(f"  predict 64 val queries: {time.time() - t2:.1f}s, finite {bool(torch.isfinite(pv).all())}, "
              f"bb.training restored {bb.training}", flush=True)
        log(f"  steps/epoch {steps_per_epoch}; world {world}; est. train min/epoch {np.median(times) * steps_per_epoch / 60:.0f}; SMOKE OK", flush=True)
        if world > 1:
            dist.destroy_process_group()
        return

    t0 = time.time()
    hist, best, best_ep, bad, best_pred = [], float("inf"), None, 0, None
    for ep in range(args.max_epochs):
        te0 = time.time()
        bb.train(); head.train()
        order = np.random.permutation(len(ti))
        tl = sum(step(ti[order[k:k + args.step_queries]]) for k in range(0, len(ti), args.step_queries))
        lv = float(FS.masked_bce_sum(predict(vi), Y[vi], V[vi]) / (V[vi].sum() + 1e-8))
        if not math.isfinite(lv):
            if rank != 0:
                raise SystemExit(1)
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{tag}.FAILED.json").write_text(json.dumps({"config": vars(args), "history": hist, "epoch": ep}, default=float))
            raise SystemExit(f"non-finite validation BCE at epoch {ep}")
        pte = torch.sigmoid(predict(te)).numpy()
        auc, _ = FH.probe_auc(pte, scores[te], valid[te])
        diag = FS.epoch_diagnostics(pte, scores, valid, labels, tr, te, pool["costs"])
        hist.append({"epoch": ep, "train_loss_sum": tl, "val_masked_bce": lv, "test_probe_auc_diag": auc,
                     "epoch_s": time.time() - te0, **diag})
        log(f"  ep{ep}: val_bce={lv:.4f} within-AUC {diag['test_within_task_auc_diag']} "
              f"resid {diag['test_resid_diag']} epoch {(time.time() - te0) / 60:.1f}min", flush=True)
        if lv < best - 1e-5:
            best, best_ep, bad, best_pred = lv, ep, 0, pte
        else:
            bad += 1
            if bad >= args.patience and not args.no_early_stop:
                break

    pred = best_pred
    if rank != 0:
        dist.destroy_process_group()
        return
    rows_h = MH.decompose(scores[tr], labels[tr], scores[te], labels[te], pred, pool["costs"], hull=True)
    summary = MH.stats(rows_h)
    auc, n_auc = FH.probe_auc(pred, scores[te], valid[te])
    wauc, ncell = FS.within_task_auc(pred, scores[te], valid[te], labels[te])
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tag}.npz", test_indices=te, predictions=pred.astype(np.float32),
                        model_names=np.asarray(models), model_costs=costs)
    cell = {
        "arm": f"xencpack_{args.descriptor}" + ("_fullft" if args.arm == "ft" else ""), "split_seed": args.split_seed, "head_seed": args.seed,
        "backbone": args.backbone, "config": vars(args), "tokenization": tokinfo,
        "pool": args.pool, "descriptor_info": dinfo, "descriptor_example": dinfo["example"], "n_train": int(len(tr)), "n_test": int(len(te)),
        "retained": summary is not None, "n_retained_hull_rows": len(rows_h),
        "summary": summary, "budget_rows": rows_h, "probe_auc": auc, "n_models_in_auc": n_auc,
        "within_task_auc": wauc, "n_within_cells": ncell,
        "macro_lambda0": FH.macro_at_lambda0(pred, scores[te], labels[te]),
        "fit": {"selected_epoch": best_ep, "epochs_run": len(hist), "history": hist,
                "selection": "min val masked BCE on a stratified carve-out of train (improvement > 1e-5)"},
        "wall_s": time.time() - t0, "world_size": world,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                        "peft": __import__("peft").__version__, "gpu": torch.cuda.get_device_name(0)},
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(cell, indent=1, default=float))
    log(f"[{tag}] resid {None if summary is None else round(summary['resid'], 3)} within-AUC {wauc} "
          f"wall {cell['wall_s'] / 60:.1f}min", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
