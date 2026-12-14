#!/usr/bin/env python3
"""Experiment M (ANALYSIS_PLAN_20261027.md): query-only full fine-tune of a backbone too large for one GPU
(Qwen2.5-14B), FSDP full sharding over the GPUs of one machine. Launch: torchrun --nproc_per_node 8.

Protocol = ft_scale.py --arm ft (same splits, validation carve-out, 32,768-token chunks without truncation,
32 queries per optimizer step, masked BCE over valid pairs with the step's GLOBAL denominator, 10% warmup +
linear decay, grad-norm clip 1.0, epoch chosen by validation BCE, same Head and scoring), except:
  * parameters are FSDP-sharded fp32 (no FSDP mixed precision; the forward runs under bf16 autocast exactly
    like ft_scale), optimizer = torch AdamW on the shards (AdamW8bit does not compose with FSDP flat
    parameters; disclosed in the plan);
  * each step's queries are split over ranks by token cost. FSDP issues collectives in every forward and
    backward, so all ranks must run the same number of forwards: each rank's work is a list of no-grad
    forwards (pass 1 of chunked queries) followed by forward+backward units (single-chunk micro-batches and
    pass 2 of chunked queries), and shorter lists are padded with 1-token dummy units whose loss weight is 0;
  * FSDP averages gradients over ranks, so the local loss is multiplied by world size (the result is the
    sum of rank gradients = the single-process gradient); the small Head is replicated and its gradients are
    summed with an all-reduce.
Run on EC2 (GPU).
"""
from __future__ import annotations

import argparse
import functools
import importlib.util
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ft_scale", HERE / "ft_scale.py")
FS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FS)
FH, SSH, MH = FS.FH, FS.SSH, FS.MH
AMP = True


def forward_sum(bb, ids, msk):
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=AMP):
        hs = bb(input_ids=ids, attention_mask=msk).last_hidden_state
    return (hs.float() * msk.unsqueeze(-1).float()).sum(1)


def shard(sl, chunks, world):
    """Deterministic longest-first greedy split of a step's queries over ranks by token count."""
    cost = lambda i: sum(len(c) for c in chunks[i])
    loads, parts = [0] * world, [[] for _ in range(world)]
    for i in sorted((int(i) for i in sl), key=lambda i: (-cost(i), i)):
        r = min(range(world), key=lambda r: (loads[r], r))
        parts[r].append(i); loads[r] += cost(i)
    return parts


def max_over_ranks(x, device):
    t = torch.tensor([x], device=device)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return int(t.item())


def step_grads(bb, head, mine, chunks, lengths, Y, V, denom, budget, pad_id, device, world):
    """Accumulate this rank's share of the step gradient (sum over ranks = single-process gradient).
    Every rank runs the same number of no-grad forwards and forward+backward units."""
    single = [i for i in mine if len(chunks[i]) == 1]
    multi = [i for i in mine if len(chunks[i]) > 1]
    dummy = ([pad_id], )
    # pass 1: no-grad forwards for chunked queries -> pooled embeddings
    nf = [(i, c) for i in multi for c in chunks[i]]
    n_nf = max_over_ranks(len(nf), device)
    tot = {}
    with torch.no_grad():
        for k in range(n_nf):
            if k < len(nf):
                i, c = nf[k]
                ids, msk = FS.pad([c], pad_id, device)
                s = forward_sum(bb, ids, msk)[0]
                tot[i] = s if i not in tot else tot[i] + s
            else:
                ids, msk = FS.pad([dummy[0]], pad_id, device)
                forward_sum(bb, ids, msk)
    total = 0.0
    units = []                                 # ("mb", [ids]) or ("chunk", i, c, grad)
    for mb in FS.microbatches(single, lengths, budget):
        units.append(("mb", mb))
    for i in multi:
        emb = (tot[i] / lengths[i]).detach().requires_grad_(True)
        loss = FS.objective_sum(head(emb.unsqueeze(0)), Y[[i]].to(device), V[[i]].to(device)) / denom
        (loss * world).backward()              # head part of the chunked query's gradient
        total += float(loss)
        g = emb.grad / lengths[i]
        for c in chunks[i]:
            units.append(("chunk", i, c, g))
    n_u = max_over_ranks(len(units), device)
    for k in range(n_u):
        if k < len(units) and units[k][0] == "mb":
            mb = units[k][1]
            ids, msk = FS.pad([chunks[i][0] for i in mb], pad_id, device)
            emb = forward_sum(bb, ids, msk) / torch.tensor([lengths[i] for i in mb], device=device,
                                                           dtype=torch.float32).unsqueeze(1)
            loss = FS.objective_sum(head(emb), Y[mb].to(device), V[mb].to(device)) / denom
            (loss * world).backward()
            total += float(loss)
        elif k < len(units):
            _, i, c, g = units[k]
            ids, msk = FS.pad([c], pad_id, device)
            forward_sum(bb, ids, msk)[0].backward(g)    # g already carries the world factor (from (loss * world).backward())
        else:
            ids, msk = FS.pad([dummy[0]], pad_id, device)
            (forward_sum(bb, ids, msk).sum() * 0.0).backward()
    return total


def allreduce_head(head, world):
    for p in head.parameters():
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad)
        p.grad.div_(world)                     # local losses were multiplied by world


@torch.no_grad()
def clip_joint(bb, head, max_norm):
    """One global-norm clip over backbone shards + head, as ft_scale's clip over head + backbone params."""
    nb = bb.clip_grad_norm_(float("inf"))     # FSDP total norm over all shards (no clipping at inf)
    nh = torch.nn.utils.clip_grad_norm_(head.parameters(), float("inf"))
    total = torch.sqrt(nb.float() ** 2 + nh.float().to(nb.device) ** 2)
    coef = torch.clamp(max_norm / (total + 1e-6), max=1.0)
    for p in list(bb.parameters()) + list(head.parameters()):
        if p.grad is not None:
            p.grad.mul_(coef.to(p.grad.device))
    return float(total)


@torch.no_grad()
def embed_sharded(bb, chunks, lengths, idx, budget, pad_id, device, rank, world):
    """(len(idx), H) fp32 CPU mean-pooled embeddings; each rank embeds a shard, padded to equal forwards."""
    parts = shard(idx, chunks, world)
    mine = parts[rank]
    single = [i for i in mine if len(chunks[i]) == 1]
    jobs = [("mb", mb) for mb in FS.microbatches(single, lengths, budget)]
    jobs += [("chunk", i, c) for i in mine if len(chunks[i]) > 1 for c in chunks[i]]
    n = max_over_ranks(len(jobs), device)
    H = None
    loc = {}
    for k in range(n):
        if k < len(jobs) and jobs[k][0] == "mb":
            mb = jobs[k][1]
            ids, msk = FS.pad([chunks[i][0] for i in mb], pad_id, device)
            s = forward_sum(bb, ids, msk)
            for q, i in enumerate(mb):
                loc[i] = s[q] / lengths[i]
        elif k < len(jobs):
            _, i, c = jobs[k]
            ids, msk = FS.pad([c], pad_id, device)
            s = forward_sum(bb, ids, msk)[0] / lengths[i]
            loc[i] = s if i not in loc else loc[i] + s
        else:
            ids, msk = FS.pad([[pad_id]], pad_id, device)
            s = forward_sum(bb, ids, msk)
        H = s.shape[-1]
    H = max_over_ranks(H or 0, device)
    pos = {int(i): q for q, i in enumerate(idx)}
    out = torch.zeros((len(idx), H), device=device)
    for i, e in loc.items():
        out[pos[i]] = e
    dist.all_reduce(out)
    return out.cpu()


def wrap(bb, device):
    from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy
    from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
    layer_cls = type(bb.layers[0])
    return FSDP(bb, auto_wrap_policy=functools.partial(transformer_auto_wrap_policy, transformer_layer_cls={layer_cls}),
                sharding_strategy=ShardingStrategy.FULL_SHARD, device_id=torch.cuda.current_device(),
                use_orig_params=True, limit_all_gathers=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="Qwen/Qwen2.5-14B")
    ap.add_argument("--split-seed", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--val-seed", type=int, default=0)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--bb-lr", type=float, default=2e-6)
    ap.add_argument("--head-lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--max-epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--step-queries", type=int, default=32)
    ap.add_argument("--token-budget", type=int, default=32768)
    ap.add_argument("--max-chunk", type=int, default=32768)
    ap.add_argument("--train-fraction", type=float, default=0.7)
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()
    short = {"Qwen/Qwen2.5-14B": "q14b", "Qwen/Qwen2.5-7B": "q7b", "Qwen/Qwen2.5-1.5B": "q1.5b"}.get(
        args.backbone, args.backbone.split("/")[-1])
    tag = f"{short}_ftfsdp_split_{args.split_seed}_seed_{args.seed}_lr{args.bb_lr:g}"
    out_dir = Path(args.out_dir)
    if not args.smoke and (out_dir / f"{tag}.json").exists():
        raise SystemExit(f"refusing to overwrite {out_dir / tag}.json")
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = f"cuda:{torch.cuda.current_device()}"
    log = print if rank == 0 else (lambda *a, **k: None)
    torch.manual_seed(args.seed); np.random.seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    pool = SSH.load_pool("LRB")
    d = FS.ROUTING / SSH.POOLS["LRB"]["split_dir"]
    rows = FS._load_jsonl(d / "train.jsonl") + FS._load_jsonl(d / "test.jsonl")
    queries = [r["query"] for r in rows]
    n = len(queries)
    if args.split_seed == 42:
        tr, te = np.arange(pool["n_train"]), np.arange(pool["n_train"], n)
    else:
        tr, te = SSH.stratified_split(pool["labels"], args.train_fraction, args.split_seed)
    labels = np.asarray(pool["labels"])
    a, b = SSH.stratified_split(labels[tr], 1.0 - args.val_frac, args.val_seed)
    ti, vi = tr[a], tr[b]
    scores = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
    valid = pool["valid"].astype(np.float32)
    Y, V = torch.tensor(scores), torch.tensor(valid)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    chunks, lengths, tokinfo = FS.tokenize(queries, tok, args.max_chunk)
    log(json.dumps(tokinfo), flush=True)

    bb = AutoModel.from_pretrained(args.backbone, torch_dtype=torch.float32, attn_implementation="sdpa")
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bb.config.use_cache = False
    pad_id = bb.config.pad_token_id if bb.config.pad_token_id is not None else 0
    hidden = bb.config.hidden_size
    bb = wrap(bb, device)
    head = FS.Head(hidden, scores.shape[1]).to(device)
    for p in head.parameters():
        dist.broadcast(p.data, 0)
    torch.manual_seed(args.seed + 1000 * rank)
    opt = torch.optim.AdamW([{"params": list(head.parameters()), "lr": args.head_lr},
                             {"params": [p for p in bb.parameters() if p.requires_grad], "lr": args.bb_lr}],
                            weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(ti) / args.step_queries)
    total = steps_per_epoch * args.max_epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    def step(sl):
        sl = [int(i) for i in sl]
        denom = float(V[sl].sum()) + 1e-8
        mine = shard(sl, chunks, world)[rank]
        loss = step_grads(bb, head, mine, chunks, lengths, Y, V, denom, args.token_budget, pad_id, device, world)
        allreduce_head(head, world)
        clip_joint(bb, head, 1.0)
        opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        t = torch.tensor([loss], device=device); dist.all_reduce(t)
        return float(t)

    def predict(ix):
        bb.eval(); head.eval()
        E = embed_sharded(bb, chunks, lengths, list(ix), args.token_budget, pad_id, device, rank, world)
        with torch.no_grad():
            out = head(E.to(device)).float().cpu()
        bb.train(); head.train()
        return out

    if args.smoke:
        bb.train(); head.train()
        single = sorted([i for i in ti if len(chunks[i]) == 1], key=lambda i: -lengths[i])
        multi = sorted([i for i in ti if len(chunks[i]) > 1], key=lambda i: -len(chunks[i]))
        t1 = time.time(); step(np.array(single[:4] + multi[:1]))
        log(f"  stress step: {time.time() - t1:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        order = np.random.permutation(len(ti)); times = []
        for k in range(args.smoke):
            t1 = time.time(); step(ti[order[k * args.step_queries:(k + 1) * args.step_queries]]); times.append(time.time() - t1)
            log(f"  smoke step {k + 1}: {times[-1]:.1f}s peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GiB", flush=True)
        t2 = time.time(); pv = predict(vi[:64])
        log(f"  predict 64 val: {time.time() - t2:.1f}s finite {bool(torch.isfinite(pv).all())}", flush=True)
        log(f"  steps/epoch {steps_per_epoch}; world {world}; est. train min/epoch {np.median(times) * steps_per_epoch / 60:.0f}; SMOKE OK", flush=True)
        dist.destroy_process_group(); return

    t0 = time.time()
    hist, best, best_ep, bad, best_pred = [], float("inf"), None, 0, None
    for ep in range(args.max_epochs):
        te0 = time.time(); bb.train(); head.train()
        order = np.random.permutation(len(ti))
        tl = sum(step(ti[order[k:k + args.step_queries]]) for k in range(0, len(ti), args.step_queries))
        lv = float(FS.masked_bce_sum(predict(vi), Y[vi], V[vi]) / (V[vi].sum() + 1e-8))
        if not math.isfinite(lv):
            if rank == 0:
                out_dir.mkdir(parents=True, exist_ok=True)
                (out_dir / f"{tag}.FAILED.json").write_text(json.dumps({"config": vars(args), "history": hist}, default=float))
            raise SystemExit(f"non-finite validation BCE at epoch {ep}")
        pte = torch.sigmoid(predict(te)).numpy()
        auc, _ = FH.probe_auc(pte, scores[te], valid[te])
        diag = FS.epoch_diagnostics(pte, scores, valid, labels, tr, te, pool["costs"])
        hist.append({"epoch": ep, "train_loss_sum": tl, "val_masked_bce": lv, "test_probe_auc_diag": auc,
                     "epoch_s": time.time() - te0, **diag})
        log(f"  ep{ep}: val_bce={lv:.4f} within-AUC {diag['test_within_task_auc_diag']} resid {diag['test_resid_diag']} "
            f"epoch {(time.time() - te0) / 60:.1f}min", flush=True)
        if lv < best - 1e-5:
            best, best_ep, bad, best_pred = lv, ep, 0, pte
        else:
            bad += 1
            if bad >= args.patience:
                break
    if rank == 0:
        pred = best_pred
        rows_h = MH.decompose(scores[tr], labels[tr], scores[te], labels[te], pred, pool["costs"], hull=True)
        summary = MH.stats(rows_h)
        auc, n_auc = FH.probe_auc(pred, scores[te], valid[te])
        wauc, ncell = FS.within_task_auc(pred, scores[te], valid[te], labels[te])
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / f"{tag}.npz", test_indices=te, predictions=pred.astype(np.float32),
                            model_names=np.asarray(pool["models"]), model_costs=np.asarray(pool["costs"], float))
        cell = {"arm": "ft_fsdp", "split_seed": args.split_seed, "head_seed": args.seed, "backbone": args.backbone,
                "config": vars(args), "tokenization": tokinfo, "n_train": int(len(tr)), "n_test": int(len(te)),
                "retained": summary is not None, "n_retained_hull_rows": len(rows_h), "summary": summary,
                "budget_rows": rows_h, "probe_auc": auc, "n_models_in_auc": n_auc, "within_task_auc": wauc,
                "n_within_cells": ncell, "macro_lambda0": FH.macro_at_lambda0(pred, scores[te], labels[te]),
                "fit": {"selected_epoch": best_ep, "epochs_run": len(hist), "history": hist,
                        "selection": "min val masked BCE on a stratified carve-out of train (improvement > 1e-5)"},
                "wall_s": time.time() - t0, "world_size": world,
                "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                                "torch": torch.__version__, "transformers": __import__("transformers").__version__,
                                "gpu": torch.cuda.get_device_name(0)}}
        (out_dir / f"{tag}.json").write_text(json.dumps(cell, indent=1, default=float))
        log(f"[{tag}] resid {None if summary is None else round(summary['resid'], 3)} within-AUC {wauc} "
            f"wall {cell['wall_s'] / 60:.1f}min", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
