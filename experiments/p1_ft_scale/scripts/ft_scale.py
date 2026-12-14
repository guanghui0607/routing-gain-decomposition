#!/usr/bin/env python3
"""Fine-tuning at scale on the matched-budget hull (a reviewer).

One process = one cell (arm x split x seed x hyperparameters). Each cell writes the
same record `p1_ft_hull/scripts/ft_hull.py::run_arm` writes, so `merge_cells.py` can
aggregate with ft_hull's own `aggregate` / `paired_differences`.

Experiments:
  B  Qwen2.5-1.5B, arms frozen / ft (full fine-tune), 9 splits (0..7 + committed 42).
     Recipe = the val-selected cell of the App. ftsweep grid (backbone lr 5e-6, wd 1e-2,
     AdamW8bit, head lr 1e-3, 10% warmup + linear decay).
  A  Qwen2.5-7B, arms frozen / lora, committed split. LoRA grid over lr x rank; selection
     is on one fixed validation carve (val seed 0) shared by every cell.

What differs from ft_hull.py (MiniLM): the backbone, bf16 autocast, gradient
checkpointing, and NO truncation. Queries are tokenized at full length. A query longer
than --max-chunk tokens (the backbone's usable context) is split into consecutive chunks;
its embedding is the token-weighted mean over all chunks (no cross-chunk attention). Every
chunked query is counted in the output. Gradients through chunked queries are exact: the
chunks are forwarded once without grad to get the pooled embedding, the loss gradient
w.r.t. that embedding is taken, then each chunk is re-forwarded with grad and back-propagated
with its share of that gradient. Activation memory is one chunk at a time. (With LoRA
dropout the two passes draw different dropout masks; the base models have no dropout.)

Epoch selection uses the validation carve-out of TRAIN (masked BCE, as ft_hull). Test
predictions are recorded every epoch, and the selected epoch's predictions are scored. The
per-epoch test probe AUC is kept as a diagnostic only and never used for selection.

Run on EC2 (GPU).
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

REPO = Path(__file__).resolve().parents[3]
ROUTING = REPO / "routing" / "llmrouterbench"
sys.path.insert(0, str(ROUTING / "decomp"))
sys.path.insert(0, str(ROUTING))

import multisplit_headline as MH  # noqa: E402
from pareto_macro import _load_jsonl  # noqa: E402


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


FH = _load("ft_hull", REPO / "experiments/p1_ft_hull/scripts/ft_hull.py")
SSH = FH.SSH


class Head(nn.Module):
    """The committed head (as ft_hull.Router.head) on a pooled embedding."""

    def __init__(self, hidden, n_models):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1),
            nn.Linear(256, n_models),
        )

    def forward(self, x):
        return self.net(x)


def tokenize(queries, tok, max_chunk):
    """Full-length token ids per query, split into chunks of <= max_chunk."""
    chunks, lengths = [], []
    for q in queries:
        ids = tok(q, add_special_tokens=True)["input_ids"]
        lengths.append(len(ids))
        chunks.append([ids[i:i + max_chunk] for i in range(0, len(ids), max_chunk)])
    lengths = np.asarray(lengths)
    n_chunks = np.array([len(c) for c in chunks])
    info = {
        "truncation": "none",
        "max_chunk": int(max_chunk),
        "n_queries": int(len(lengths)),
        "n_chunked_queries": int((n_chunks > 1).sum()),
        "max_chunks_per_query": int(n_chunks.max()),
        "total_tokens": int(lengths.sum()),
        "token_len_p50": float(np.percentile(lengths, 50)),
        "token_len_p99": float(np.percentile(lengths, 99)),
        "token_len_max": int(lengths.max()),
    }
    return chunks, lengths, info


def pad(seqs, pad_id, device):
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    msk = torch.zeros((len(seqs), L), dtype=torch.long)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = torch.tensor(s)
        msk[i, :len(s)] = 1
    return ids.to(device), msk.to(device)


def pooled_sum(bb, ids, msk):
    """Sum of last hidden states over real tokens, in fp32. Returns (B, H)."""
    with torch.autocast("cuda", dtype=torch.bfloat16):
        hs = bb(input_ids=ids, attention_mask=msk).last_hidden_state
    return (hs.float() * msk.unsqueeze(-1).float()).sum(1)


def microbatches(idx, lengths, budget):
    """Group single-chunk queries into micro-batches of <= budget padded tokens."""
    order = sorted(idx, key=lambda i: lengths[i])
    out, cur, cur_max = [], [], 0
    for i in order:
        m = max(cur_max, lengths[i])
        if cur and m * (len(cur) + 1) > budget:
            out.append(cur)
            cur, m = [], lengths[i]
        cur.append(i)
        cur_max = m
    if cur:
        out.append(cur)
    return out


@torch.no_grad()
def embed(bb, chunks, lengths, idx, budget, pad_id, device):
    """Mean-pooled embeddings for idx (fp32, CPU)."""
    bb.eval()
    out = {}
    single = [i for i in idx if len(chunks[i]) == 1]
    for mb in microbatches(single, lengths, budget):
        ids, msk = pad([chunks[i][0] for i in mb], pad_id, device)
        s = pooled_sum(bb, ids, msk)
        for k, i in enumerate(mb):
            out[i] = (s[k] / lengths[i]).cpu()
    for i in idx:
        if len(chunks[i]) > 1:
            tot = None
            for c in chunks[i]:
                ids, msk = pad([c], pad_id, device)
                s = pooled_sum(bb, ids, msk)[0]
                tot = s if tot is None else tot + s
            out[i] = (tot / lengths[i]).cpu()
    return torch.stack([out[i] for i in idx])


def masked_bce_sum(logit, y, m):
    return (nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum()


OBJECTIVE = "bce"


def within_task_auc(pred, scores, valid, labels, min_n=30, min_class=5):
    """Mean AUC over (task, model) cells: does the predictor rank one model's correct answers above its
    wrong ones among queries of the same task (the paper's within-task probe AUC)."""
    from sklearn.metrics import roc_auc_score
    aucs = []
    for task in np.unique(labels):
        rows = labels == task
        for m in range(pred.shape[1]):
            ok = rows & (valid[:, m] > 0)
            y = (scores[ok, m] >= 0.999).astype(int)
            if ok.sum() < min_n or y.sum() < min_class or (1 - y).sum() < min_class:
                continue
            aucs.append(roc_auc_score(y, pred[ok, m]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def epoch_diagnostics(pte, scores, valid, labels, tr, te, costs):
    """Test-side diagnostics recorded every epoch; never used for selection."""
    wauc, ncell = within_task_auc(pte, scores[te], valid[te], labels[te])
    st = MH.stats(MH.decompose(scores[tr], labels[tr], scores[te], labels[te], pte, costs, hull=True))
    return {"test_within_task_auc_diag": wauc, "n_within_cells": ncell,
            "test_resid_diag": None if st is None else st["resid"]}


def objective_sum(logit, y, m):
    """Summed training/selection objective. "bce_listwise" adds, per query whose valid models are
    neither all right nor all wrong, cross-entropy between softmax over model logits and the
    normalized correct-model distribution, weighted by the number of models so its scale matches
    the per-entry BCE sum."""
    loss = masked_bce_sum(logit, y, m)
    if OBJECTIVE == "bce_listwise":
        ym = y * m
        tot, cnt = ym.sum(1), m.sum(1)
        keep = (tot > 0) & (tot < cnt)
        if keep.any():
            lg = logit[keep].float().masked_fill(m[keep] == 0, -1e4)
            target = ym[keep] / tot[keep].unsqueeze(1)
            loss = loss + y.shape[1] * -(target * torch.log_softmax(lg, 1)).sum()
    return loss


def train_cell(args, pool, chunks, lengths, tr, te, device):
    from transformers import AutoModel

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    scores = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
    valid = pool["valid"].astype(np.float32)
    labels = pool["labels"]
    Y, V = torch.tensor(scores), torch.tensor(valid)
    M = scores.shape[1]

    inner_tr, inner_va = SSH.stratified_split(labels[tr], 1.0 - args.val_frac,
                                              args.val_seed)
    ti, vi = tr[inner_tr], tr[inner_va]

    lora = args.arm == "lora"
    full = args.arm == "ft"
    dtype = torch.float32 if full else torch.bfloat16
    bb = AutoModel.from_pretrained(args.backbone, torch_dtype=dtype,
                                   attn_implementation="sdpa").to(device)
    pad_id = bb.config.pad_token_id if bb.config.pad_token_id is not None else 0
    head = Head(bb.config.hidden_size, M).to(device)
    timings = {}

    if args.arm == "frozen":
        t0 = time.time()
        allidx = np.concatenate([ti, vi, te])
        E = embed(bb, chunks, lengths, list(allidx), args.token_budget, pad_id, device)
        pos = {int(i): k for k, i in enumerate(allidx)}
        timings["embed_s"] = time.time() - t0
        del bb
        torch.cuda.empty_cache()
        get = lambda ix: E[[pos[int(i)] for i in ix]].to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=args.head_lr, weight_decay=args.wd)
        hist, best, bad, best_pred = [], float("inf"), 0, None
        for ep in range(args.frozen_max_epochs):
            head.train()
            order = np.random.permutation(len(ti))
            for k in range(0, len(ti), 32):
                sl = ti[order[k:k + 32]]
                opt.zero_grad()
                loss = objective_sum(head(get(sl)), Y[sl].to(device), V[sl].to(device)) \
                    / (V[sl].sum() + 1e-8)
                loss.backward()
                opt.step()
            head.eval()
            with torch.no_grad():
                lv = float(objective_sum(head(get(vi)), Y[vi].to(device), V[vi].to(device))
                           / (V[vi].sum() + 1e-8))
                pte = torch.sigmoid(head(get(te))).float().cpu().numpy()
            auc, _ = FH.probe_auc(pte, scores[te], valid[te])
            hist.append({"epoch": ep, "val_masked_bce": lv, "test_probe_auc_diag": auc,
                         **epoch_diagnostics(pte, scores, valid, labels, tr, te, pool["costs"])})
            if lv < best - 1e-5:
                best, bad, best_pred = lv, 0, pte
            else:
                bad += 1
                if bad >= args.frozen_patience:
                    break
        return best_pred, hist, timings

    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bb.config.use_cache = False
    if lora:
        from peft import LoraConfig, get_peft_model
        bb.enable_input_require_grads()
        bb = get_peft_model(bb, LoraConfig(
            r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                            "gate_proj", "up_proj", "down_proj"]))
    bb_params = [p for p in bb.parameters() if p.requires_grad]
    groups = [{"params": head.parameters(), "lr": args.head_lr},
              {"params": bb_params, "lr": args.bb_lr}]
    if full:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(groups, weight_decay=args.wd)
    else:
        opt = torch.optim.AdamW(groups, weight_decay=args.wd)

    steps_per_epoch = math.ceil(len(ti) / args.step_queries)
    total = steps_per_epoch * args.max_epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    def step_on(sl):
        """One optimizer step on queries sl; gradient = mean masked BCE over sl."""
        denom = float(V[sl].sum()) + 1e-8
        single = [i for i in sl if len(chunks[i]) == 1]
        multi = [i for i in sl if len(chunks[i]) > 1]
        loss_tot = 0.0
        for mb in microbatches(single, lengths, args.token_budget):
            ids, msk = pad([chunks[i][0] for i in mb], pad_id, device)
            emb = pooled_sum(bb, ids, msk) / torch.tensor(
                [lengths[i] for i in mb], device=device, dtype=torch.float32).unsqueeze(1)
            loss = objective_sum(head(emb), Y[mb].to(device), V[mb].to(device)) / denom
            loss.backward()
            loss_tot += float(loss)
        for i in multi:
            with torch.no_grad():
                tot = None
                for c in chunks[i]:
                    ids, msk = pad([c], pad_id, device)
                    s = pooled_sum(bb, ids, msk)[0]
                    tot = s if tot is None else tot + s
            emb = (tot / lengths[i]).detach().requires_grad_(True)
            loss = objective_sum(head(emb.unsqueeze(0)), Y[[i]].to(device),
                                  V[[i]].to(device)) / denom
            loss.backward()
            loss_tot += float(loss)
            g = emb.grad / lengths[i]
            for c in chunks[i]:
                ids, msk = pad([c], pad_id, device)
                s = pooled_sum(bb, ids, msk)[0]
                s.backward(g)
        torch.nn.utils.clip_grad_norm_(list(head.parameters()) + bb_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        return loss_tot

    def predict_logits(ix):
        head.eval()
        E = embed(bb, chunks, lengths, list(ix), args.token_budget, pad_id, device)
        with torch.no_grad():
            return head(E.to(device)).float().cpu()

    hist, best, bad, best_pred = [], float("inf"), 0, None
    for ep in range(args.max_epochs):
        t0 = time.time()
        bb.train()
        head.train()
        order = np.random.permutation(len(ti))
        tl = 0.0
        if args.smoke:
            # worst case for memory: the longest single-chunk and the most-chunked queries
            single = sorted([i for i in ti if len(chunks[i]) == 1], key=lambda i: -lengths[i])
            multi = sorted([i for i in ti if len(chunks[i]) > 1], key=lambda i: -lengths[i])
            stress = np.array(single[:4] + multi[:1])
            t1 = time.time()
            tl += step_on(stress)
            print(f"  smoke stress step: lens {[int(lengths[i]) for i in stress]} "
                  f"{time.time()-t1:.1f}s peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                  flush=True)
        n_steps = 0
        for k in range(0, len(ti), args.step_queries):
            t1 = time.time()
            tl += step_on(ti[order[k:k + args.step_queries]])
            n_steps += 1
            if args.smoke:
                print(f"  smoke step {n_steps}: {time.time()-t1:.1f}s "
                      f"peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB", flush=True)
                if n_steps >= 6:
                    break
        t_train = time.time() - t0
        if args.smoke:
            t1 = time.time()
            _ = predict_logits(vi[:256])
            print(f"  smoke predict 256 val queries: {time.time()-t1:.1f}s", flush=True)
            print(f"  steps/epoch {steps_per_epoch}", flush=True)
            return None, hist, timings
        lv = float(objective_sum(predict_logits(vi), Y[vi], V[vi]) / (V[vi].sum() + 1e-8))
        pte = torch.sigmoid(predict_logits(te)).numpy()
        auc, _ = FH.probe_auc(pte, scores[te], valid[te])
        hist.append({"epoch": ep, "train_loss_sum": tl, "val_masked_bce": lv,
                     "test_probe_auc_diag": auc, "train_s": t_train,
                     "epoch_s": time.time() - t0,
                     **epoch_diagnostics(pte, scores, valid, labels, tr, te, pool["costs"])})
        print(f"  ep{ep}: within-task AUC {hist[-1]['test_within_task_auc_diag']} "
              f"resid {hist[-1]['test_resid_diag']}", flush=True)
        print(f"  ep{ep}: val_bce={lv:.4f} test_auc_diag={auc:.4f} "
              f"train {t_train/60:.1f}min total {(time.time()-t0)/60:.1f}min", flush=True)
        if lv < best - 1e-5:
            best, bad, best_pred = lv, 0, pte
        else:
            bad += 1
            if bad >= args.patience and not args.no_early_stop:
                break
        if args.smoke:
            break
    return best_pred, hist, timings


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", required=True)
    p.add_argument("--arm", choices=["frozen", "ft", "lora"], required=True)
    p.add_argument("--pool", choices=["LRB", "RB"], default="LRB", help="RB outputs get an RB_ tag prefix")
    p.add_argument("--split-seed", type=int, required=True, help="42 = committed split")
    p.add_argument("--seed", type=int, default=0, help="init / data-order seed")
    p.add_argument("--val-seed", type=int, default=None, help="default: --seed")
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--bb-lr", type=float, default=5e-6)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-epochs", type=int, default=4)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--frozen-max-epochs", type=int, default=20)
    p.add_argument("--frozen-patience", type=int, default=4)
    p.add_argument("--step-queries", type=int, default=32)
    p.add_argument("--token-budget", type=int, default=16384)
    p.add_argument("--max-chunk", type=int, default=16384)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--objective", choices=["bce", "bce_listwise"], default="bce")
    p.add_argument("--no-early-stop", action="store_true",
                   help="run all epochs (trend diagnostics); selection is still min val BCE")
    p.add_argument("--tag-suffix", default="", help="appended to output names; never reuse a published tag")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    global OBJECTIVE
    OBJECTIVE = args.objective
    if args.val_seed is None:
        args.val_seed = args.seed
    device = "cuda"

    from transformers import AutoTokenizer
    pool = SSH.load_pool(args.pool)
    d = ROUTING / SSH.POOLS[args.pool]["split_dir"]
    rows = _load_jsonl(d / "train.jsonl") + _load_jsonl(d / "test.jsonl")
    queries = [r["query"] for r in rows]
    assert len(queries) == len(pool["labels"])
    tok = AutoTokenizer.from_pretrained(args.backbone)
    chunks, lengths, tokinfo = tokenize(queries, tok, args.max_chunk)
    print(json.dumps(tokinfo), flush=True)

    n = len(queries)
    if args.split_seed == 42:
        tr, te = np.arange(pool["n_train"]), np.arange(pool["n_train"], n)
    else:
        tr, te = SSH.stratified_split(pool["labels"], args.train_fraction, args.split_seed)

    t0 = time.time()
    pred, hist, timings = train_cell(args, pool, chunks, lengths, tr, te, device)
    if args.smoke:
        print("SMOKE OK", flush=True)
        return
    scores = np.nan_to_num(pool["scores"], nan=0.0)
    rows_h = MH.decompose(scores[tr], pool["labels"][tr], scores[te], pool["labels"][te],
                          pred, pool["costs"], hull=True)
    summary = MH.stats(rows_h)
    auc, n_auc = FH.probe_auc(pred, scores[te], pool["valid"][te])
    short = {"Qwen/Qwen2.5-1.5B": "q1.5b", "Qwen/Qwen2.5-7B": "q7b", "Qwen/Qwen2.5-14B": "q14b"}.get(args.backbone, args.backbone.split("/")[-1])
    tag = ("" if args.pool == "LRB" else f"{args.pool}_") + (f"{short}_{args.arm}_split_{args.split_seed}_seed_{args.seed}"
           + (f"_lr{args.bb_lr:g}_r{args.lora_r}" if args.arm == "lora" else "")
           + ("" if args.objective == "bce" else f"_{args.objective}")
           + (f"_trend{args.max_epochs}" if args.no_early_stop else "")
           + args.tag_suffix)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / f"{tag}.json").exists():
        raise SystemExit(f"refusing to overwrite {out_dir / tag}.json")
    np.savez_compressed(out_dir / f"{tag}.npz", test_indices=te,
                        predictions=pred.astype(np.float32),
                        model_names=np.asarray(pool["models"]), model_costs=pool["costs"])
    sel = int(np.argmin([h["val_masked_bce"] for h in hist]))
    cell = {
        "arm": args.arm, "split_seed": args.split_seed, "head_seed": args.seed,
        "backbone": args.backbone, "config": vars(args), "tokenization": tokinfo,
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "retained": summary is not None, "n_retained_hull_rows": len(rows_h),
        "summary": summary, "budget_rows": rows_h,
        "probe_auc": auc, "n_models_in_auc": n_auc,
        "macro_lambda0": FH.macro_at_lambda0(pred, scores[te], pool["labels"][te]),
        "fit": {"selected_epoch": sel, "epochs_run": len(hist), "history": hist,
                "selection": "min val masked BCE on a stratified carve-out of train",
                "timings": timings},
        "wall_s": time.time() - t0,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__,
                        "transformers": __import__("transformers").__version__,
                        "gpu": torch.cuda.get_device_name(0)},
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(cell, indent=1, default=float))
    st = summary
    print(f"[{tag}] resid {st['resid']:+.3f}pp gain {st['gain']:+.2f} room {st['room']:.2f} "
          f"auc {auc:.4f} macro0 {cell['macro_lambda0']:.2f} wall {cell['wall_s']/60:.1f}min"
          if st else f"[{tag}] no retained hull row", flush=True)


if __name__ == "__main__":
    main()
