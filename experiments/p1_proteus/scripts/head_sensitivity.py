#!/usr/bin/env python3
"""Stage-1 (performance head) sensitivity for the PROTEUS reproduction on RB_PAPER.

PROTEUS does not specify how its DeBERTa performance head is trained. This script varies the
unreported choices and reports, per variant, how good the head is as a router and the best any
PROTEUS policy could do with it:
  * argmax-p routing accuracy (query average) on validation and test;
  * head + cost sweep, best accuracy at <= $0.40/1K (PROTEUS reports 90.1% at $0.33/1K);
  * within-task AUC (mean over (task, model) cells) and pooled AUC;
  * reachable-set bound: per query, the best true outcome among models that some mu in [0, 1]
    selects under Eq. 2 with b = per-model training accuracy and gamma = 3 (raw and min-max costs).
No policy is trained. Run on EC2 (GPU).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import proteus_aligned as pa  # noqa: E402


def within_task_auc(pred, scores, labels, min_n=30, min_class=5):
    from sklearn.metrics import roc_auc_score
    aucs = []
    for task in np.unique(labels):
        rows = labels == task
        for m in range(pred.shape[1]):
            y = (scores[rows, m] >= 0.999).astype(int)
            if rows.sum() < min_n or y.sum() < min_class or (1 - y).sum() < min_class:
                continue
            aucs.append(roc_auc_score(y, pred[rows, m]))
    return (float(np.mean(aucs)) if aucs else None), len(aucs)


def pooled_auc(pred, scores):
    from sklearn.metrics import roc_auc_score
    out = []
    for m in range(pred.shape[1]):
        y = (scores[:, m] >= 0.999).astype(int)
        if 0 < y.sum() < len(y):
            out.append(roc_auc_score(y, pred[:, m]))
    return float(np.mean(out))


def routing_metrics(P, Y, costs, b, labels):
    r = np.arange(len(P))
    pick = P.argmax(1)
    res = {"argmax_p_micro": float(Y[r, pick].mean() * 100), "argmax_p_cost_per_1k": float(costs[pick].mean() * 1000)}
    pts = []
    for lam in np.concatenate([[0.0], np.geomspace(1, 3000, 60)]):
        pk = (P - lam * costs).argmax(1)
        pts.append((float(costs[pk].mean() * 1000), float(Y[r, pk].mean() * 100)))
    under = [p for p in pts if p[0] <= 0.40]
    res["sweep_best_micro_at_le_0.40_per_1k"] = max(under, key=lambda x: x[1]) if under else None
    res["sweep_max_micro"] = max(pts, key=lambda x: x[1])
    for name, c in (("raw", costs), ("minmax", (costs - costs.min()) / (costs.max() - costs.min()))):
        reach = np.zeros_like(P, dtype=bool)
        for mu in np.linspace(0, 1, 401):
            s = P + mu * b[None, :] - max(1 - mu, 1e-7) ** 3.0 * c[None, :]
            reach[r, s.argmax(1)] = True
        res[f"reachable_bound_micro_{name}"] = float(np.where(reach, Y, -1).max(1).mean() * 100)
        res[f"reachable_models_per_query_{name}"] = float(reach.sum(1).mean())
    res["within_task_auc"], res["n_within_cells"] = within_task_auc(P, Y, labels)
    res["pooled_auc"] = pooled_auc(P, Y)
    res["query_oracle_micro"] = float(Y.max(1).mean() * 100)
    res["best_single_micro"] = float(Y.mean(0).max() * 100)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--encoder", default="microsoft/deberta-v3-small")
    ap.add_argument("--truncate", action="store_true", help="keep only the first 512-token chunk (labeled variant)")
    ap.add_argument("--pooling", choices=("mean", "cls"), default="mean")
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--patience", type=int, default=1)
    ap.add_argument("--split-seed", type=int, default=1001)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    old = pa.legacy_module()
    old.ENC = args.encoder
    data = pa.load_data(argparse.Namespace(pool="RB_PAPER", protocol="paper", split_seed=args.split_seed,
                                           seed=args.seed, sprout_prompts=Path("x")), old)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.encoder)
    chunks, n_tok, tokinfo = old.tokenize(data["texts"], tok)
    if args.truncate:
        chunks = [c[:1] for c in chunks]
        n_tok = np.array([len(c[0]) for c in chunks])
        tokinfo["truncation"] = "first 512-token chunk only (labeled sensitivity variant)"
    enc = old.Encoder(len(data["models"])).float().cuda()
    if args.pooling == "cls":
        def pooled(chunks_of, n_tok_of, pad_id, device, self=enc):
            firsts = [cs[0] for cs in chunks_of]
            L = max(len(c) for c in firsts)
            ids = torch.full((len(firsts), L), pad_id, dtype=torch.long)
            msk = torch.zeros((len(firsts), L), dtype=torch.long)
            for i, c in enumerate(firsts):
                ids[i, :len(c)] = torch.tensor(c)
                msk[i, :len(c)] = 1
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hs = self.bb(input_ids=ids.to(device), attention_mask=msk.to(device)).last_hidden_state
            return hs[:, 0].float()
        enc.pooled = pooled
    Y, V = torch.tensor(data["scores"]), torch.tensor(data["valid"])
    ti, vi, te = data["train"], data["val"], data["test"]
    opt = torch.optim.AdamW([{"params": enc.bb.parameters(), "lr": args.enc_lr},
                             {"params": list(enc.proj.parameters()) + list(enc.perf.parameters()), "lr": args.lr}],
                            weight_decay=0.01)
    hist, best, best_state, bad = [], float("inf"), None, 0
    t0 = time.time()
    for ep in range(args.epochs):
        enc.train()
        order = np.random.permutation(len(ti))
        for k in range(0, len(ti), 32):
            sl = ti[order[k:k + 32]]
            denom = float(V[sl].sum()) + 1e-8
            opt.zero_grad()
            for mb in old.chunk_microbatches(sl, chunks):
                _, logit = enc([chunks[i] for i in mb], [n_tok[i] for i in mb], tok.pad_token_id, "cuda")
                loss = (nn.functional.binary_cross_entropy_with_logits(logit, Y[mb].cuda(), reduction="none")
                        * V[mb].cuda()).sum() / denom
                loss.backward()
            torch.nn.utils.clip_grad_norm_(enc.parameters(), 1.0)
            opt.step()
        lv = float(old.masked_bce(old.infer(enc, chunks, n_tok, vi, "cuda", tok.pad_token_id)[1], Y[vi], V[vi]))
        hist.append({"epoch": ep, "val_bce": lv})
        print(f"[{args.name}] ep{ep} val_bce={lv:.4f} {(time.time()-t0)/60:.1f}min", flush=True)
        if lv < best - 1e-5:
            best, bad = lv, 0
            best_state = {k: v.detach().clone().cpu() for k, v in enc.state_dict().items()}
        else:
            bad += 1
            if bad >= args.patience:
                break
    enc.load_state_dict(best_state)
    _, logits = old.infer(enc, chunks, n_tok, np.arange(len(Y)), "cuda", tok.pad_token_id)
    P = logits.sigmoid().numpy()
    S, costs, labels = data["scores"], np.asarray(data["costs"], float), np.asarray(data["labels"])
    b = S[ti].mean(0)
    out = {"name": args.name, "args": {k: str(v) for k, v in vars(args).items()}, "tokenization": tokinfo,
           "stage1": hist, "selected_val_bce": best,
           "validation": routing_metrics(P[vi], S[vi], costs, b, labels[vi]),
           "test": routing_metrics(P[te], S[te], costs, b, labels[te]),
           "reference": {"paper_RB_accuracy": 90.1, "paper_RB_cost_per_1k": 0.33, "paper_RB_oracle": 91.4},
           "environment": {"torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "platform": platform.platform()},
           "wall_s": time.time() - t0}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    path = args.out_dir / f"head_{args.name}.json"
    if path.exists():
        raise SystemExit(f"refusing to overwrite {path}")
    path.write_text(json.dumps(out, indent=1, default=float))
    t = out["test"]
    print(f"[{args.name}] TEST argmax-p {t['argmax_p_micro']:.1f}% | <=$0.40/1K {t['sweep_best_micro_at_le_0.40_per_1k']} | "
          f"bound raw {t['reachable_bound_micro_raw']:.1f} minmax {t['reachable_bound_micro_minmax']:.1f} | "
          f"within AUC {t['within_task_auc']}", flush=True)


if __name__ == "__main__":
    main()
