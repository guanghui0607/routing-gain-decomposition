#!/usr/bin/env python3
"""Query x model-descriptor cross-encoder on the LRB matched-budget hull (a reviewer).

Each (query, model) pair is encoded jointly: the input is a short text descriptor of the model
followed by the query, so every query token can attend to the model it is being scored for. A
LoRA-adapted decoder backbone is mean-pooled over the pair and a small head maps it to one
correctness logit. One process = one split x seed; the output record matches ft_scale.py so the
same merge and decomposition apply.

Data, splits, chunking and evaluation are ft_scale.py's: LRB, stratified 70/30 redraws (42 =
committed split), a stratified validation carve-out of train for epoch selection, no truncation.
A query longer than --max-chunk tokens is split; every chunk gets the descriptor prefix and the
pair embedding is the token-weighted mean over chunks. Gradients through chunked pairs are exact
(two passes, as in ft_scale.py).

The descriptor holds only pre-generation facts: the model's name and its price rank and $/query
in the pool. It carries no outcome information.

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

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ft_scale", HERE / "ft_scale.py")
FS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FS)
FH, SSH, MH = FS.FH, FS.SSH, FS.MH


class PairHead(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden, 256), nn.GELU(), nn.Dropout(0.1),
                                 nn.Linear(256, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


def descriptors(models, costs):
    rank = {j: r + 1 for r, j in enumerate(np.argsort(costs))}
    return [f"Model: {m}. Price rank {rank[j]} of {len(models)} "
            f"(${costs[j]*1000:.3f} per 1K queries). Query:\n" for j, m in enumerate(models)]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--backbone", default="Qwen/Qwen2.5-1.5B")
    p.add_argument("--split-seed", type=int, required=True, help="42 = committed split")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-seed", type=int, default=None)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--bb-lr", type=float, default=1e-4)
    p.add_argument("--head-lr", type=float, default=1e-3)
    p.add_argument("--wd", type=float, default=1e-2)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--max-epochs", type=int, default=2)
    p.add_argument("--patience", type=int, default=1)
    p.add_argument("--step-queries", type=int, default=8, help="queries per step (x n_models pairs)")
    p.add_argument("--token-budget", type=int, default=16384)
    p.add_argument("--max-chunk", type=int, default=8192)
    p.add_argument("--train-fraction", type=float, default=0.7)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--out-dir", required=True)
    args = p.parse_args()
    if args.val_seed is None:
        args.val_seed = args.seed
    device = "cuda"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    from transformers import AutoModel, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    pool = SSH.load_pool("LRB")
    d = FS.ROUTING / SSH.POOLS["LRB"]["split_dir"]
    rows = FS._load_jsonl(d / "train.jsonl") + FS._load_jsonl(d / "test.jsonl")
    queries = [r["query"] for r in rows]
    assert len(queries) == len(pool["labels"])
    tok = AutoTokenizer.from_pretrained(args.backbone)
    models, costs = list(pool["models"]), np.asarray(pool["costs"], float)
    M = len(models)
    desc = [tok(s, add_special_tokens=False)["input_ids"] for s in descriptors(models, costs)]
    dmax = max(len(x) for x in desc)
    # chunk the query so that descriptor + chunk fits max_chunk
    chunks, lengths, tokinfo = FS.tokenize(queries, tok, args.max_chunk - dmax)
    tokinfo["descriptor_tokens_max"] = dmax
    print(json.dumps(tokinfo), flush=True)

    n = len(queries)
    if args.split_seed == 42:
        tr, te = np.arange(pool["n_train"]), np.arange(pool["n_train"], n)
    else:
        tr, te = SSH.stratified_split(pool["labels"], args.train_fraction, args.split_seed)
    scores = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
    valid = pool["valid"].astype(np.float32)
    Y, V = torch.tensor(scores), torch.tensor(valid)
    a, b = SSH.stratified_split(pool["labels"][tr], 1.0 - args.val_frac, args.val_seed)
    ti, vi = tr[a], tr[b]

    bb = AutoModel.from_pretrained(args.backbone, torch_dtype=torch.bfloat16,
                                   attn_implementation="sdpa").to(device)
    pad_id = bb.config.pad_token_id if bb.config.pad_token_id is not None else 0
    bb.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    bb.config.use_cache = False
    bb.enable_input_require_grads()
    bb = get_peft_model(bb, LoraConfig(
        r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05, bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    head = PairHead(bb.config.hidden_size).to(device)
    bb_params = [q for q in bb.parameters() if q.requires_grad]
    opt = torch.optim.AdamW([{"params": head.parameters(), "lr": args.head_lr},
                             {"params": bb_params, "lr": args.bb_lr}], weight_decay=args.wd)
    steps_per_epoch = math.ceil(len(ti) / args.step_queries)
    total = steps_per_epoch * args.max_epochs
    warm = max(1, int(0.1 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: s / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))

    def pair_seqs(i, j):
        return [desc[j] + c for c in chunks[i]]

    def pair_len(i, j):
        return lengths[i] + len(desc[j]) * len(chunks[i])

    def step_on(sl):
        pairs = [(int(i), j) for i in sl for j in range(M) if V[i, j] > 0]
        denom = float(len(pairs)) + 1e-8
        single = [(i, j) for i, j in pairs if len(chunks[i]) == 1]
        multi = [(i, j) for i, j in pairs if len(chunks[i]) > 1]
        loss_tot = 0.0
        for mb in FS.microbatches(list(range(len(single))), [pair_len(*x) for x in single],
                                  args.token_budget):
            ids, msk = FS.pad([pair_seqs(*single[k])[0] for k in mb], pad_id, device)
            emb = FS.pooled_sum(bb, ids, msk) / msk.sum(1, keepdim=True).float()
            y = torch.tensor([scores[single[k]] for k in mb], device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(head(emb), y, reduction="sum") / denom
            loss.backward()
            loss_tot += float(loss)
        for i, j in multi:
            seqs = pair_seqs(i, j)
            with torch.no_grad():
                tot = None
                for s in seqs:
                    ids, msk = FS.pad([s], pad_id, device)
                    e = FS.pooled_sum(bb, ids, msk)[0]
                    tot = e if tot is None else tot + e
            L = float(pair_len(i, j))
            emb = (tot / L).detach().requires_grad_(True)
            y = torch.tensor([scores[i, j]], device=device)
            loss = nn.functional.binary_cross_entropy_with_logits(
                head(emb.unsqueeze(0)), y, reduction="sum") / denom
            loss.backward()
            loss_tot += float(loss)
            g = emb.grad / L
            for s in seqs:
                ids, msk = FS.pad([s], pad_id, device)
                FS.pooled_sum(bb, ids, msk)[0].backward(g)
        torch.nn.utils.clip_grad_norm_(list(head.parameters()) + bb_params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        return loss_tot

    @torch.no_grad()
    def predict(ix):
        bb.eval()
        head.eval()
        out = torch.zeros((len(ix), M))
        pos = {int(i): k for k, i in enumerate(ix)}
        pairs = [(int(i), j) for i in ix for j in range(M)]
        single = [x for x in pairs if len(chunks[x[0]]) == 1]
        for mb in FS.microbatches(list(range(len(single))), [pair_len(*x) for x in single],
                                  args.token_budget):
            ids, msk = FS.pad([pair_seqs(*single[k])[0] for k in mb], pad_id, device)
            lg = head(FS.pooled_sum(bb, ids, msk) / msk.sum(1, keepdim=True).float()).float().cpu()
            for k, v in zip(mb, lg):
                i, j = single[k]
                out[pos[i], j] = v
        for i, j in [x for x in pairs if len(chunks[x[0]]) > 1]:
            tot = None
            for s in pair_seqs(i, j):
                ids, msk = FS.pad([s], pad_id, device)
                e = FS.pooled_sum(bb, ids, msk)[0]
                tot = e if tot is None else tot + e
            out[pos[i], j] = head((tot / pair_len(i, j)).unsqueeze(0)).float().cpu()[0]
        return out

    t0 = time.time()
    hist, best, bad, best_pred = [], float("inf"), 0, None
    for ep in range(args.max_epochs):
        te0 = time.time()
        bb.train()
        head.train()
        order = np.random.permutation(len(ti))
        tl = 0.0
        for k in range(0, len(ti), args.step_queries):
            tl += step_on(ti[order[k:k + args.step_queries]])
            if args.smoke and k >= 3 * args.step_queries:
                print(f"  smoke: 4 steps ok, peak {torch.cuda.max_memory_allocated()/2**30:.1f}GiB",
                      flush=True)
                break
        if args.smoke:
            _ = predict(vi[:16])
            print("SMOKE OK", flush=True)
            return
        lv = float(FS.masked_bce_sum(predict(vi), Y[vi], V[vi]) / (V[vi].sum() + 1e-8))
        pte = torch.sigmoid(predict(te)).numpy()
        auc, _ = FH.probe_auc(pte, scores[te], valid[te])
        hist.append({"epoch": ep, "train_loss_sum": tl, "val_masked_bce": lv,
                     "test_probe_auc_diag": auc, "epoch_s": time.time() - te0})
        print(f"  ep{ep}: val_bce={lv:.4f} test_auc_diag={auc:.4f} "
              f"epoch {(time.time()-te0)/60:.1f}min", flush=True)
        if lv < best - 1e-5:
            best, bad, best_pred = lv, 0, pte
        else:
            bad += 1
            if bad >= args.patience:
                break

    pred = best_pred
    rows_h = MH.decompose(scores[tr], pool["labels"][tr], scores[te], pool["labels"][te],
                          pred, pool["costs"], hull=True)
    summary = MH.stats(rows_h)
    auc, n_auc = FH.probe_auc(pred, scores[te], pool["valid"][te])
    short = {"Qwen/Qwen2.5-1.5B": "q1.5b", "Qwen/Qwen2.5-0.5B": "q0.5b"}.get(
        args.backbone, args.backbone.split("/")[-1])
    tag = f"{short}_xenc_split_{args.split_seed}_seed_{args.seed}_lr{args.bb_lr:g}_r{args.lora_r}"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{tag}.npz", test_indices=te, predictions=pred.astype(np.float32),
                        model_names=np.asarray(models), model_costs=costs)
    sel = int(np.argmin([h["val_masked_bce"] for h in hist]))
    cell = {
        "arm": "xenc", "split_seed": args.split_seed, "head_seed": args.seed,
        "backbone": args.backbone, "config": vars(args), "tokenization": tokinfo,
        "descriptor_example": descriptors(models, costs)[0],
        "n_train": int(len(tr)), "n_test": int(len(te)),
        "retained": summary is not None, "n_retained_hull_rows": len(rows_h),
        "summary": summary, "budget_rows": rows_h,
        "probe_auc": auc, "n_models_in_auc": n_auc,
        "macro_lambda0": FH.macro_at_lambda0(pred, scores[te], pool["labels"][te]),
        "fit": {"selected_epoch": sel, "epochs_run": len(hist), "history": hist,
                "selection": "min val masked BCE on a stratified carve-out of train"},
        "wall_s": time.time() - t0,
        "environment": {"python": sys.version.split()[0], "platform": platform.platform(),
                        "torch": torch.__version__,
                        "transformers": __import__("transformers").__version__,
                        "gpu": torch.cuda.get_device_name(0)},
    }
    (out_dir / f"{tag}.json").write_text(json.dumps(cell, indent=1, default=float))
    st = summary
    print(f"[{tag}] resid {st['resid']:+.3f}pp gain {st['gain']:+.2f} room {st['room']:.2f} "
          f"auc {auc:.4f} wall {cell['wall_s']/60:.1f}min" if st else f"[{tag}] no retained hull row",
          flush=True)


if __name__ == "__main__":
    main()
