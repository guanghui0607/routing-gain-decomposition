#!/usr/bin/env python3
"""Post-review experiment (R2-W3 / R1-Q7 / panel-W3): hyperparameter sweep for
END-TO-END full fine-tuning of Qwen2.5-1.5B on the routing objective.

Reviewers claim Table 3's FT-below-frozen result (65.7 vs 67.5-67.8 test macro)
could be UNDER-TUNING (LR sensitivity) rather than a recoverability ceiling.
This script documents an LR x weight-decay grid with warmup + validation-
selected early stopping (val carved out of TRAIN by dataset; test never used
for selection).

Grid (Qwen/Qwen2.5-1.5B, full FT, bf16 autocast, head lr fixed 1e-3):
  backbone LR   in {5e-6, 1e-5, 2e-5, 5e-5}
  weight decay  in {0.0, 1e-4, 1e-2}
  epochs        up to 10, linear warmup 10%, early stop on VAL macro (patience 3)
1 seed per cell; +2 extra seeds for the val-selected winner.
Also runs the FROZEN-probe baseline (same backbone, frozen, head-only) with
the same protocol for a like-for-like comparison, and (optionally) a MiniLM
full-FT sanity anchor.

Metrics per config: val macro (selection), test macro (AvgAcc, same macro rule
as pareto_macro._score at lambda=0), per-model probe-AUC on test.
Results saved incrementally to JSON.

Usage (GPU):
  python finetune_hparam_sweep.py --out sweep_results.json            # full grid
  python finetune_hparam_sweep.py --priority-only                     # wd=1e-4 LR row first
"""
import sys, json, time, argparse, os, math
from pathlib import Path
import numpy as np
import torch, torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import roc_auc_score

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import _score_tables, _load_jsonl

TRAIN = "baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
TEST  = "baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
BCE   = "router_data/supervised_pca96_seed42.p_te.npz"
MAXLEN = 128
HEAD_LR = 1e-3
VAL_FRAC = 0.15          # per-dataset carve-out from TRAIN
PATIENCE = 3
MAX_EPOCHS = 10
WARMUP_FRAC = 0.10

QWEN   = "Qwen/Qwen2.5-1.5B"
MINILM = "sentence-transformers/all-MiniLM-L6-v2"

GRID_LRS = [5e-6, 1e-5, 2e-5, 5e-5]
GRID_WDS = [0.0, 1e-4, 1e-2]
PRIORITY_WD = 1e-4       # timebox: run this LR row first


# ---------------------------------------------------------------- model
class Router(nn.Module):
    def __init__(self, model_name, M, frozen, grad_ckpt=True, dtype=torch.float32):
        super().__init__()
        self.bb = AutoModel.from_pretrained(model_name, torch_dtype=dtype)
        if frozen:
            for p in self.bb.parameters():
                p.requires_grad = False
        elif grad_ckpt and hasattr(self.bb, "gradient_checkpointing_enable"):
            try:
                self.bb.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False})
            except TypeError:
                self.bb.gradient_checkpointing_enable()
            except Exception:
                pass
        if hasattr(self.bb, "config"):
            try:
                self.bb.config.use_cache = False
            except Exception:
                pass
        self.head = nn.Linear(self.bb.config.hidden_size, M)
        self.frozen = frozen

    def meanpool(self, hs, mask):
        m = mask.unsqueeze(-1).float()
        return (hs * m).sum(1) / m.sum(1).clamp(min=1)

    def forward(self, ids, mask):
        # grad only if outer context allows it AND backbone is trainable
        # (do NOT use torch.enable_grad() here: it would override the
        # @torch.no_grad() in predict() and OOM at eval time)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not self.frozen):
            hs = self.bb(input_ids=ids, attention_mask=mask).last_hidden_state
        emb = self.meanpool(hs.float(), mask)
        return self.head(emb)


# ---------------------------------------------------------------- metrics
def probe_auc(probs, y_mat):
    """Macro-averaged per-model AUC predicting fractional-correctness>=0.999."""
    aucs = []
    for m in range(y_mat.shape[1]):
        y = y_mat[:, m]
        ok = ~np.isnan(y)
        b = (y[ok] >= 0.999).astype(int)
        if ok.sum() < 50 or b.min() == b.max():
            continue
        aucs.append(roc_auc_score(b, probs[ok, m]))
    return float(np.mean(aucs)), len(aucs)


def macro_from_probs(probs, y_score, datasets):
    """Same rule as pareto_macro._score at lambda=0: argmax over measured
    entries, fractional score, unweighted mean of per-dataset means."""
    valid = ~np.isnan(y_score)
    s = np.where(valid, probs, -np.inf)
    pick = s.argmax(axis=1)
    per_ds_sum, per_ds_n = {}, {}
    for i in range(y_score.shape[0]):
        j = int(pick[i])
        sc = float(y_score[i, j]) if valid[i, j] else 0.0
        d = datasets[i]
        per_ds_sum[d] = per_ds_sum.get(d, 0.0) + sc
        per_ds_n[d] = per_ds_n.get(d, 0) + 1
    return sum(per_ds_sum[d] / per_ds_n[d] for d in per_ds_n) / len(per_ds_n)


# ---------------------------------------------------------------- data
def make_val_split(datasets_tr, val_frac, seed):
    """Per-dataset carve-out from TRAIN. Returns boolean mask (True = val)."""
    rng = np.random.RandomState(seed)
    ds_arr = np.asarray(datasets_tr)
    val_mask = np.zeros(len(ds_arr), dtype=bool)
    for d in np.unique(ds_arr):
        idx = np.where(ds_arr == d)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(val_frac * len(idx))))
        val_mask[idx[:n_val]] = True
    return val_mask


def tokenize(tok, queries):
    enc = tok(queries, padding="max_length", truncation=True,
              max_length=MAXLEN, return_tensors="pt")
    return enc["input_ids"], enc["attention_mask"]


@torch.no_grad()
def predict(net, ids, msk, dev, bs=64, bf16=True):
    net.eval()
    outs = []
    for i in range(0, ids.shape[0], bs):
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16 and dev == "cuda"):
            o = net(ids[i:i+bs].to(dev), msk[i:i+bs].to(dev))
        outs.append(torch.sigmoid(o.float()).cpu())
    return torch.cat(outs).numpy()


# ---------------------------------------------------------------- training
def make_optimizer(net, frozen, bb_lr, wd, optim="adamw8bit"):
    """8-bit AdamW (bitsandbytes) keeps fp32 master weights while fitting a
    1.5B full-FT run in 24GB; falls back to torch AdamW if bnb unavailable."""
    params = [{"params": net.head.parameters(), "lr": HEAD_LR}]
    if not frozen:
        params.append({"params": net.bb.parameters(), "lr": bb_lr})
    if optim == "adamw8bit" and not frozen:
        try:
            import bitsandbytes as bnb
            return bnb.optim.AdamW8bit(params, weight_decay=wd), "adamw8bit"
        except Exception as e:
            print(f"  [warn] bitsandbytes unavailable ({e}); torch AdamW", flush=True)
    return torch.optim.AdamW(params, weight_decay=wd), "adamw"


def run_config(model_name, frozen, bb_lr, wd, seed, D, dev,
               batch_size=16, accum=2, bf16=True, max_epochs=MAX_EPOCHS,
               tag="", optim="adamw8bit", model_dtype=torch.float32):
    """Train one config; early-stop on VAL macro; return metrics dict.
    Test metrics are recorded every epoch but SELECTED by val macro only."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    M = D["ytr"].shape[1]
    net = Router(model_name, M, frozen, dtype=model_dtype).to(dev)

    Ytr = torch.tensor(np.nan_to_num(D["ytr"], nan=0.0), dtype=torch.float32)
    Mtr = torch.tensor(~np.isnan(D["ytr"]), dtype=torch.float32)
    ds = TensorDataset(D["ids_tr"], D["msk_tr"], Ytr, Mtr)
    g = torch.Generator().manual_seed(seed)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g, drop_last=False)

    opt, optim_used = make_optimizer(net, frozen, bb_lr, wd, optim)

    steps_per_epoch = math.ceil(len(dl) / accum)
    total_steps = steps_per_epoch * max_epochs
    warmup_steps = max(1, int(WARMUP_FRAC * total_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return step / warmup_steps
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    hist = []
    best_val, best_ep, bad = -1.0, -1, 0
    gstep = 0
    for ep in range(max_epochs):
        net.train(); t0 = time.time()
        opt.zero_grad()
        for bi, (ids, msk, y, mk) in enumerate(dl):
            ids, msk, y, mk = ids.to(dev), msk.to(dev), y.to(dev), mk.to(dev)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=bf16 and dev == "cuda"):
                logit = net(ids, msk)
            loss = (nn.functional.binary_cross_entropy_with_logits(
                logit.float(), y, reduction="none") * mk).sum() / mk.sum().clamp(min=1)
            (loss / accum).backward()
            if (bi + 1) % accum == 0 or bi == len(dl) - 1:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in net.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(); gstep += 1

        p_val = predict(net, D["ids_val"], D["msk_val"], dev, bf16=bf16)
        p_te  = predict(net, D["ids_te"],  D["msk_te"],  dev, bf16=bf16)
        val_macro = macro_from_probs(p_val, D["yval"], D["ds_val"])
        te_macro  = macro_from_probs(p_te,  D["yte"],  D["ds_te"])
        te_auc, n_auc = probe_auc(p_te, D["yte"])
        hist.append({"epoch": ep, "val_macro": val_macro,
                     "test_macro": te_macro, "test_probe_auc": te_auc})
        print(f"  [{tag}] ep{ep} val_macro={val_macro:.4f} "
              f"test_macro={te_macro:.4f} auc={te_auc:.4f} "
              f"({time.time()-t0:.0f}s)", flush=True)
        if val_macro > best_val + 1e-6:
            best_val, best_ep, bad = val_macro, ep, 0
        else:
            bad += 1
            if bad >= PATIENCE:
                print(f"  [{tag}] early stop at ep{ep} (best ep{best_ep})", flush=True)
                break

    sel = hist[best_ep]
    res = {
        "model": model_name, "frozen": frozen, "bb_lr": bb_lr, "wd": wd,
        "seed": seed, "optim": optim_used, "selected_epoch": best_ep,
        "val_macro": sel["val_macro"],
        "test_macro": sel["test_macro"],
        "test_probe_auc": sel["test_probe_auc"],
        "n_auc_models": n_auc,
        "history": hist,
    }
    del net
    if dev == "cuda":
        torch.cuda.empty_cache()
    return res


# ---------------------------------------------------------------- main
def load_data(tok_name):
    train = _load_jsonl(_HERE / TRAIN)
    test = _load_jsonl(_HERE / TEST)
    z = np.load(_HERE / BCE, allow_pickle=True)
    models = [str(m) for m in z["models"]]
    tr_score, _, ds_tr = _score_tables(train, models)
    te_score, _, ds_te = _score_tables(test, models)
    tr_q = [r["query"] for r in train]
    te_q = [r["query"] for r in test]

    # fixed val split (seed 0) so all grid cells select on the same val set
    val_mask = make_val_split(ds_tr, VAL_FRAC, seed=0)
    tr_idx = np.where(~val_mask)[0]
    val_idx = np.where(val_mask)[0]

    tok = AutoTokenizer.from_pretrained(tok_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    ids_all, msk_all = tokenize(tok, tr_q)
    ids_te, msk_te = tokenize(tok, te_q)

    D = {
        "ids_tr": ids_all[tr_idx], "msk_tr": msk_all[tr_idx],
        "ytr": tr_score[tr_idx],
        "ids_val": ids_all[val_idx], "msk_val": msk_all[val_idx],
        "yval": tr_score[val_idx],
        "ds_val": [ds_tr[i] for i in val_idx],
        "ids_te": ids_te, "msk_te": msk_te, "yte": te_score,
        "ds_te": ds_te,
        "models": models,
    }
    print(f"data: fit={len(tr_idx)} val={len(val_idx)} test={len(te_q)} "
          f"models={len(models)} maxlen={MAXLEN}", flush=True)
    return D


def save(results, out):
    tmp = str(out) + ".tmp"
    with open(tmp, "w") as f:
        json.dump(results, f, indent=2)
    os.replace(tmp, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="ft_hparam_sweep_results.json")
    ap.add_argument("--model", default=QWEN)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--priority-only", action="store_true",
                    help="only the wd=1e-4 LR row (timebox fallback)")
    ap.add_argument("--skip-frozen", action="store_true")
    ap.add_argument("--minilm-anchor", action="store_true",
                    help="also run MiniLM full-FT sanity anchor")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    assert dev == "cuda", "GPU required (HARD RULE: this runs on EC2 GPU)"
    print(f"device={dev} gpu={torch.cuda.get_device_name(0)}", flush=True)
    # bf16 backbone weights for full-FT: required to fit 1.5B + grads +
    # 8-bit AdamW states in 24GB. Head stays fp32; loss/eval in fp32.
    ft_dtype = torch.bfloat16

    D = load_data(args.model)
    out = Path(args.out)
    results = {"meta": {
        "model": args.model, "grid_lrs": GRID_LRS, "grid_wds": GRID_WDS,
        "head_lr": HEAD_LR, "max_epochs": MAX_EPOCHS, "patience": PATIENCE,
        "warmup_frac": WARMUP_FRAC, "val_frac": VAL_FRAC, "maxlen": MAXLEN,
        "batch_size": args.batch_size, "accum": args.accum,
        "val_split_seed": 0, "n_models": len(D["models"]),
    }, "frozen_baseline": None, "grid": [], "best_extra_seeds": [],
       "minilm_anchor": []}

    # --- frozen-probe baseline (same backbone, frozen), for direct comparison
    if not args.skip_frozen:
        print("\n=== FROZEN baseline (head-only) ===", flush=True)
        r = run_config(args.model, True, 0.0, 1e-4, seed=0, D=D, dev=dev,
                       batch_size=args.batch_size, accum=args.accum,
                       tag="frozen", model_dtype=ft_dtype)
        results["frozen_baseline"] = r
        save(results, out)

    # --- grid: priority row (wd=1e-4) first, then the rest
    cells = [(lr, PRIORITY_WD) for lr in GRID_LRS]
    if not args.priority_only:
        cells += [(lr, wd) for wd in GRID_WDS if wd != PRIORITY_WD
                  for lr in GRID_LRS]

    for lr, wd in cells:
        tag = f"FT lr={lr:g} wd={wd:g} s0"
        print(f"\n=== {tag} ===", flush=True)
        r = run_config(args.model, False, lr, wd, seed=0, D=D, dev=dev,
                       batch_size=args.batch_size, accum=args.accum, tag=tag,
                       model_dtype=ft_dtype)
        results["grid"].append(r)
        save(results, out)

    # --- best config by VAL macro -> 2 extra seeds
    if results["grid"]:
        best = max(results["grid"], key=lambda r: r["val_macro"])
        print(f"\n=== BEST by val: lr={best['bb_lr']:g} wd={best['wd']:g} "
              f"(val {best['val_macro']:.4f}, test {best['test_macro']:.4f}) "
              f"-> +2 seeds ===", flush=True)
        for seed in (1, 2):
            tag = f"FT lr={best['bb_lr']:g} wd={best['wd']:g} s{seed}"
            r = run_config(args.model, False, best["bb_lr"], best["wd"],
                           seed=seed, D=D, dev=dev,
                           batch_size=args.batch_size, accum=args.accum, tag=tag,
                           model_dtype=ft_dtype)
            results["best_extra_seeds"].append(r)
            save(results, out)

    # --- optional MiniLM sanity anchor
    if args.minilm_anchor:
        print("\n=== MiniLM full-FT anchor ===", flush=True)
        Dm = load_data(MINILM)
        for lr in (2e-5, 5e-5):
            tag = f"MiniLM FT lr={lr:g} wd=1e-4 s0"
            r = run_config(MINILM, False, lr, 1e-4, seed=0, D=Dm, dev=dev,
                           batch_size=64, accum=1, tag=tag)
            results["minilm_anchor"].append(r)
            save(results, out)

    # --- summary table
    print("\n================ SUMMARY ================", flush=True)
    if results["frozen_baseline"]:
        f = results["frozen_baseline"]
        print(f"frozen probe: val={f['val_macro']:.4f} "
              f"test={f['test_macro']:.4f} auc={f['test_probe_auc']:.4f}")
    print(f"{'bb_lr':>8s} {'wd':>8s} {'seed':>4s} {'ep*':>3s} "
          f"{'val_macro':>9s} {'test_macro':>10s} {'probe_auc':>9s}")
    for r in results["grid"] + results["best_extra_seeds"]:
        print(f"{r['bb_lr']:>8g} {r['wd']:>8g} {r['seed']:>4d} "
              f"{r['selected_epoch']:>3d} {r['val_macro']:>9.4f} "
              f"{r['test_macro']:>10.4f} {r['test_probe_auc']:>9.4f}")
    save(results, out)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
