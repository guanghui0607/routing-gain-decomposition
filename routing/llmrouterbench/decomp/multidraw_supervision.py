#!/usr/bin/env python3
"""Does training on multi-draw *expected* correctness recover more within-task
signal than training on a single draw?

Why this exists
---------------
App. `apx:ladder` establishes that the oracle ROOM survives expected-correctness
labels (86.8% of the fresh single-draw room). A reviewer correctly observed that
this tests the *target* and not the *router*: it shows room remains, not that a
router trained on expected correctness cannot recover more of it. Single-draw
supervision could be the binding constraint -- a head trained on a coin-flip
label may be fitting sampling noise, and a head trained on mean-of-k might
extract signal the noisy label hides.

This runs the missing test. Same queries, same models, same head recipe; the
only thing that changes is the SUPERVISION TARGET:

    hard_draw0    y = correct on sample 0            (single draw, the paper's)
    hard_majority y = 1[mean correct > 0.5]          (denoised but still binary)
    soft_mean     y = mean_j correct_j               (expected correctness)

and, because a soft target also changes the effective loss scale, a control:

    soft_shuffled y = mean_j correct_j, permuted within (dataset, model)
                      -- destroys the query-level signal while preserving the
                      per-cell marginal, so any gain that survives here is not
                      information about the query.

Data
----
`paper2/analysis/resample_lrb/samples.jsonl`: k~5 draws at temperature 0.2 for
3 LRB pool models on 2 LRB datasets (150 GPQA + 150 MMLU-Pro), LRB's own
answer-letter grading, every sample's stop_reason recorded. Committed, so this
costs no new API spend.

NB the number of draws per (dataset, index, model) is not uniform (850 cells
have 5, 48 have 6, one has 7, one has 4) because the harness retried on
transport errors. We average over however many draws a cell actually has and
record the count -- we never assume k=5 and never slice to a fixed k.

What is measured
----------------
Within-task recovery is the quantity at issue, so we report, per target:
  * probe AUC pooled and WITHIN task (the paper's diagnostic), cross-fit;
  * within-task kNN-style routing gain over the per-task-best comparator, i.e.
    the same estimand the headline residual uses, restricted to these 2 tasks;
  * the oracle room on the same labels, so the gain is read against its own
    ceiling rather than the single-draw one.
Repeated over `--folds` cross-fit folds x `--seeds` head seeds; we report
mean +- sd and the paired difference soft_mean - hard_draw0 with a
query-clustered bootstrap.

Because there are only 2 tasks and 3 models here, this is a SCOPED test: it can
tell us whether soft supervision changes within-task recovery on the slice where
multi-draw labels exist, not a pool-wide number. Stated as such in the results.

Usage:  python3 multidraw_supervision.py [--folds 5] [--seeds 5] [--boot 2000]
Writes: ../results/multidraw_supervision.json
"""
import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))

REPO = H.parents[1]
SAMPLES = REPO / "paper2/analysis/resample_lrb/samples.jsonl"
INPUTS = REPO / "paper2/analysis/resample_lrb/resample_inputs.jsonl"
EPS = 1e-12


def load_cells():
    """-> queries[(dataset,index)] -> {model: (n_correct, n_draws)}, plus text."""
    per = collections.defaultdict(lambda: collections.defaultdict(list))
    for line in open(SAMPLES):
        r = json.loads(line)
        # Every sample counts, including truncated/unparsed ones: the harness
        # graded those incorrect rather than dropping them, and dropping them
        # here would be exactly the silent-truncation failure mode.
        per[(r["dataset"], r["index"])][r["model"]].append(int(r["correct"]))
    text = {}
    for line in open(INPUTS):
        r = json.loads(line)
        text[(r["dataset"], r["index"])] = r.get("query") or r.get("prompt") or ""
    return per, text


def build_targets(per, models):
    """Three supervision targets on the same cells. Returns (Y dict, ndraws)."""
    keys = sorted(per)
    n, M = len(keys), len(models)
    hard0 = np.full((n, M), np.nan, dtype=np.float32)
    soft = np.full((n, M), np.nan, dtype=np.float32)
    ndraw = np.zeros((n, M), dtype=np.int32)
    for i, k in enumerate(keys):
        for j, m in enumerate(models):
            v = per[k].get(m)
            if not v:
                continue
            hard0[i, j] = float(v[0])          # sample_idx order as stored
            soft[i, j] = float(np.mean(v))     # over the draws that exist
            ndraw[i, j] = len(v)
    hardmaj = np.where(np.isnan(soft), np.nan, (soft > 0.5).astype(np.float32))
    return keys, {"hard_draw0": hard0, "hard_majority": hardmaj,
                  "soft_mean": soft}, ndraw


class MLP(nn.Module):
    def __init__(self, d, M, hidden=256, dropout=0.1):
        super().__init__()
        self.f = nn.Sequential(
            nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden, M))

    def forward(self, x):
        return self.f(x)


def train_head(Xtr, Ytr, Vtr, Xte, seed, epochs=80, patience=6, val_frac=0.15):
    """The committed head recipe: masked BCE on partial-credit targets, AdamW
    lr 2e-4 wd 1e-5, batch 256, 15% val carve-out off TRAIN, best-val restore.
    Soft targets need no change -- BCE-with-logits accepts y in [0,1]."""
    torch.manual_seed(seed)
    rs = np.random.RandomState(seed)
    idx = rs.permutation(len(Xtr))
    nv = max(1, int(val_frac * len(idx)))
    vi, ti = idx[:nv], idx[nv:]
    dev = "cpu"
    xt = torch.tensor(Xtr[ti], device=dev)
    yt = torch.tensor(Ytr[ti], device=dev)
    mt = torch.tensor(Vtr[ti], device=dev)
    xv = torch.tensor(Xtr[vi], device=dev)
    yv = torch.tensor(Ytr[vi], device=dev)
    mv = torch.tensor(Vtr[vi], device=dev)
    net = MLP(Xtr.shape[1], Ytr.shape[1]).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-5)

    def loss_of(lg, y, m):
        return (nn.functional.binary_cross_entropy_with_logits(
            lg, y, reduction="none") * m).sum() / (m.sum() + EPS)

    best, best_state, bad = np.inf, None, 0
    for ep in range(epochs):
        net.train()
        p = torch.randperm(len(xt))
        for s in range(0, len(xt), 256):
            b = p[s:s + 256]
            opt.zero_grad()
            loss_of(net(xt[b]), yt[b], mt[b]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = float(loss_of(net(xv), yv, mv))
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state:
        net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xte))).numpy()


def auc(y, s):
    """Rank AUC on the binary-ised label; nan if degenerate."""
    y = np.asarray(y, float)
    s = np.asarray(s, float)
    ok = ~np.isnan(y) & ~np.isnan(s)
    y, s = y[ok], s[ok]
    yb = (y > 0.5).astype(int)
    if yb.sum() == 0 or yb.sum() == len(yb):
        return np.nan
    o = np.argsort(s)
    r = np.empty(len(s))
    r[o] = np.arange(1, len(s) + 1)
    n1 = yb.sum()
    n0 = len(yb) - n1
    return float((r[yb == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def within_task_gain(P, Yeval, ds, cost=None):
    """Router-vs-per-task-best on EXPECTED correctness, accuracy-only (lambda=0,
    the pure within-task question). Returns (gain, room) in pp.

    The comparator is the per-task best model chosen on the SAME eval labels'
    task means -- i.e. TASKORC, the tightest within-task comparator, so any
    positive gain is genuine within-task re-ranking and not task-level value."""
    gains, rooms = [], []
    for t in sorted(set(ds)):
        m = ds == t
        Y = Yeval[m]
        Pm = P[m]
        valid = ~np.isnan(Y)
        # per-task best model by mean expected correctness (test-selected =>
        # generous to the comparator, conservative for the router)
        means = np.array([np.nanmean(Y[:, j]) if valid[:, j].any() else np.nan
                          for j in range(Y.shape[1])])
        if np.all(np.isnan(means)):
            continue
        jbest = int(np.nanargmax(means))
        base = float(np.nanmean(Y[:, jbest]))
        pick = np.nanargmax(np.where(valid, Pm, -np.inf), axis=1)
        got = np.array([Y[i, pick[i]] for i in range(len(Y))], float)
        rtr = float(np.nanmean(got))
        orc = float(np.nanmean(np.nanmax(np.where(valid, Y, np.nan), axis=1)))
        gains.append((rtr - base) * 100)
        rooms.append((orc - base) * 100)
    return float(np.mean(gains)), float(np.mean(rooms))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--emb", default="routing_artifacts/minilm_384d.npy")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    per, text = load_cells()
    models = sorted({m for v in per.values() for m in v})
    keys, targets, ndraw = build_targets(per, models)
    ds = np.array([k[0] for k in keys])
    n = len(keys)
    print(f"[+] {n} queries, {len(models)} models, datasets "
          f"{sorted(set(ds))}", flush=True)
    print(f"[+] draws per cell: "
          f"{dict(collections.Counter(ndraw[ndraw > 0].ravel().tolist()))}",
          flush=True)

    # ---- features: encode the resampled queries with the paper's encoder ----
    # The committed MiniLM cache is indexed by the LRB split order, not by these
    # (dataset, index) pairs, so we re-encode. Same model, same pooling.
    from sentence_transformers import SentenceTransformer
    enc = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    qs = [text[k] for k in keys]
    miss = sum(1 for q in qs if not q)
    assert miss == 0, f"{miss} queries have no text -- refusing to proceed"
    X = enc.encode(qs, batch_size=64, show_progress_bar=False,
                   convert_to_numpy=True).astype(np.float32)
    print(f"[+] embedded {X.shape}", flush=True)

    # soft_shuffled control: permute the soft label within (dataset, model)
    rs = np.random.RandomState(0)
    shuf = targets["soft_mean"].copy()
    for t in sorted(set(ds)):
        m = np.where(ds == t)[0]
        for j in range(shuf.shape[1]):
            v = shuf[m, j]
            ok = ~np.isnan(v)
            idx = m[ok]
            shuf[idx, j] = v[ok][rs.permutation(ok.sum())]
    targets["soft_shuffled"] = shuf

    out = {"n_queries": n, "models": models,
           "datasets": sorted(set(ds.tolist())),
           "draws_per_cell": {str(k): int(v) for k, v in
                              collections.Counter(
                                  ndraw[ndraw > 0].ravel().tolist()).items()},
           "folds": a.folds, "seeds": a.seeds, "targets": {}}

    # stratified cross-fit folds by dataset
    fold = np.empty(n, dtype=int)
    for t in sorted(set(ds)):
        m = np.where(ds == t)[0]
        m = m[np.random.RandomState(7).permutation(len(m))]
        for i, q in enumerate(m):
            fold[q] = i % a.folds

    # Evaluation labels are ALWAYS the best available estimate of truth
    # (soft_mean); only the TRAINING target varies. Otherwise a target would be
    # scored against its own noise and the comparison would be circular.
    Yeval = targets["soft_mean"]

    percell = {}
    for tname, Y in targets.items():
        V = (~np.isnan(Y)).astype(np.float32)
        Yf = np.nan_to_num(Y, nan=0.0)
        rows = []
        for sd in range(a.seeds):
            Pall = np.full((n, len(models)), np.nan, dtype=np.float64)
            for f in range(a.folds):
                te = fold == f
                tr = ~te
                Pall[te] = train_head(X[tr], Yf[tr], V[tr], X[te], sd)
            g, room = within_task_gain(Pall, Yeval, ds)
            # pooled + within-task AUC against the soft truth
            au_pool = np.nanmean([auc(Yeval[:, j], Pall[:, j])
                                  for j in range(len(models))])
            aw = []
            for t in sorted(set(ds)):
                m = ds == t
                aw += [auc(Yeval[m, j], Pall[m, j]) for j in range(len(models))]
            au_within = float(np.nanmean(aw))
            rows.append(dict(seed=sd, gain=g, room=room,
                             auc_pooled=float(au_pool), auc_within=au_within))
            print(f"  {tname:14s} seed={sd}: within-task gain {g:+.2f}pp "
                  f"(room {room:+.2f}) AUC pooled {au_pool:.3f} "
                  f"within {au_within:.3f}", flush=True)
            percell.setdefault(tname, []).append(Pall)
        gs = np.array([r["gain"] for r in rows])
        out["targets"][tname] = dict(
            rows=rows, gain_mean=float(gs.mean()), gain_sd=float(gs.std(ddof=1)),
            room_mean=float(np.mean([r["room"] for r in rows])),
            auc_within_mean=float(np.mean([r["auc_within"] for r in rows])),
            auc_pooled_mean=float(np.mean([r["auc_pooled"] for r in rows])))
        s = out["targets"][tname]
        print(f"=> {tname}: gain {s['gain_mean']:+.3f} +- {s['gain_sd']:.3f}pp, "
              f"room {s['room_mean']:+.2f}pp, within-AUC "
              f"{s['auc_within_mean']:.4f}", flush=True)

    # paired difference soft_mean - hard_draw0, query-clustered bootstrap over
    # the seed-averaged per-query prediction sets
    def gain_of(P):
        return within_task_gain(P, Yeval, ds)[0]

    Ps = np.nanmean(np.stack(percell["soft_mean"]), axis=0)
    Ph = np.nanmean(np.stack(percell["hard_draw0"]), axis=0)
    obs = gain_of(Ps) - gain_of(Ph)
    rs2 = np.random.RandomState(42)
    boot = []
    for _ in range(a.boot):
        bi = rs2.randint(0, n, n)
        try:
            boot.append(within_task_gain(Ps[bi], Yeval[bi], ds[bi])[0]
                        - within_task_gain(Ph[bi], Yeval[bi], ds[bi])[0])
        except Exception:
            continue
    boot = np.array(boot)
    out["paired_soft_minus_hard"] = dict(
        point=float(obs),
        ci95=[float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        p_two_sided=float(2 * min((boot <= 0).mean(), (boot >= 0).mean())),
        B=int(len(boot)))
    d = out["paired_soft_minus_hard"]
    print(f"\n[=] soft_mean - hard_draw0 within-task gain: {d['point']:+.3f}pp "
          f"95% CI [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}] "
          f"p={d['p_two_sided']:.3f}", flush=True)

    dest = Path(a.out) if a.out else H / "results" / "multidraw_supervision.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"[+] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
