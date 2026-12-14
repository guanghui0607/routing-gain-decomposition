#!/usr/bin/env python3
"""Prop-1 cost-aware decomposition on the THIRD budget-sliced pool
(OpenRouterBench-mixed): does the between-task share replicate off LRB/RB?

Reviewer ask (W1): the headline 82%/95% between-task share rests on LRB
(RB is single-model-dominated). ORB-mixed (17 models: 13 frontier + 4
open-weight ~8B, 8 subsets, real per-query API cost, ~1.6e5x cost spread)
is the paper's third budget-sliced pool but previously entered only
robustness sweeps.

Protocol mirrors cost_aware_decomp.py exactly:
  router  = per-model logistic regression on train MiniLM embeddings (the
            paper's declared supervised proxy for ORB -- no public BCE
            cache), picking argmax_m [p_m(x) - lambda*cost_m]
  bs      = best single model whose model-mean cost <= router's realized
            mean cost at that lambda (cost-matched)
  task    = train-selected best model per dataset under the same utility
  orc     = per-query oracle
  cost    = model-level mean per-query cost (deployable constant), from
            the 'usages' field; observed per-query cost enters nothing.
  cells   = 40 lambdas geomspace(1e-3, 50); report median over cells with
            gain > 1pp (sensitivity at 0.5/2pp reported too).
Also: the no-embedding length rule's share of the router gain, and a
dataset-clustered bootstrap CI on the between-task share (B=2000).
"""
import sys, json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

BASE = H / "baselines/OpenRouterBench-mixed/data/seed42_split0.7"
EMB = H / "baselines/OpenRouterBench-mixed/emb_minilm_384d.npy"
LAMS = np.geomspace(1e-3, 50, 40)
B = 2000
rng = np.random.RandomState(42)

tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
models = sorted(tr[0]['records'].keys())
M = len(models)
strn, _, dtr = _score_tables(tr, models); tes, _, ds = _score_tables(te, models)
Ctr = np.nan_to_num(strn, nan=0.0); C = np.nan_to_num(tes, nan=0.0)
dtr = np.array(dtr); ds = np.array(ds); N = len(te)

# model-level mean cost from usages (train side; deployable constant)
def mean_cost(rows):
    tot = np.zeros(M); cnt = np.zeros(M)
    for r in rows:
        u = r.get('usages', {})
        for j, m in enumerate(models):
            c = u.get(m, {}).get('cost')
            if c is not None:
                tot[j] += float(c); cnt[j] += 1
    return tot / np.maximum(cnt, 1)
cost = mean_cost(tr)
Cq = np.tile(cost, (N, 1))
uds = sorted(set(ds)); D = len(uds)
n_d = np.array([(ds == d).sum() for d in uds], float)

def macro(v, d_arr):
    return float(np.mean([v[d_arr == d].mean() for d in sorted(set(d_arr))]) * 100)

# ---- supervised proxy: per-model logistic on train embeddings ----
emb = np.load(EMB).astype(np.float32)
nrm = Normalizer('l2')
Etr = nrm.fit_transform(emb[:len(tr)]); Ete = nrm.transform(emb[len(tr):])
P = np.zeros((N, M), dtype=np.float32)
for j in range(M):
    y = (Ctr[:, j] > 0.5).astype(int)
    if len(set(y)) < 2:
        P[:, j] = y[0]; continue
    lr = LogisticRegression(max_iter=2000).fit(Etr, y)
    P[:, j] = lr.predict_proba(Ete)[:, 1]

# ---- length rule (char-length quintiles, train-selected per bin) ----
def qlen(r):
    q = r.get('query') or r.get('prompt') or r.get('question') or ''
    return len(str(q))
Ltr = np.array([qlen(r) for r in tr]); Lte = np.array([qlen(r) for r in te])
edges = np.quantile(Ltr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
btr = np.clip(np.digitize(Ltr, edges) - 1, 0, 4)
bte = np.clip(np.digitize(Lte, edges) - 1, 0, 4)

# ---- precompute per-(lambda, dataset) stats for bootstrap ----
s_dj = np.stack([[C[ds == d, j].mean() for j in range(M)] for d in uds])
r_sd = np.zeros((len(LAMS), D)); rc_d = np.zeros((len(LAMS), D))
t_sd = np.zeros((len(LAMS), D)); l_sd = np.zeros((len(LAMS), D))
for li, lam in enumerate(LAMS):
    rp = (P - lam * Cq).argmax(1)
    lbin = [int(np.argmax([Ctr[btr == b, j].mean() - lam * (5 * (bte == b).sum() / N) * cost[j]
                           for j in range(M)]))
            if (btr == b).sum() else 0 for b in range(5)]
    lp = np.array([lbin[b] for b in bte])
    for k, d in enumerate(uds):
        m = ds == d
        r_sd[li, k] = C[np.where(m)[0], rp[m]].mean()
        rc_d[li, k] = cost[rp[m]].mean()
        l_sd[li, k] = C[np.where(m)[0], lp[m]].mean()
        mtr = dtr == d
        if mtr.sum() == 0:
            t_sd[li, k] = np.nan; continue
        # 2026-07 audit (reviewer round 3): per-task cost priced at
        # lam*(D*n_d/N), matching cost_aware_decomp.py's objective.
        w = D * m.sum() / N
        util = [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]
        t_sd[li, k] = C[m, int(np.argmax(util))].mean()

orc = macro(C.max(1), ds)

def stats(idx, thr=1.0):
    w = n_d[idx]
    sh, res, gains, lsh = [], [], [], []
    for li in range(len(LAMS)):
        ra = 100 * r_sd[li, idx].mean()
        rc = (rc_d[li, idx] * w).sum() / w.sum()
        cand = [100 * s_dj[idx, j].mean() for j in range(M) if cost[j] <= rc + 1e-12]
        if not cand:
            continue
        bsa = max(cand); gain = ra - bsa
        if gain < thr:
            continue
        ta = 100 * np.nanmean(t_sd[li, idx]); la = 100 * l_sd[li, idx].mean()
        sh.append((ta - bsa) / gain * 100); res.append(ra - ta)
        gains.append(gain); lsh.append((la - bsa) / gain * 100)
    if not sh:
        return (np.nan,) * 4 + (0,)
    return (np.median(sh), np.median(res), np.median(gains), np.median(lsh), len(sh))

sh0, res0, gain0, lsh0, n0 = stats(np.arange(D))
print(f"===== ORB-mixed: cost-aware Prop-1 decomposition "
      f"({M} models x {D} datasets, N={N}) =====")
print(f"  per-query oracle {orc:.1f}")
print(f"  over gain>1pp cells (n={n0}/{len(LAMS)}):")
print(f"    router gain vs cost-matched best-single: median {gain0:+.1f}pp")
print(f"    between-task share : {sh0:.0f}%")
print(f"    within-task residual: {res0:+.1f}pp")
print(f"    LENGTH rule reproduces: {lsh0:.0f}% of router gain")
for thr in [0.5, 2.0]:
    s, r, g, l, n = stats(np.arange(D), thr=thr)
    print(f"  filter gain>{thr}pp: share {s:.0f}%  residual {r:+.1f}pp  (n={n})")

bs_sh, bs_res = [], []
for b in range(B):
    idx = rng.randint(0, D, D)
    s, r, _, _, _ = stats(idx)
    if not np.isnan(s):
        bs_sh.append(s); bs_res.append(r)
bs_sh = np.array(bs_sh); bs_res = np.array(bs_res)
print(f"  dataset-clustered bootstrap (B={len(bs_sh)}, {D} clusters):")
print(f"    share  95% CI [{np.percentile(bs_sh,2.5):.0f}%, {np.percentile(bs_sh,97.5):.0f}%]"
      f"  P(share>50%)={np.mean(bs_sh>50)*100:.1f}%")
print(f"    residual 95% CI [{np.percentile(bs_res,2.5):+.1f}, {np.percentile(bs_res,97.5):+.1f}]pp")

# 2026-08 reviewer round 4 (D8): this script previously printed to stdout only,
# so the ORB paragraph of the supplement quoted numbers with no artifact behind
# them. Emit every quoted cell to JSON.
sens = {}
for thr in [0.5, 1.0, 2.0]:
    s, r, g, l, n = stats(np.arange(D), thr=thr)
    sens[str(thr)] = {"share_pct": float(s), "residual_pp": float(r),
                      "gain_pp": float(g), "length_share_pct": float(l),
                      "n_cells": int(n), "n_lambdas": int(len(LAMS))}
rec = {
    "_doc": "ORB-mixed cost-aware Prop-1 decomposition; REALIZED-cost accounting "
            "only (8 clusters will not support a hull-share interval). Numbers "
            "quoted in the supplement's 'Third budget-sliced pool' paragraph.",
    "pool": "ORB-mixed", "n_models": int(M), "n_datasets": int(D), "n_test": int(N),
    "oracle_macro": float(orc),
    "headline_filter_gain_gt_1pp": sens["1.0"],
    "sensitivity_by_gain_filter": sens,
    "bootstrap": {"B_effective": int(len(bs_sh)), "n_clusters": int(D),
                  "share_ci95_pct": [float(np.percentile(bs_sh, 2.5)),
                                     float(np.percentile(bs_sh, 97.5))],
                  "P_share_gt_50_pct": float(np.mean(bs_sh > 50) * 100),
                  "residual_ci95_pp": [float(np.percentile(bs_res, 2.5)),
                                       float(np.percentile(bs_res, 97.5))]},
}
dst = H / "results" / "cost_aware_decomp_orb.json"
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w") as fh:
    json.dump(rec, fh, indent=2)
print(f"wrote {dst}")
