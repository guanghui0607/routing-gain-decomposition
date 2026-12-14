#!/usr/bin/env python3
"""Reviewer Q1 (round 2): dataset-clustered bootstrap CI for the
breakpoint-dense cost-matched (convex-hull) between-task share and
within-task residual.

Resample datasets (clusters) with replacement, B=2000. Within each
replicate, rebuild all four hulls (BS / TPOL / TASK / ORC) from the
resampled clusters, re-evaluate the router, and recompute at each
non-trivial lambda: share = (TPOL(c*)-BS(c*))/(RTR-BS(c*)) and the
residual RTR-TPOL(c*). Report the median-over-budgets statistic per
replicate; CI = 2.5/97.5 percentiles.
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

B = 2000
MU = np.geomspace(1e-4, 1e4, 300)   # 300-point grid over the hull's mixing
                                    # parameter. NOTE: the published point
                                    # estimate comes from exact breakpoint
                                    # enumeration (exact_hull_decomp.py); this
                                    # grid approximates that hull, so the
                                    # interval is for the grid estimator, not
                                    # bit-identical to the published point.
LAMS = np.geomspace(1e-3, 50, 40)
rng = np.random.default_rng(42)
OUT = []   # per-pool records, written to results/hull_share_bootstrap_ci.json

def upper_hull(points):
    pts = sorted(set(points)); hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (p[0] - x1) * (y2 - y1) >= 0: hull.pop()
            else: break
        hull.append(p)
    return hull

def hull_at(hull, c):
    xs = [p[0] for p in hull]; ys = [p[1] for p in hull]
    if c <= xs[0]:  return ys[0]
    if c >= xs[-1]: return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))

for name, trf, tef, bcef in [
 ('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
         "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
         "router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
         "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
         "router_data/routerbench/supervised_seed42.p_te.npz")]:
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    z = np.load(H / bcef, allow_pickle=False); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds); N, M = C.shape
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds)); K = len(uds)

    # Precompute per-dataset masks & per-dataset train means
    te_mask = {d: ds == d for d in uds}
    tr_mean = {d: Ctr[dtr == d].mean(0) if (dtr == d).sum() else np.zeros(M) for d in uds}
    te_mean = {d: C[te_mask[d]].mean(0) for d in uds}          # per-dataset test mean per model
    n_d     = {d: int(te_mask[d].sum()) for d in uds}          # cluster sizes (cost is query-weighted)
    # router picks & per-dataset router acc/cost per lambda (fixed; router does not retrain)
    rtr_acc = {}; rtr_cost = {}
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rtr_acc[lam]  = {d: C[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean() for d in uds}
        rtr_cost[lam] = {d: Cq[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean() for d in uds}

    def stats_for(sel):
        """sel = list of dataset names (with repeats). Returns (median share, median residual).
        Accuracy is macro (equal cluster weight, matching AvgAcc); cost is query-weighted
        (matching the main hull script, where $/q is a mean over queries)."""
        TE = np.stack([te_mean[d] for d in sel])          # (k, M) test acc per model
        TRm = np.stack([tr_mean[d] for d in sel])
        w = np.array([n_d[d] for d in sel], dtype=float); w /= w.sum()   # cost weights
        bs_pts = [(float(cost[j]), float(TE[:, j].mean() * 100)) for j in range(M)]
        tpol_pts = list(bs_pts)
        # 2026-07 audit fix (meta-review F1, same bug as cost_matched_decomp_hull.py):
        # objective is macro accuracy vs QUERY-weighted mean cost, so per-cluster
        # selection must weight cost by k*w_i (= D*n_d/N analogue for the replicate).
        wc = (len(sel) * w)[:, None] * cost[None, :]      # (k, M) per-cluster cost weights
        for mu in MU:
            pick_tr = np.argmax(TRm - mu * wc, 1)         # train-selected per cluster
            tpol_pts.append((float((w * cost[pick_tr]).sum()), float(TE[np.arange(len(sel)), pick_tr].mean() * 100)))
        Hbs, Htp = upper_hull(bs_pts), upper_hull(tpol_pts)
        shares, resids, seen = [], [], set()
        for lam in LAMS:
            a_r = float(np.mean([rtr_acc[lam][d] for d in sel]) * 100)
            c_r = float(sum(wt * rtr_cost[lam][d] for wt, d in zip(w, sel)))
            bs = hull_at(Hbs, c_r); tp = hull_at(Htp, c_r)
            gain = a_r - bs
            if gain < 1.0: continue
            key = (round(c_r, 4), round(a_r, 2))
            if key in seen: continue          # dedup repeated operating points
            seen.add(key)
            shares.append((tp - bs) / gain * 100); resids.append(a_r - tp)
        if not shares: return None
        return float(np.median(shares)), float(np.median(resids))

    point = stats_for(uds)
    boots_s, boots_r = [], []
    for b in range(B):
        sel = [uds[i] for i in rng.integers(0, K, K)]
        st = stats_for(sel)
        if st: boots_s.append(st[0]); boots_r.append(st[1])
    boots_s, boots_r = np.array(boots_s), np.array(boots_r)
    lo_s, hi_s = np.percentile(boots_s, [2.5, 97.5]); lo_r, hi_r = np.percentile(boots_r, [2.5, 97.5])
    print(f"{name}: hull share point {point[0]:.0f}%  CI [{lo_s:.0f},{hi_s:.0f}]%  "
          f"P(share>50%)={np.mean(boots_s>50)*100:.0f}%  | residual point {point[1]:+.1f}pp CI [{lo_r:+.1f},{hi_r:+.1f}]  "
          f"(B={len(boots_s)} valid)")

    OUT.append({"pool": name, "B": int(B), "B_valid": int(len(boots_s)),
                "n_clusters": int(K), "seed": 42,
                "share_pct": {"point": point[0], "ci95": [float(lo_s), float(hi_s)],
                              "p_gt_50": float(np.mean(boots_s > 50))},
                "residual_pp": {"point": point[1], "ci95": [float(lo_r), float(hi_r)]}})

import json, pathlib
dst = H / "results" / "hull_share_bootstrap_ci.json"
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w") as fh:
    json.dump({"clustering": "dataset", "records": OUT}, fh, indent=2)
print(f"wrote {dst}")
