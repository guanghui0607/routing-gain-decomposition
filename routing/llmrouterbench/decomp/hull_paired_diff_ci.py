#!/usr/bin/env python3
"""Reviewer round 4: dataset-clustered bootstrap CI on the PAIRED difference
TIER VALUE - RESIDUAL, i.e. (TASKPOL - BS) - (RTR - TASKPOL), on the
exactly-enumerated mixing hull.

Why this file exists. Table 2 established the headline ORDERING (TIER VALUE
exceeds RESIDUAL) by counting hull points -- 24/31 on LRB, 17/17 on RB. That
count is not a test: the 31 points are 31 lambda values read on the SAME 10
dataset clusters, so they are near-perfectly dependent. This script puts a
dataset-clustered interval on the paired difference itself, which is the
quantity the paper's ordering claim rests on.

Protocol is identical to hull_share_bootstrap_ci.py (same MU/LAMS grids, same
seed, same macro-accuracy / query-weighted-cost objective, same >1pp gain
filter and operating-point dedup), so the two intervals are commensurable. As
there, the interval is for the grid estimator; the published point estimate
comes from exact breakpoint enumeration (exact_hull_decomp.py).
"""
import sys, json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

B = 2000
MU = np.geomspace(1e-4, 1e4, 300)
LAMS = np.geomspace(1e-3, 50, 40)
rng = np.random.default_rng(42)
OUT = []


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
    z = np.load(H / bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds); N, M = C.shape
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds)); K = len(uds)

    te_mask = {d: ds == d for d in uds}
    tr_mean = {d: Ctr[dtr == d].mean(0) if (dtr == d).sum() else np.zeros(M) for d in uds}
    te_mean = {d: C[te_mask[d]].mean(0) for d in uds}
    n_d     = {d: int(te_mask[d].sum()) for d in uds}
    rtr_acc = {}; rtr_cost = {}
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rtr_acc[lam]  = {d: C[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean() for d in uds}
        rtr_cost[lam] = {d: Cq[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean() for d in uds}

    def stats_for(sel):
        """Returns (median TIER VALUE, median RESIDUAL, median PAIRED DIFF,
        frac of budgets with TIER VALUE > RESIDUAL). Medians are over the
        replicate's own surviving budgets, matching the headline statistic."""
        TE = np.stack([te_mean[d] for d in sel])
        TRm = np.stack([tr_mean[d] for d in sel])
        w = np.array([n_d[d] for d in sel], dtype=float); w /= w.sum()
        bs_pts = [(float(cost[j]), float(TE[:, j].mean() * 100)) for j in range(M)]
        tpol_pts = list(bs_pts)
        wc = (len(sel) * w)[:, None] * cost[None, :]
        for mu in MU:
            pick_tr = np.argmax(TRm - mu * wc, 1)
            tpol_pts.append((float((w * cost[pick_tr]).sum()),
                             float(TE[np.arange(len(sel)), pick_tr].mean() * 100)))
        Hbs, Htp = upper_hull(bs_pts), upper_hull(tpol_pts)
        tvs, resids, diffs, seen = [], [], [], set()
        for lam in LAMS:
            a_r = float(np.mean([rtr_acc[lam][d] for d in sel]) * 100)
            c_r = float(sum(wt * rtr_cost[lam][d] for wt, d in zip(w, sel)))
            bs = hull_at(Hbs, c_r); tp = hull_at(Htp, c_r)
            gain = a_r - bs
            if gain < 1.0: continue
            key = (round(c_r, 4), round(a_r, 2))
            if key in seen: continue
            seen.add(key)
            tv = tp - bs; rs = a_r - tp
            tvs.append(tv); resids.append(rs); diffs.append(tv - rs)
        if not diffs: return None
        return (float(np.median(tvs)), float(np.median(resids)),
                float(np.median(diffs)),
                float(np.mean([d > 0 for d in diffs])))

    point = stats_for(uds)
    bt, br, bd, bf = [], [], [], []
    for b in range(B):
        sel = [uds[i] for i in rng.integers(0, K, K)]
        st = stats_for(sel)
        if st: bt.append(st[0]); br.append(st[1]); bd.append(st[2]); bf.append(st[3])
    bd = np.array(bd)
    lo_d, hi_d = np.percentile(bd, [2.5, 97.5])
    lo90, hi90 = np.percentile(bd, [5.0, 95.0])
    p_gt0 = float(np.mean(bd > 0))
    print(f"{name}: TIER VALUE - RESIDUAL point {point[2]:+.2f}pp  "
          f"95% CI [{lo_d:+.2f},{hi_d:+.2f}]  90% CI [{lo90:+.2f},{hi90:+.2f}]  "
          f"P(diff>0)={p_gt0*100:.1f}%  "
          f"(TV {point[0]:+.2f}, RESID {point[1]:+.2f}, "
          f"budgets with TV>RESID {point[3]*100:.0f}%, B={len(bd)} valid)")

    OUT.append({"pool": name, "B": int(B), "B_valid": int(len(bd)),
                "n_clusters": int(K), "seed": 42,
                "tier_value_pp": {"point": point[0]},
                "residual_pp": {"point": point[1]},
                "paired_diff_pp": {"point": point[2],
                                   "ci95": [float(lo_d), float(hi_d)],
                                   "ci90": [float(lo90), float(hi90)],
                                   "one_sided_95_lower": float(np.percentile(bd, 5.0)),
                                   "p_gt_0": p_gt0},
                "frac_budgets_tv_gt_resid": {"point": point[3]}})

dst = H / "results" / "hull_paired_diff_ci.json"
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w") as fh:
    json.dump({"clustering": "dataset",
               "statistic": "median over budgets of (TASKPOL-BS) - (RTR-TASKPOL)",
               "records": OUT}, fh, indent=2)
print(f"wrote {dst}")
