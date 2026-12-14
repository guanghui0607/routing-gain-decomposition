#!/usr/bin/env python3
"""Reviewer round 4 (D5): regenerate the extended-lambda-grid reading quoted in
App.~\\ref{apx:budgetgrid}, and report the surviving operating-point count
PER POOL rather than as one shared number.

The released headline grid is LAMS = geomspace(1e-3, 50, 40) (exact_hull_decomp.py).
That grid's maximum cannot reach RB's cheapest printed budget (\\$.0002 needs
lambda ~= 264), so the appendix also quotes a reading on a grid extended to 1e3.
This script is that grid, committed: same hulls, same macro-accuracy /
query-weighted-cost objective, same operating-point dedup as
hull_share_bootstrap_ci.py. It prints, per pool, the number of distinct
operating points and the residual median/max and room range over them.
"""
import sys, json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

MU = np.geomspace(1e-4, 1e4, 300)
LAMS = np.geomspace(1e-3, 1e3, 100)          # the extended grid the artifact releases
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
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds))

    te_mask = {d: ds == d for d in uds}
    tr_mean = {d: Ctr[dtr == d].mean(0) if (dtr == d).sum() else np.zeros(M) for d in uds}
    te_mean = {d: C[te_mask[d]].mean(0) for d in uds}
    n_d     = {d: int(te_mask[d].sum()) for d in uds}

    TE = np.stack([te_mean[d] for d in uds]); TRm = np.stack([tr_mean[d] for d in uds])
    w = np.array([n_d[d] for d in uds], dtype=float); w /= w.sum()
    bs_pts = [(float(cost[j]), float(TE[:, j].mean() * 100)) for j in range(M)]
    tpol_pts = list(bs_pts); task_pts = list(bs_pts)
    wc = (len(uds) * w)[:, None] * cost[None, :]
    for mu in MU:
        pick_tr = np.argmax(TRm - mu * wc, 1)
        tpol_pts.append((float((w * cost[pick_tr]).sum()),
                         float(TE[np.arange(len(uds)), pick_tr].mean() * 100)))
        pick_te = np.argmax(TE - mu * wc, 1)                  # test-selected = TASKORC
        task_pts.append((float((w * cost[pick_te]).sum()),
                         float(TE[np.arange(len(uds)), pick_te].mean() * 100)))
    Hbs, Htp, Hta = upper_hull(bs_pts), upper_hull(tpol_pts), upper_hull(task_pts)
    orc = float(np.mean([C[te_mask[d]].max(1).mean() for d in uds]) * 100)

    resids, rooms, seen = [], [], set()
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        a_r = float(np.mean([C[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean()
                             for d in uds]) * 100)
        c_r = float(sum(wt * Cq[te_mask[d], :][np.arange(te_mask[d].sum()), rp[te_mask[d]]].mean()
                        for wt, d in zip(w, uds)))
        if a_r - hull_at(Hbs, c_r) < 1.0: continue
        key = (round(c_r, 6), round(a_r, 3))
        if key in seen: continue
        seen.add(key)
        resids.append(a_r - hull_at(Htp, c_r)); rooms.append(orc - hull_at(Hta, c_r))
    rec = {"pool": name, "lam_grid": "geomspace(1e-3,1e3,100)",
           "n_operating_points": len(resids),
           "residual_median_pp": float(np.median(resids)),
           "residual_max_pp": float(np.max(resids)),
           "room_range_pp": [float(np.min(rooms)), float(np.max(rooms))]}
    print(f"{name}: {rec['n_operating_points']} operating points  "
          f"residual median {rec['residual_median_pp']:+.2f} max {rec['residual_max_pp']:+.2f}  "
          f"room {rec['room_range_pp'][0]:+.1f}--{rec['room_range_pp'][1]:+.1f}")
    OUT.append(rec)

dst = H / "results" / "extended_lambda_grid.json"
dst.parent.mkdir(parents=True, exist_ok=True)
with open(dst, "w") as fh:
    json.dump({"records": OUT}, fh, indent=2)
print(f"wrote {dst}")
