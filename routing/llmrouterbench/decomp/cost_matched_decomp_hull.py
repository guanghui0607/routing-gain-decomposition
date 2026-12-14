#!/usr/bin/env python3
"""W1 fix, reviewer-specified construction: breakpoint-dense (300-point mu
sweep) cost matching via convex hull.

Every policy class is represented by its achievable (cost, macro-acc) frontier
with randomized mixing allowed (upper concave envelope = convex hull top).
At each router operating point (lambda -> realized cost c*, accuracy a_r):

  BS(c*)    = hull over FIXED models, evaluated at cost c*
  TPOL(c*)  = hull over train-selected PER-TASK policies (mu sweep), at c*
  TASK(c*)  = hull over test-selected  per-task policies (oracle task), at c*
  ORC(c*)   = hull over per-query oracle policies (mu sweep), at c*

Decomposition at the router's own realized cost:
  gain = a_r - BS(c*);  between = TPOL(c*) - BS(c*);  within = a_r - TPOL(c*)
  share = between/gain; oracle within room = ORC(c*) - TASK(c*)

This is the fixed-budget instantiation of Prop 1 the review asks for (Q1/W1).
"""
import json, os, sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

def macro(v, ds, uds):
    return np.mean([v[ds == d].mean() for d in uds]) * 100

def upper_hull(points):
    """Upper concave envelope of (cost, acc) points; returns (xs, ys) sorted by cost."""
    pts = sorted(set(points))
    if len(pts) == 1: return list(pts)
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            # remove hull[-1] if it is below the segment hull[-2]->p (non-concave)
            if (x2 - x1) * (p[1] - y1) - (p[0] - x1) * (y2 - y1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    # keep only the non-decreasing-acc prefix envelope: acc at cost c = max acc with cost<=c, mixing allowed
    return hull

def hull_at(hull, c):
    """Best achievable acc at mean cost exactly c (mixing allowed, money can be left unspent)."""
    xs = [p[0] for p in hull]; ys = [p[1] for p in hull]
    if c <= xs[0]:  return ys[0] if c >= xs[0] - 1e-15 else -np.inf
    if c >= xs[-1]: return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))

# Budget points where the router's edge over cost-matched BS is below this are
# dropped: the share is numerically unstable when the denominator ~ 0. Override
# with HULL_GAIN_MIN to audit the filter's effect.
GAIN_MIN = float(os.environ.get("HULL_GAIN_MIN", "1.0"))
SUF = "" if GAIN_MIN == 1.0 else f"_gmin{GAIN_MIN:g}"
MU = np.geomspace(1e-4, 1e4, 300)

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

    # --- policy-class frontiers ---
    bs_pts = [(float(cost[j]), macro(C[:, j], ds, uds)) for j in range(M)]

    tpol_pts, task_pts, orc_pts = list(bs_pts), list(bs_pts), []
    # 2026-07 audit fix (meta-review F1): the displayed objective is
    # macro accuracy vs QUERY-weighted mean cost, so the per-dataset
    # selection must weight cost by D*(n_d/N) — a uniform mu*cost[j]
    # optimizes macro-cost instead and misprices large/small datasets.
    D = len(uds)
    nshare = {d: (ds == d).sum() / N for d in uds}
    # per-query weight vector: w_x = D*n_{d(x)}/N (same objective for ALL
    # policy classes incl. the per-query oracle — 2026-07 audit round 2:
    # the oracle sweep previously used unweighted mu*Cq, inconsistent
    # with the size-weighted tk/to selections above)
    wq = np.array([D * nshare[d] for d in ds])
    for mu in MU:
        tk = np.zeros(N, dtype=int); to = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            w = D * nshare[d]
            if mtr.sum():
                tk[mte] = int(np.argmax([Ctr[mtr, j].mean() - mu * w * cost[j] for j in range(M)]))
            to[mte] = int(np.argmax([C[mte, j].mean() - mu * w * cost[j] for j in range(M)]))
        tpol_pts.append((float(Cq[np.arange(N), tk].mean()), macro(C[np.arange(N), tk], ds, uds)))
        task_pts.append((float(Cq[np.arange(N), to].mean()), macro(C[np.arange(N), to], ds, uds)))
        op = (C - mu * wq[:, None] * Cq).argmax(1)
        orc_pts.append((float(Cq[np.arange(N), op].mean()), macro(C[np.arange(N), op], ds, uds)))

    H_bs, H_tp, H_tk, H_or = map(upper_hull, (bs_pts, tpol_pts, task_pts, orc_pts))

    rows = []; seen = set(); dump = []
    print(f"\n===== {name}: cost-matched decomposition (hull construction, 300-point mu sweep) =====")
    print(f"{'lam':>8} {'$/q':>7} {'BS(c*)':>7} {'TP(c*)':>7} {'RTR':>6} {'ORC(c*)':>7} {'share%':>6} {'within':>7} {'orcRoom':>7}")
    for lam in np.geomspace(1e-3, 50, 40):
        rp = (P - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(N), rp].mean()); a_r = macro(C[np.arange(N), rp], ds, uds)
        bs = hull_at(H_bs, cstar); tp = hull_at(H_tp, cstar)
        tk_ = hull_at(H_tk, cstar); oc = hull_at(H_or, cstar)
        gain = a_r - bs
        if gain < GAIN_MIN: continue
        key = (round(cstar, 4), round(a_r, 2))
        if key in seen: continue                # dedup repeated operating points
        seen.add(key)
        between = tp - bs; within = a_r - tp; share = between / gain * 100
        rows.append((gain, between, within, share, oc - tk_))
        dump.append({"lam": float(lam), "cost_per_query": cstar,
                     "BS": float(bs), "TASKPOL": float(tp), "RTR": float(a_r),
                     "TASKORC": float(tk_), "ORC": float(oc),
                     "gain": float(gain), "between": float(between),
                     "residual": float(within), "share_pct": float(share),
                     "room": float(oc - tk_)})
        print(f"{lam:8.4f} {cstar:7.4f} {bs:7.1f} {tp:7.1f} {a_r:6.1f} {oc:7.1f} {share:6.0f} {within:+7.1f} {oc-tk_:+7.1f}")
    rows = np.array(rows)
    if not len(rows): print("  (no non-trivial budgets)"); continue
    print(f"--- {name} summary over {len(rows)} unique non-trivial operating points (gain>1pp) ---")
    print(f"  router gain vs cost-matched BS : median {np.median(rows[:,0]):+.1f}pp  range [{rows[:,0].min():+.1f},{rows[:,0].max():+.1f}]")
    print(f"  between-task (TPOL-BS)         : median {np.median(rows[:,1]):+.1f}pp")
    print(f"  within-task residual (RTR-TPOL): median {np.median(rows[:,2]):+.1f}pp  range [{rows[:,2].min():+.1f},{rows[:,2].max():+.1f}]")
    print(f"  BETWEEN SHARE                  : median {np.median(rows[:,3]):.0f}%  range [{rows[:,3].min():.0f},{rows[:,3].max():.0f}]%")
    print(f"  oracle within room (ORC-TASK)@c*: median {np.median(rows[:,4]):+.1f}pp")
    out = {"pool": name, "n_points": len(rows), "rows": dump,
           "median": {"gain": float(np.median(rows[:, 0])),
                      "between": float(np.median(rows[:, 1])),
                      "residual": float(np.median(rows[:, 2])),
                      "share_pct": float(np.median(rows[:, 3])),
                      "room": float(np.median(rows[:, 4]))},
           "range": {"residual": [float(rows[:, 2].min()), float(rows[:, 2].max())],
                     "share_pct": [float(rows[:, 3].min()), float(rows[:, 3].max())],
                     "room": [float(rows[:, 4].min()), float(rows[:, 4].max())]}}
    dst = H / "results" / f"hull_rows_{name.lower()}{SUF}.json"
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(out, indent=2))
    print(f"  wrote {dst.relative_to(H)}")
