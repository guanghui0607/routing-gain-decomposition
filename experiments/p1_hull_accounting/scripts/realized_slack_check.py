#!/usr/bin/env python3
"""Is `RTR < TASKORC` accounting-invariant? (retitle prerequisite)

The hull suite establishes `slack = RTR - TASKORC(c*) < 0` at every non-trivial
budget on the hull accounting. The retitled paper claims the fact holds
regardless of accounting, so this script computes the REALIZED-cost analogue,
mirroring decomp/cost_aware_decomp.py: discrete comparators at the router's own
realized cost, no hulls, no mixing.

  BS(c*)   = best fixed model with cost <= c*                (discrete)
  TASKORC  = per-task TEST-selected model maximizing
             cell_mean_acc - lam * (D * n_d / N) * cost      (label-reading)
  slack    = RTR - TASKORC

Budgets with gain = RTR - BS(c*) < 1pp are dropped, as everywhere else.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
sys.path.insert(0, str(HERE))
from hullcore import POOLS, load_pool, LAMS, GAIN_MIN

out = {"accounting": "realized (discrete, no mixing)", "gain_min_pp": GAIN_MIN, "pools": {}}
for name, trf, tef, bcef in POOLS:
    d = load_pool(H, trf, tef, bcef)
    C, Ctr, P, cost, ds, dtr = d['C'], d['Ctr'], d['P'], d['cost'], d['ds'], d['dtr']
    N, M = C.shape
    uds = sorted(set(ds)); D = len(uds)
    masks = [ds == u for u in uds]
    n_d = np.array([m.sum() for m in masks], dtype=float)

    def macro(v):
        return float(np.mean([v[m].mean() for m in masks]) * 100)

    rows = []
    for lam in LAMS:
        rp = (P - lam * cost[None, :]).argmax(1)
        c_star = float(cost[rp].mean())
        a_r = macro(C[np.arange(N), rp])
        cand = [macro(C[:, j]) for j in range(M) if cost[j] <= c_star + 1e-12]
        if not cand:
            continue
        bs = max(cand)
        gain = a_r - bs
        if gain < GAIN_MIN:
            continue
        to = np.zeros(N, dtype=int)
        tp = np.zeros(N, dtype=int)
        for k, u in enumerate(uds):
            m = masks[k]; mtr = dtr == u
            w = D * n_d[k] / N
            to[m] = int(np.argmax([C[m, j].mean() - lam * w * cost[j] for j in range(M)]))
            if mtr.sum():
                tp[m] = int(np.argmax([Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
        a_to = macro(C[np.arange(N), to]); a_tp = macro(C[np.arange(N), tp])
        rows.append({"lam": float(lam), "cost_per_query": c_star, "BS": bs, "RTR": a_r,
                     "TASKPOL": a_tp, "TASKORC": a_to, "gain": gain,
                     "slack_vs_taskorc": a_r - a_to,
                     "residual_vs_taskpol": a_r - a_tp,
                     "orphan_gap": a_to - a_tp})
    sl = np.array([r["slack_vs_taskorc"] for r in rows])
    rs = np.array([r["residual_vs_taskpol"] for r in rows])
    og = np.array([r["orphan_gap"] for r in rows])
    out["pools"][name] = {"n_points": len(rows),
                          "slack": {"median": float(np.median(sl)), "max": float(sl.max()),
                                    "min": float(sl.min()),
                                    "n_negative": int((sl < 0).sum())},
                          "residual_vs_taskpol": {"median": float(np.median(rs))},
                          "orphan_gap": {"median": float(np.median(og))},
                          "rows": rows}
    print(f"{name}: {len(rows)} non-trivial budgets | slack RTR-TASKORC median "
          f"{np.median(sl):+.2f}pp  max {sl.max():+.2f}  min {sl.min():+.2f}  "
          f"negative at {int((sl<0).sum())}/{len(rows)} | residual vs TASKPOL median "
          f"{np.median(rs):+.2f}pp | orphan gap TASKORC-TASKPOL median {np.median(og):+.2f}pp")

dst = HERE.parent / "results" / "realized_slack_check.json"
dst.write_text(json.dumps(out, indent=2))
print(f"wrote {dst}")
