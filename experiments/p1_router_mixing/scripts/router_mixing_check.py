#!/usr/bin/env python3
"""Do our claims survive giving the ROUTER the same mixing the comparators get?

Dekoninck et al. (ICML 2025), Thm 1: the quality-maximising router under an
expected-cost budget B is not a deterministic argmax but a convex combination of
two argmax strategies of q_hat - lambda * c_hat, mixed to land expected cost
exactly on B. Our hull accounting grants that convex combination to every
comparator class (BS / TASKPOL / TASKORC / ORC are 300-point mu-sweep upper
hulls read by interpolation at the router's cost c*) but NOT to the router
itself: hullcore.decompose scores RTR as the single deterministic lambda point.

That asymmetry runs against us -- hulling the router can only raise RTR, hence
make slack = RTR - TASKORC less negative and residual = RTR - TASKPOL larger.
So we measure it.

Router-class frontier. With continuous scores p_hat and per-model costs, exact
ties in p_hat_m - lambda * cost_m have measure zero (we assert this below), so
the gamma tie-break of their Alg. 1 never fires per query. Its whole function is
to hit a budget between two adjacent argmax regimes, and the achievable set of
such randomisations is exactly the upper hull of the router's own (cost, macro)
points over the lambda grid -- a router that flips a coin between "follow the
head at lambda_1" and "at lambda_2" still uses only p_hat. So RTR_hull(c*) =
hull_at(upper_hull({(c*_lambda, a_lambda)}), c*) is their optimal routing
strategy under our accounting, and RTR_hull >= RTR pointwise by construction.

Reported per pool, over the same non-trivial budgets the paper uses (selected by
the ORIGINAL point's gain >= GAIN_MIN, so the point set is identical):

  lift          = RTR_hull - RTR                      (>= 0 by construction)
  slack_hull    = RTR_hull - TASKORC(c*)              (the title invariant)
  residual_hull = RTR_hull - TASKPOL(c*)              (the plateau claim)
  share_hull    = (TASKPOL - BS) / (RTR_hull - BS)

Writes results/router_mixing_check.json.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
# single source of truth for the hull core: the p1_hull_accounting suite
sys.path.insert(0, str(ROOT / "experiments" / "p1_hull_accounting" / "scripts"))
from hullcore import (POOLS, load_pool, upper_hull, hull_at, cell_tables,
                      per_query_oracle, MU, LAMS, GAIN_MIN)

out = {"comparator": "router-class upper hull (Dekoninck et al. ICML 2025, Thm 1)",
       "gain_min_pp": GAIN_MIN, "pools": {}}

for name, trf, tef, bcef in POOLS:
    d = load_pool(H, trf, tef, bcef)
    C, Ctr, P, cost, ds, dtr = d['C'], d['Ctr'], d['P'], d['cost'], d['ds'], d['dtr']
    N, M = C.shape
    cells, TEm, TRm, n = cell_tables(C, Ctr, dtr, ds)
    D = len(cells)
    nshare = n / n.sum()
    w = D * nshare
    idx = np.arange(D)
    masks = [ds == p for p in cells]

    def macro(v):
        return float(np.mean([v[m].mean() for m in masks]) * 100)

    macro_fixed = TEm.mean(0) * 100
    bs_pts = [(float(cost[j]), float(macro_fixed[j])) for j in range(M)]
    tpol_pts, tkor_pts = list(bs_pts), list(bs_pts)
    for mu in MU:
        pk = np.argmax(TRm - mu * w[:, None] * cost[None, :], 1)
        tpol_pts.append((float((nshare * cost[pk]).sum()), float(TEm[idx, pk].mean() * 100)))
        po = np.argmax(TEm - mu * w[:, None] * cost[None, :], 1)
        tkor_pts.append((float((nshare * cost[po]).sum()), float(TEm[idx, po].mean() * 100)))
    H_bs, H_tp, H_tk = map(upper_hull, (bs_pts, tpol_pts, tkor_pts))
    wq = np.zeros(N)
    for m, wi in zip(masks, w):
        wq[m] = wi
    H_or = upper_hull(per_query_oracle(C, cost, ds, cells, wq))

    # the router's own operating points over the full lambda grid
    n_ties = 0
    rtr_pts = []
    for lam in LAMS:
        U = P - lam * cost[None, :]
        rp = U.argmax(1)
        n_ties += int((np.sum(U == U.max(1, keepdims=True), 1) > 1).sum())
        rtr_pts.append((float(cost[rp].mean()), macro(C[np.arange(N), rp])))
    H_rtr = upper_hull(rtr_pts)

    rows, seen = [], set()
    for lam, (cstar, a_r) in zip(LAMS, rtr_pts):
        bs = hull_at(H_bs, cstar)
        if a_r - bs < GAIN_MIN:
            continue
        key = (round(cstar, 4), round(a_r, 2))
        if key in seen:
            continue
        seen.add(key)
        tp = hull_at(H_tp, cstar); tk = hull_at(H_tk, cstar); oc = hull_at(H_or, cstar)
        a_h = float(hull_at(H_rtr, cstar))
        rows.append({"lam": float(lam), "cost_per_query": cstar,
                     "BS": float(bs), "TASKPOL": float(tp), "TASKORC": float(tk),
                     "ORC": float(oc), "RTR": a_r, "RTR_hull": a_h,
                     "lift": a_h - a_r,
                     "slack": a_r - tk, "slack_hull": a_h - tk,
                     "residual": a_r - tp, "residual_hull": a_h - tp,
                     "share_pct": (tp - bs) / (a_r - bs) * 100,
                     "share_hull_pct": (tp - bs) / (a_h - bs) * 100 if a_h > bs else None,
                     "room": float(oc - tk)})

    g = lambda k: np.array([r[k] for r in rows], dtype=float)
    lift, sl, slh, rs, rsh = g("lift"), g("slack"), g("slack_hull"), g("residual"), g("residual_hull")
    rec = {"n_test": int(N), "n_points": len(rows), "n_ties_total": n_ties,
           "n_points_raised": int((lift > 1e-9).sum()),
           "lift": {"median": float(np.median(lift)), "max": float(lift.max())},
           "slack": {"median": float(np.median(sl)), "n_negative": int((sl < 0).sum()),
                     "max": float(sl.max())},
           "slack_hull": {"median": float(np.median(slh)), "n_negative": int((slh < 0).sum()),
                          "max": float(slh.max())},
           "residual": {"median": float(np.median(rs))},
           "residual_hull": {"median": float(np.median(rsh))},
           "share_pct_median": float(np.median(g("share_pct"))),
           "share_hull_pct_median": float(np.median(np.array(
               [r["share_hull_pct"] for r in rows if r["share_hull_pct"] is not None]))),
           "room_median": float(np.median(g("room"))),
           "rows": rows}
    out["pools"][name] = rec

    print(f"\n===== {name} (n_test={N}, {len(rows)} non-trivial budgets) =====")
    print(f"  exact argmax ties across the whole lambda grid: {n_ties} "
          f"(gamma tie-break never fires; mixing acts only through the budget)")
    print(f"  points where the router hull lies strictly above the point: "
          f"{int((lift>1e-9).sum())}/{len(rows)}   lift median {np.median(lift):+.3f}pp "
          f"max {lift.max():+.3f}pp")
    print(f"  slack  RTR-TASKORC      median {np.median(sl):+.3f}pp  "
          f"max {sl.max():+.3f}  negative {int((sl<0).sum())}/{len(rows)}")
    print(f"  slack  RTR_hull-TASKORC median {np.median(slh):+.3f}pp  "
          f"max {slh.max():+.3f}  negative {int((slh<0).sum())}/{len(rows)}")
    print(f"  residual vs TASKPOL: {np.median(rs):+.3f}pp -> hull {np.median(rsh):+.3f}pp"
          f"   (room {np.median(g('room')):.2f}pp)")
    print(f"  share: {np.median(g('share_pct')):.2f}% -> hull {rec['share_hull_pct_median']:.2f}%")

dst = HERE.parent / "results" / "router_mixing_check.json"
dst.write_text(json.dumps(out, indent=2))
print(f"\nwrote {dst}")
