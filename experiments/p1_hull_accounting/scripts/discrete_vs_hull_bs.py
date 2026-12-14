#!/usr/bin/env python3
"""How much of a router's reported gain does a query-blind random mixture already get?

The paper prints two gains against two different best-single baselines:

  RTR - BS_discrete   +11.6pp LRB / +14.5pp RB   (realized-cost accounting, 40 pts)
  RTR - BS_hull       + 5.3pp LRB / + 1.8pp RB   (hull accounting, 31 / 17 pts)

The tempting one-liner -- "(14.5-1.8)/14.5 = 87% of the celebrated gain is a
query-blind mixture" -- divides across TWO accountings on TWO budget grids, which
is exactly the class of mistake this paper accuses others of. This script computes
the quantity properly instead: at each router operating point on ONE grid, price

  BS_disc(c*) = max{ macro acc of fixed model j : cost_j <= c* }   (affordable model)
  BS_hull(c*) = the mixing hull over the same fixed models at c*
  RTR(c*)     = the router

and report the per-budget ratio

  mixture share = (BS_hull - BS_disc) / (RTR - BS_disc),

i.e. the fraction of the router's reported gain over a discrete single model that
is already delivered by mixing two price tiers with no query conditioning. We
report the MEDIAN OF RATIOS, not the ratio of medians, matching the convention
already used elsewhere in the appendix for gain ratios.

Everything comes from hullcore.py -- the same core the headline hull rows come
from -- so BS_hull and RTR here are the published columns, not a reimplementation.

Run on EC2. Writes results/discrete_vs_hull_bs.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
sys.path.insert(0, str(HERE))
from hullcore import (  # noqa: E402
    POOLS, load_pool, upper_hull, hull_at, MU, LAMS, GAIN_MIN,
)

OUT = {"accounting": "hull grid (one accounting, one budget grid)",
       "ratio_convention": "median of per-budget ratios",
       "pools": {}}

for name, trf, tef, bcef in POOLS:
    d = load_pool(str(H), trf, tef, bcef)
    C, P, cost, ds = d["C"], d["P"], d["cost"], d["ds"]
    N, M = C.shape
    uds = sorted(set(ds))
    masks = [ds == u for u in uds]

    # fixed-model points: (cost_j, macro accuracy_j) -- identical to hullcore
    macro_fixed = np.stack([C[m].mean(0) for m in masks]).mean(0) * 100
    bs_pts = [(float(cost[j]), float(macro_fixed[j])) for j in range(M)]
    H_bs = upper_hull(bs_pts)

    def bs_discrete(c):
        """Best FIXED model the budget can afford. A single model priced above c*
        is not an option, so the discrete baseline is a max over affordable models
        (this is what the realized-cost accounting compares the router against)."""
        aff = [macro_fixed[j] for j in range(M) if cost[j] <= c + 1e-12]
        return float(max(aff)) if aff else float(macro_fixed[int(np.argmin(cost))])

    rows, seen = [], set()
    for lam in LAMS:
        rp = (P - lam * cost[None, :]).argmax(1)
        cstar = float(cost[rp].mean())
        rtr = float(np.mean([C[np.where(m)[0], rp[m]].mean() for m in masks]) * 100)
        bh = float(hull_at(H_bs, cstar))
        bd = bs_discrete(cstar)
        if rtr - bh < GAIN_MIN:          # same admission rule as the headline rows
            continue
        key = (round(cstar, 4), round(rtr, 2))
        if key in seen:
            continue
        seen.add(key)
        gain_disc = rtr - bd
        rows.append({"lam": float(lam), "cost_per_query": cstar,
                     "RTR": rtr, "BS_hull": bh, "BS_discrete": bd,
                     "gain_vs_discrete": gain_disc,
                     "gain_vs_hull": rtr - bh,
                     "mixture_share_pct": (float((bh - bd) / gain_disc * 100)
                                           if gain_disc > 0 else None)})

    sh = [r["mixture_share_pct"] for r in rows if r["mixture_share_pct"] is not None]
    gd = [r["gain_vs_discrete"] for r in rows]
    gh = [r["gain_vs_hull"] for r in rows]
    OUT["pools"][name] = {
        "n_budgets": len(rows),
        "n_budgets_with_positive_discrete_gain": len(sh),
        "median_gain_vs_discrete": float(np.median(gd)),
        "median_gain_vs_hull": float(np.median(gh)),
        "median_mixture_share_pct": float(np.median(sh)) if sh else None,
        "mixture_share_pct_range": [float(min(sh)), float(max(sh))] if sh else None,
        "naive_ratio_of_medians_pct": float(
            (np.median(gd) - np.median(gh)) / np.median(gd) * 100),
        "rows": rows,
    }
    p = OUT["pools"][name]
    print(f"== {name}: {p['n_budgets']} hull budgets  "
          f"median gain vs discrete {p['median_gain_vs_discrete']:+.2f}pp, "
          f"vs hull {p['median_gain_vs_hull']:+.2f}pp")
    print(f"   mixture share: median {p['median_mixture_share_pct']:.1f}% "
          f"(range {p['mixture_share_pct_range'][0]:.1f}-"
          f"{p['mixture_share_pct_range'][1]:.1f}%)  "
          f"[naive ratio-of-medians would say "
          f"{p['naive_ratio_of_medians_pct']:.1f}%]")

dst = HERE.parent / "results" / "discrete_vs_hull_bs.json"
dst.parent.mkdir(parents=True, exist_ok=True)
dst.write_text(json.dumps(OUT, indent=2))
print(f"wrote {dst}")
