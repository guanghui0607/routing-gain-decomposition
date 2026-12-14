#!/usr/bin/env python3
"""Reviewer round 4: print the within-task residual under every estimator x pool
x accounting the paper commits, in one place.

Why. The main text says "three estimators of that remainder are committed".
That phrasing conflates two different things, and this script separates them:

  * two POINT estimators over budgets -- median (the headline) and plain mean;
  * three INTERVAL constructions on the mean -- dataset-clustered bootstrap,
    two-way cluster bootstrap, crossed random effects (random_effects_resid.py).

On a balanced budget x dataset grid the crossed random-effects grand mean IS the
plain mean; only its interval differs. So there are 2 points, not 3.

And two accountings:
  * realized cost -- macro accuracy vs query-weighted $/query at each lambda,
    per-task cost priced at lambda*(D*n_d/N) (cost_aware_decomp.py protocol);
  * mixing hull -- every policy class read on its own exactly-enumerated upper
    hull at the router's own $/query (exact_hull_decomp.py; the headline
    accounting for Table 1). Read from the committed hull_rows_{lrb,rb}.json.

Emits results/resid_estimator_grid.json.
"""
import json, sys
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

LAMS = np.geomspace(1e-3, 50, 40)
POOLS = [('LRB', "baselines/AvengersPro/data/seed42_split0.7",
          "router_data/supervised_pca96_seed42.p_te.npz", "hull_rows_lrb.json"),
         ('RB', "baselines/RouterBench/data/seed42_split0.7",
          "router_data/routerbench/supervised_seed42.p_te.npz", "hull_rows_rb.json")]


def realized_cells(base, bcef):
    """(B x D) per-(budget, dataset) residual RTR - TASKPOL, realized accounting.
    Identical construction to random_effects_resid.py::run."""
    tr = _load_jsonl(H / base / "train.jsonl"); te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0)
    dtr = np.array(dtr); N, M = C.shape
    uds = sorted(set(ds)); D = len(uds); Cq = np.tile(cost, (N, 1))
    masks = {d: (ds == d) for d in uds}
    rows_r, rows_t = [], []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = float(np.mean([C[masks[d], :][np.arange(masks[d].sum()), rp[masks[d]]].mean()
                            for d in uds]) * 100)
        cand = [float(np.mean([C[masks[d], j].mean() for d in uds]) * 100)
                for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
        if not cand or ra - max(cand) < 1.0: continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d
            if not mtr.sum(): continue
            w = D * masks[d].sum() / N
            tk[masks[d]] = int(np.argmax([Ctr[mtr, j].mean() - lam * w * cost[j]
                                          for j in range(M)]))
        rows_r.append([C[masks[d], :][np.arange(masks[d].sum()), rp[masks[d]]].mean() * 100
                       for d in uds])
        rows_t.append([C[masks[d], :][np.arange(masks[d].sum()), tk[masks[d]]].mean() * 100
                       for d in uds])
    return np.array(rows_r) - np.array(rows_t)


OUT = []
for name, base, bcef, hullf in POOLS:
    Y = realized_cells(base, bcef)                 # (B x D)
    per_budget = Y.mean(1)                         # macro residual at each budget
    hull = [r['residual'] for r in
            json.load(open(H / "results" / hullf))['rows']]
    rec = {"pool": name,
           "realized": {"n_budgets": int(Y.shape[0]), "n_datasets": int(Y.shape[1]),
                        "median_over_budgets": float(np.median(per_budget)),
                        "mean_over_budgets": float(per_budget.mean()),
                        "crossed_re_grand_mean": float(Y.mean()),
                        "min": float(per_budget.min()), "max": float(per_budget.max())},
           "hull": {"n_points": len(hull),
                    "median_over_budgets": float(np.median(hull)),
                    "mean_over_budgets": float(np.mean(hull)),
                    "min": float(np.min(hull)), "max": float(np.max(hull))}}
    OUT.append(rec)
    for acc in ("realized", "hull"):
        r = rec[acc]
        print(f"{name:4s} {acc:8s} n={r.get('n_budgets', r.get('n_points')):3d}  "
              f"median {r['median_over_budgets']:+.3f}  mean {r['mean_over_budgets']:+.3f}  "
              f"range [{r['min']:+.3f},{r['max']:+.3f}]"
              + (f"  crossedRE-mean {r['crossed_re_grand_mean']:+.3f}"
                 if acc == "realized" else ""))

dst = H / "results" / "resid_estimator_grid.json"
with open(dst, "w") as fh:
    json.dump({"statistic": "within-task residual RTR - TASKPOL, pp",
               "note": "on a balanced grid the crossed-RE grand mean equals the "
                       "plain mean over budgets; only the interval differs",
               "records": OUT}, fh, indent=2)
print(f"wrote {dst}")
