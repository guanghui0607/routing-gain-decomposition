#!/usr/bin/env python3
"""W1 fix (AAAI review): recompute the between/within-task decomposition
EXACTLY as Proposition 1 states it -- in cost-penalized UTILITY units at a
common lambda, so every policy is evaluated at the same budget weight and
no post-hoc cost matching is needed.

At each lambda, with u_m(x) = c_m(x) - lam*w_x*cost_m(x), where
w_x = D*n_{d(x)}/N (2026-07 audit round 3: this weight makes
macro-averaging u equal  macro-accuracy - lam * query-weighted cost,
the paper's displayed objective; the earlier unweighted macro of
c - lam*cost optimized a different, macro-cost objective):
  BS_lam    = max_m  U(fixed m)                      (best fixed model by utility)
  TASK_lam  = U(train-selected best model per task)  (deployable taskpol)
  RTR_lam   = U(router argmax of predicted utility)  (realized router)
  ORC_lam   = U(per-query argmax of true utility)    (budget-DEPENDENT oracle)
Decomposition of realized gain:  RTR-BS = (TASK-BS) + (RTR-TASK)
  between-share = (TASK-BS)/(RTR-BS)
Also reports realized $/query of every policy at each lambda (reviewer Q1)
and the raw-accuracy view for continuity with the old table.
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

def macro(v, ds):
    uds = sorted(set(ds)); return np.mean([v[ds == d].mean() for d in uds]) * 100

for name, trf, tef, bcef in [
 ('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
         "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
         "router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
         "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
         "router_data/routerbench/supervised_seed42.p_te.npz")]:
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    z = np.load(H / bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)      # true test scores (fractional)
    P = np.nan_to_num(z['p_te'], nan=0.0)          # router's predicted scores
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)  # $ per query per model
    _, _, ds = _score_tables(te, models); ds = np.array(ds); N, M = C.shape
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds))

    rows = []
    print(f"\n===== {name}: Prop-1 decomposition in UTILITY units (common lambda) =====")
    print(f"{'lam':>8} {'BS_u':>7} {'TASK_u':>7} {'RTR_u':>7} {'ORC_u':>7} "
          f"{'share%':>6} | {'$bs':>6} {'$tpol':>6} {'$rtr':>6} | {'accBS':>6} {'accTP':>6} {'accR':>6}")
    wq = np.array([len(uds) * (ds == d).sum() / N for d in ds])  # D*n_d/N per query
    seen = set(); kept = []
    for lam in np.geomspace(1e-3, 50, 40):
        U = C - lam * wq[:, None] * Cq                     # size-weighted utility (see docstring)
        # BS: best fixed model by macro utility
        u_fixed = [macro(U[:, j], ds) for j in range(M)]
        jbs = int(np.argmax(u_fixed)); bs_u = u_fixed[jbs]
        # TASKPOL: train-selected per task by train utility (no test peek)
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            if mtr.sum() == 0: continue
            wd = len(uds) * (ds == d).sum() / N
            util = [Ctr[mtr, j].mean() - lam * wd * cost[j] for j in range(M)]
            tk[mte] = int(np.argmax(util))
        task_u = macro(U[np.arange(N), tk], ds)
        # ROUTER: argmax predicted utility (same rule as before)
        rp = (P - lam * wq[:, None] * Cq).argmax(1)
        rtr_u = macro(U[np.arange(N), rp], ds)
        # ORACLE at this lambda (budget-dependent, as Prop 1 defines)
        orc_u = macro(U.max(1), ds)
        gain = rtr_u - bs_u
        if gain < 1.0: continue                            # same non-trivial filter
        key = (round(bs_u, 2), round(task_u, 2), round(rtr_u, 2))
        if key in seen: continue                           # dedup repeated operating points
        seen.add(key)
        between = task_u - bs_u; within = rtr_u - task_u
        share = between / gain * 100
        # realized costs (Q1)
        c_bs = cost[jbs]; c_tp = Cq[np.arange(N), tk].mean(); c_rt = Cq[np.arange(N), rp].mean()
        # raw-acc continuity view
        a_bs = macro(C[:, jbs], ds); a_tp = macro(C[np.arange(N), tk], ds); a_rt = macro(C[np.arange(N), rp], ds)
        rows.append((gain, between, within, share, orc_u - task_u))
        print(f"{lam:8.4f} {bs_u:7.1f} {task_u:7.1f} {rtr_u:7.1f} {orc_u:7.1f} "
              f"{share:6.0f} | {c_bs:6.4f} {c_tp:6.4f} {c_rt:6.4f} | {a_bs:6.1f} {a_tp:6.1f} {a_rt:6.1f}")
    rows = np.array(rows)
    if len(rows) == 0:
        print("  (no budgets with gain>1pp)"); continue
    print(f"--- {name} summary over {len(rows)} unique non-trivial operating points ---")
    print(f"  router gain (utility)      : median {np.median(rows[:,0]):+.1f}  range [{rows[:,0].min():+.1f},{rows[:,0].max():+.1f}]")
    print(f"  between-task term          : median {np.median(rows[:,1]):+.1f}")
    print(f"  within-task residual       : median {np.median(rows[:,2]):+.1f}")
    print(f"  BETWEEN-TASK SHARE         : median {np.median(rows[:,3]):.0f}%  range [{rows[:,3].min():.0f},{rows[:,3].max():.0f}]%")
    print(f"  oracle within-task room    : median {np.median(rows[:,4]):+.1f} (utility units, ORC_lam - TASK_lam)")
