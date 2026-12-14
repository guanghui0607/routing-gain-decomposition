#!/usr/bin/env python3
"""Common-lambda (utility-unit) accounting, reported alongside realized-cost
and fixed-budget hull (reviewer round 6: "report common-lambda, realized-cost,
and fixed-budget estimates together" -- all three reviewers independently
cited an approx. 46-52% LRB between-task share as evidence against the
64-86% headline).

At a common lambda every policy is scored by the same scalar utility
  U(policy) = macro_t E_{x|t}[ c_{policy(x)} - lambda * w_x * cost_{policy(x)} ]
so no cost matching is needed: the budget enters the objective, not a
constraint. This is the cleanest accounting in principle. The difficulty is
w_x, the weight that makes macro-averaged utility equal the paper's displayed
objective (macro accuracy - lambda * query-weighted $/query):

  w_x = D * n_{d(x)} / N     -- depends on x's DATASET LABEL.

A per-task policy may use it (it is already given the task partition), but a
ROUTER may not: the paper's premise is that task metadata is withheld at
routing time. So there are exactly two ways to score the router, and we
report both rather than picking one:

  (A) WEIGHTED router   -- the router's selection is also priced at
      lambda*w_x*cost, i.e. all policies share one objective exactly. This is
      the apples-to-apples comparison, but it hands the router each test
      query's dataset label through w_x. LABEL-LEAKING, and in the router's
      favour.
  (B) UNWEIGHTED router -- the router is priced at lambda*cost, the only cost
      it can compute from the query alone. LABEL-CLEAN, but the router and
      the comparators are then optimizing slightly different objectives.

Neither is strictly better; (A) is comparable-but-leaky and (B) is
clean-but-mismatched, which is why the paper leads with realized-cost and
hull and reports this as a third accounting.

Also reports, per pool: the number of qualifying budget cells (gain>1pp),
since a share median over very few cells is not readable, and a
dataset-clustered bootstrap on the reported share and residual.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402

POOLS = [
    ('LRB', "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ('RB', "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]
LAMS = np.geomspace(1e-3, 50, 40)
BOOT = 2000


def macro(v, ds, uds):
    return float(np.mean([v[ds == d].mean() for d in uds]) * 100)


def run(name, base, bcef):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bcef, allow_pickle=True)
    models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models)
    ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(str_, nan=0.0)
    dtr = np.array(dtr)
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    Cq = np.tile(cost, (N, 1))
    wq = np.array([D * (ds == d).sum() / N for d in ds])   # label-dependent

    out = {}
    for tag, router_weighted in [("A_weighted_leaky", True),
                                 ("B_unweighted_clean", False)]:
        rows = []
        # per-(lam,dataset) utility means, for the clustered bootstrap
        T_r, T_t, T_b = [], [], []
        for lam in LAMS:
            U = C - lam * wq[:, None] * Cq          # utility, comparator side
            # best fixed model by utility
            bs_j = int(np.argmax([macro(U[:, j], ds, uds) for j in range(M)]))
            bs_u = macro(U[:, bs_j], ds, uds)
            # train-selected per-task policy
            tk = np.zeros(N, dtype=int)
            for d in uds:
                mtr, mte = dtr == d, ds == d
                if not mtr.sum():
                    continue
                wd = D * mte.sum() / N
                tk[mte] = int(np.argmax(
                    [Ctr[mtr, j].mean() - lam * wd * cost[j] for j in range(M)]))
            tk_u = macro(U[np.arange(N), tk], ds, uds)
            # router: weighted (leaky) or unweighted (clean) cost term
            pen = lam * (wq[:, None] * Cq if router_weighted else Cq)
            rp = (P - pen).argmax(1)
            # ALWAYS scored on the common utility U, whatever it selected on
            rtr_u = macro(U[np.arange(N), rp], ds, uds)
            gain = rtr_u - bs_u
            if gain < 1.0:
                continue
            rows.append((gain, tk_u - bs_u, rtr_u - tk_u,
                         (tk_u - bs_u) / gain * 100))
            T_r.append([U[(ds == d), :][np.arange((ds == d).sum()),
                        rp[ds == d]].mean() for d in uds])
            T_t.append([U[(ds == d), :][np.arange((ds == d).sum()),
                        tk[ds == d]].mean() for d in uds])
            T_b.append([U[ds == d, bs_j].mean() for d in uds])
        R = np.array(rows)
        print(f"\n-- {name} / {tag}: {len(R)}/{len(LAMS)} cells with gain>1pp")
        if not len(R):
            print("   too few cells to read a median")
            out[tag] = dict(n_cells=0)
            continue
        print(f"   gain (utility units)  median {np.median(R[:,0]):+.2f}")
        print(f"   between-task term     median {np.median(R[:,1]):+.2f}")
        print(f"   WITHIN residual       median {np.median(R[:,2]):+.2f}  "
              f"range [{R[:,2].min():+.2f},{R[:,2].max():+.2f}]")
        print(f"   BETWEEN SHARE         median {np.median(R[:,3]):.1f}%  "
              f"range [{R[:,3].min():.0f},{R[:,3].max():.0f}]%")
        rec = dict(n_cells=len(R), gain=float(np.median(R[:, 0])),
                   between=float(np.median(R[:, 1])),
                   resid=float(np.median(R[:, 2])),
                   share=float(np.median(R[:, 3])),
                   resid_min=float(R[:, 2].min()), resid_max=float(R[:, 2].max()),
                   share_min=float(R[:, 3].min()), share_max=float(R[:, 3].max()))
        if len(R) >= 2:
            Tr, Tt, Tb = np.array(T_r) * 100, np.array(T_t) * 100, np.array(T_b) * 100
            rng = np.random.RandomState(42)
            sh, rs = [], []
            for _ in range(BOOT):
                idx = rng.randint(0, D, D)
                r, t, b = Tr[:, idx].mean(1), Tt[:, idx].mean(1), Tb[:, idx].mean(1)
                g = r - b
                # 2026-07: match the point estimator's cell filter exactly
                # (gain > 1.0pp above); a 1e-9 threshold admitted cells the
                # point estimate drops, so the CI was for a different estimand.
                ok = g > 1.0
                if not ok.any():
                    continue
                sh.append(np.median((t[ok] - b[ok]) / g[ok]) * 100)
                rs.append(np.median((r - t)[ok]))
            f = lambda a: (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))
            rec['share_ci'] = f(np.array(sh))
            rec['resid_ci'] = f(np.array(rs))
            print(f"   share 95% CI [{rec['share_ci'][0]:.0f},{rec['share_ci'][1]:.0f}]%"
                  f"   resid 95% CI [{rec['resid_ci'][0]:+.2f},{rec['resid_ci'][1]:+.2f}]")
        out[tag] = rec
    return out


def main():
    all_out = {}
    for name, base, bcef in POOLS:
        print(f"\n===== {name}: common-lambda (utility-unit) accounting =====")
        all_out[name] = run(name, base, bcef)
    p = H / "results" / "common_lambda_decomp.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(all_out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
