#!/usr/bin/env python3
"""Clustered equivalence test (TOST) on the HEADLINE within-task residual.

Reviewer item 2. The paper reports a dataset-clustered CI on the headline
residual (LRB +1.7pp, [-0.2,+4.1]; RB +0.7pp, [-1.0,+1.6]) and reads it as
support for a plateau. A CI containing zero is not evidence of equivalence, and
these intervals do not exclude the +2 / +2.13pp effects the paper elsewhere
treats as the interesting magnitude. The honest options are (a) run the
equivalence test the claim needs, or (b) say the result is inconclusive at that
margin. This script runs (a) so the choice is informed by a number.

Estimand. Exactly the published one: median over qualifying budgets
(router gain > 1pp) of `router - per-task train-selected policy`, macro
accuracy, per-task cost priced lam*(D*n_d/N), 40 log-spaced lambda. This is
decomp/cost_aware_decomp.py's estimator, verified elsewhere to reproduce the
printed Table 2 row on both pools.

Two things this script does NOT change, so it stays comparable to the paper:
  * the router is the committed p_te (no retraining) -- the same predictions the
    headline number is computed from;
  * the resampling unit is the dataset, and for RB the MMLU-block variant is
    also run, mirroring decomp/hierarchical_bootstrap_ci.py.

TOST at margin delta, via the same percentile bootstrap:
    p_lo   = P(boot resid <= -delta)      [H0: resid <= -delta]
    p_hi   = P(boot resid >= +delta)      [H0: resid >= +delta]
    p_tost = max(p_lo, p_hi);  EQUIVALENT to zero within +-delta if < 0.05
equivalently: the 90% percentile interval lies inside (-delta, +delta).

Verdict per (pool, clustering, delta):
    DIFFERENT      95% CI excludes 0            -> a real effect, not a plateau
    EQUIVALENT     TOST rejects at delta        -> plateau established at delta
    INCONCLUSIVE   neither                      -> cannot claim either

Also reports, for each pool, the smallest delta at which equivalence would hold
(delta*), which is the number to quote if the answer is "inconclusive at 2pp":
it says how wide a margin the data DO support.

Pure local computation on committed data. Touches no tex.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl   # noqa: E402

B = 2000
LAMS = np.geomspace(1e-3, 50, 40)
DELTAS = [1.0, 2.0, 3.0]
SEED = 42

POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
     "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
     "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]


def per_dataset_tables(tr, te, z):
    """Precompute the per-(lambda, dataset) quantities the bootstrap resamples.

    Resampling datasets means recombining these rows, so they are computed once.
    Mirrors hierarchical_bootstrap_ci.py exactly."""
    models = [str(m) for m in z["models"]]
    C = np.nan_to_num(z["te_score"], nan=0.0)
    P = np.nan_to_num(z["p_te"], nan=0.0)
    cost = np.nan_to_num(z["cost_by_m"], nan=0.0)
    _, _, ds = _score_tables(te, models)
    ds = np.array([str(d) for d in ds])
    s_tr, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(s_tr, nan=0.0)
    dtr = np.array([str(d) for d in dtr])
    N, M = C.shape
    Cq = np.tile(cost, (N, 1))
    uds = sorted(set(ds))
    D = len(uds)
    n_d = np.array([(ds == d).sum() for d in uds], dtype=float)

    # per-model per-dataset accuracy (the discrete best-single comparator's input)
    s_dj = np.stack([[C[ds == d, j].mean() for j in range(M)] for d in uds])
    r_sd = np.zeros((len(LAMS), D))     # router accuracy per dataset
    rc_d = np.zeros((len(LAMS), D))     # router realized cost per dataset
    t_sd = np.zeros((len(LAMS), D))     # per-task policy accuracy per dataset
    for li, lam in enumerate(LAMS):
        rp = (P - lam * Cq).argmax(1)
        for k, d in enumerate(uds):
            m = ds == d
            r_sd[li, k] = C[np.where(m)[0], rp[m]].mean()
            rc_d[li, k] = cost[rp[m]].mean()
            mtr = dtr == d
            if mtr.sum() == 0:
                t_sd[li, k] = np.nan
                continue
            w = D * n_d[k] / N
            util = [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]
            t_sd[li, k] = C[m, int(np.argmax(util))].mean()
    return dict(s_dj=s_dj, r_sd=r_sd, rc_d=rc_d, t_sd=t_sd, cost=cost,
                n_d=n_d, uds=uds, M=M)


def resid(T, idx, thr=1.0):
    """Median over qualifying cells of (router - per-task policy), in pp."""
    w = T["n_d"][idx]
    res = []
    for li in range(len(LAMS)):
        ra = 100 * T["r_sd"][li, idx].mean()
        rc = (T["rc_d"][li, idx] * w).sum() / w.sum()
        cand = [100 * T["s_dj"][idx, j].mean() for j in range(T["M"])
                if T["cost"][j] <= rc + 1e-12]
        if not cand:
            continue
        gain = ra - max(cand)
        if gain < thr:
            continue
        res.append(ra - 100 * np.nanmean(T["t_sd"][li, idx]))
    return np.median(res) if res else np.nan


def tost(boot, delta):
    p_lo = float(np.mean(boot <= -delta))
    p_hi = float(np.mean(boot >= +delta))
    return max(p_lo, p_hi), p_lo, p_hi


def main():
    out = {}
    for name, trf, tef, bcef in POOLS:
        tr = _load_jsonl(H / trf)
        te = _load_jsonl(H / tef)
        z = np.load(H / bcef, allow_pickle=True)
        T = per_dataset_tables(tr, te, z)
        uds = T["uds"]
        D = len(uds)

        # clustering schemes. "dataset" is the paper's; "mmlu_block" collapses
        # RB's 57 MMLU subjects into one resampling unit (they share a format
        # and a dominant model, so treating them as 57 clusters is optimistic).
        schemes = {"dataset": [np.array([i]) for i in range(D)]}
        mmlu = np.array([i for i, d in enumerate(uds)
                         if d.lower().startswith("mmlu-")], dtype=int)
        if len(mmlu) > 1:
            other = [np.array([i]) for i in range(D) if i not in set(mmlu.tolist())]
            schemes["mmlu_block"] = other + [mmlu]

        out[name] = {}
        point = resid(T, np.arange(D))
        for sname, blocks in schemes.items():
            rng = np.random.RandomState(SEED)
            nb = len(blocks)
            boot = []
            for _ in range(B):
                idx = []
                for j in rng.randint(0, nb, nb):
                    blk = blocks[j]
                    if len(blk) > 1:       # resample within the MMLU block too
                        idx.extend(rng.choice(blk, len(blk), replace=True).tolist())
                    else:
                        idx.extend(blk.tolist())
                r = resid(T, np.array(idx))
                if not np.isnan(r):
                    boot.append(r)
            boot = np.array(boot)
            lo95, hi95 = np.percentile(boot, [2.5, 97.5])
            lo90, hi90 = np.percentile(boot, [5, 95])
            different = lo95 > 0 or hi95 < 0

            # delta* = smallest margin at which TOST would reject = the tighter
            # of the two 90% bounds' distances from zero.
            dstar = float(max(abs(lo90), abs(hi90)))

            rows = {}
            for dl in DELTAS:
                p, p_lo, p_hi = tost(boot, dl)
                verdict = ("DIFFERENT" if different else
                           "EQUIVALENT" if p < 0.05 else "INCONCLUSIVE")
                rows[str(dl)] = dict(p_tost=p, p_lo=p_lo, p_hi=p_hi,
                                     verdict=verdict)
            out[name][sname] = dict(
                n_blocks=int(nb), B=int(len(boot)), point=float(point),
                ci95=[float(lo95), float(hi95)], ci90=[float(lo90), float(hi90)],
                delta_star=dstar, tost=rows)

            print(f"\n===== {name} / clustering={sname} "
                  f"({nb} units, B={len(boot)}) =====")
            print(f"  residual point      : {point:+.2f}pp")
            print(f"  95% CI              : [{lo95:+.2f}, {hi95:+.2f}]pp"
                  f"   -> {'excludes' if different else 'contains'} 0")
            print(f"  90% CI (TOST)       : [{lo90:+.2f}, {hi90:+.2f}]pp")
            print(f"  delta*              : {dstar:.2f}pp "
                  f"(smallest margin the data support)")
            for dl in DELTAS:
                r = rows[str(dl)]
                print(f"  TOST delta={dl:.1f}pp   : p={r['p_tost']:.4f}  "
                      f"-> {r['verdict']}")

    dest = H / "results" / "headline_resid_tost.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
