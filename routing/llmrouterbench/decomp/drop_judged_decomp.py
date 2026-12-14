#!/usr/bin/env python3
"""Grader-robustness of the decomposition (reviewer round-3 item 12, 2nd clause):
does the between-/within-task split survive dropping the LLM-judged datasets?

Two of LRB's ten datasets are graded by an LLM judge rather than exact match
(`simpleqa`, `hle`), and together they are 1946 of 3738 test queries --- over
half the pool. If judge noise or judge bias manufactured the split, removing
them should change it. App. resample already concedes that the repeated-
generation control (run on the two exact-match datasets) understates grader
noise on the judged ones; this closes that gap from the other side by removing
them entirely.

Conditions (LRB; RB is exact-match/threshold-graded throughout, reported as a
reference row):
  all10             every dataset (reproduces Table costdecomp)
  drop_judged       minus simpleqa, hle  <- the row the reviewer asked for
  autograded_only   keep only mechanically-graded datasets (aime, gpqa,
                    livecodebench, livemathbench, mmlupro, swe-bench),
                    i.e. also drop arenahard and tau2 whose grading involves
                    model-based comparison. Stricter than asked.

Dropping datasets changes the macro average (fewer groups) and the per-group
price weight w = lambda*(D*n_d/N) recomputes accordingly --- both are handled by
restricting rows and recomputing D and n_d, not by reweighting after the fact.
Everything else is identical to decomp/cost_aware_decomp.py.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402

LAMS = np.geomspace(1e-3, 50, 40)
MIN_GAIN = 1.0

JUDGED = {"simpleqa", "hle"}
MODEL_GRADED = {"arenahard", "tau2"}

POOLS = [
    ('LRB', "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ('RB', "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]


def macro(v, ds, uds):
    return float(np.mean([v[ds == d].mean() for d in uds]) * 100)


def decompose(C, P, Ctr, cost, ds, dtr, keep):
    """Decomposition restricted to datasets in `keep`. Rows are subset first,
    so D, n_d and the macro average are all computed on the kept datasets."""
    mte = np.isin(ds, list(keep))
    mtr = np.isin(dtr, list(keep))
    C, P, ds = C[mte], P[mte], ds[mte]
    Ctr, dtr = Ctr[mtr], dtr[mtr]
    uds = sorted(set(ds))
    N, M = C.shape
    D = len(uds)
    Cq = np.tile(cost, (N, 1))
    n_d = {d: (ds == d).sum() for d in uds}
    rows = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = macro(C[np.arange(N), rp], ds, uds)
        cand = [macro(C[:, j], ds, uds) for j in range(M)
                if Cq[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        bsa = max(cand)
        gain = ra - bsa
        if gain < MIN_GAIN:
            continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            trm, tem = dtr == d, ds == d
            if trm.sum() == 0:
                continue
            w = D * n_d[d] / N
            tk[tem] = int(np.argmax(
                [Ctr[trm, j].mean() - lam * w * cost[j] for j in range(M)]))
        ta = macro(C[np.arange(N), tk], ds, uds)
        # oracle: best model per query at this budget's realized cost
        orc = macro(C.max(1), ds, uds)
        rows.append(dict(lam=float(lam), gain=gain, between=ta - bsa,
                         within=ra - ta, orc_room=orc - ta))
    return rows, N, D


def summarize(rows):
    if not rows:
        return None
    g = np.array([r['gain'] for r in rows])
    b = np.array([r['between'] for r in rows])
    w = np.array([r['within'] for r in rows])
    o = np.array([r['orc_room'] for r in rows])
    return dict(n=len(rows), gain=float(np.median(g)),
                between=float(np.median(b)), within=float(np.median(w)),
                within_min=float(w.min()), within_max=float(w.max()),
                orc_room=float(np.median(o)),
                share=float(np.median(b) / np.median(g) * 100)
                if np.median(g) else float('nan'))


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
    allds = set(ds)

    conds = [("all10", allds)]
    if allds & JUDGED:
        conds.append(("drop_judged", allds - JUDGED))
    if allds & (JUDGED | MODEL_GRADED):
        conds.append(("autograded_only", allds - JUDGED - MODEL_GRADED))

    print(f"\n{'='*72}\n{name}: {len(models)} models, {len(allds)} datasets"
          f"\n{'='*72}")
    out = dict(pool=name, n_models=len(models), n_datasets=len(allds),
               conditions={})
    for label, keep in conds:
        rows, N, D = decompose(C, P, Ctr, cost, ds, dtr, keep)
        s = summarize(rows)
        dropped = sorted(allds - keep)
        out['conditions'][label] = dict(
            summary=s, n_test=int(N), n_datasets=int(D), dropped=dropped)
        if s is None:
            print(f"  {label:<16} no qualifying budgets")
            continue
        print(f"  {label:<16} {D:2d} ds, {N:5d} q  gain {s['gain']:+6.2f}  "
              f"between {s['between']:+6.2f}  WITHIN {s['within']:+5.2f}pp "
              f"[{s['within_min']:+.2f},{s['within_max']:+.2f}]  "
              f"share {s['share']:3.0f}%  orc room {s['orc_room']:+5.1f}")
        if dropped:
            print(f"  {'':<16} dropped: {', '.join(dropped)}")
    return out


def main():
    out = [run(*p) for p in POOLS]
    print(f"\n{'='*72}\nHEADLINE: within-task residual with LLM-judged data "
          f"removed\n{'='*72}")
    for o in out:
        parts = []
        for k, v in o['conditions'].items():
            s = v['summary']
            parts.append(f"{k} {s['within']:+.2f}" if s else f"{k} n/a")
        print(f"  {o['pool']:<4} " + "   ".join(parts))
    p = H / "results" / "drop_judged_decomp.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
