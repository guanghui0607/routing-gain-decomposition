#!/usr/bin/env python3
"""Dollar-weighted matched-budget residual (a reviewer).

Question: AvgAcc weights every task equally. If within-task routing value sits
on tasks where a wrong model choice costs the most money, the macro average
hides it. Re-weight tasks by their dollar stakes and recompute the exact-hull
residual RTR - TPOL.

Task weights a_d (sum to 1):
  macro    1/D                                  (the paper; parity check)
  spread   ∝ S_d, S_d = train mean over queries in d of (max_m cost - min_m cost)
           = $ a single routing decision can move on a query of task d
  dollars  ∝ n_d * S_d   (total $ at stake in task d)

Accuracy metric = sum_d a_d * acc_d. Cost = query-weighted mean $/query, as in
the paper. With task weights, the per-group Lagrangian becomes
acc - mu * (n_d / (N a_d)) * cost, so a group's cost weight is n_d/(N a_d)
(a_d = 1/D gives the paper's D n_d/N).

The router never sees the task, so the comparator gets two versions:
  TPOL_aware     per-task selection priced with the weighted objective
  TPOL_agnostic  per-task selection priced as in the paper (macro), scored weighted
and the router is scored at its raw lambda points (as published) and on its own
upper hull (symmetric, as in p1_router_mixing).

Everything else is imported from decomp/exact_hull_decomp.py. Run on EC2.
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H / "decomp"))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402
from exact_hull_decomp import (POOLS, LAMS, envelope, upper_hull,  # noqa: E402
                               hull_at)


def sweep_w(groups, cost, uds, a, n_d, N):
    """exact_hull_decomp.sweep_exact with task weights a (aligned with uds)."""
    di = {d: i for i, d in enumerate(uds)}
    nd = np.array([n_d[d] for d in uds], float)
    envs, cur = [], []
    for g in groups:
        e = envelope([-g['w'] * c for c in cost], list(g['sel']))
        envs.append(e)
        cur.append(e[0][1])
    cost_num = sum(g['k'] * cost[j] for g, j in zip(groups, cur))
    acc_num = np.zeros(len(uds))
    for g, j in zip(groups, cur):
        acc_num[di[g['ds']]] += g['k'] * g['ev'][j]
    events = sorted((mu, gi, j) for gi, e in enumerate(envs) for mu, j in e[1:])
    score = lambda: float(np.dot(a, acc_num / nd) * 100)
    pts = [(cost_num / N, score())]
    i = 0
    while i < len(events):
        mu = events[i][0]
        while i < len(events) and events[i][0] <= mu + 1e-18:
            _, gi, j = events[i]
            g, old = groups[gi], cur[gi]
            if j != old:
                cost_num += g['k'] * (cost[j] - cost[old])
                acc_num[di[g['ds']]] += g['k'] * (g['ev'][j] - g['ev'][old])
                cur[gi] = j
            i += 1
        pts.append((cost_num / N, score()))
    return pts


def run_pool(name, base, bcef):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bcef, allow_pickle=False)
    models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models)
    ds = np.array(ds)
    s_tr, c_tr, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(s_tr, nan=0.0)
    dtr = np.array(dtr)
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    n_d = {d: int((ds == d).sum()) for d in uds}
    Cq = np.tile(cost, (N, 1))

    S = {}
    for d in uds:
        cc = c_tr[dtr == d]
        S[d] = float(np.nanmean(np.nanmax(cc, 1) - np.nanmin(cc, 1)))
    weights = {
        'macro': np.full(D, 1 / D),
        'spread': np.array([S[d] for d in uds]),
        'dollars': np.array([S[d] * n_d[d] for d in uds]),
    }
    for k in weights:
        weights[k] = weights[k] / weights[k].sum()

    out = {'S_per_task': S, 'weights': {k: dict(zip(uds, map(float, v)))
                                        for k, v in weights.items()}}
    for wname, a in weights.items():
        ai = dict(zip(uds, a))

        def groups(priced):
            g = []
            for d in uds:
                mtr, mte = dtr == d, ds == d
                ev = C[mte].mean(0)
                w = (n_d[d] / (N * ai[d])) if priced == 'aware' else D * n_d[d] / N
                g.append(dict(ds=d, k=n_d[d], w=w, ev=ev,
                              sel=Ctr[mtr].mean(0) if mtr.sum() else ev))
            return g

        def score(v):
            return float(sum(ai[d] * v[ds == d].mean() for d in uds) * 100)

        bs_pts = [(float(cost[j]), score(C[:, j])) for j in range(M)]
        Hb = upper_hull(bs_pts + [(0.0, 0.0)])
        Ht = {p: upper_hull(sweep_w(groups(p), cost, uds, a, n_d, N) + bs_pts)
              for p in ('aware', 'agnostic')}
        rpts = []
        for lam in LAMS:
            rp = (P - lam * Cq).argmax(1)
            rpts.append((float(Cq[np.arange(N), rp].mean()),
                         score(C[np.arange(N), rp])))
        Hr = upper_hull(rpts)
        rows, seen = [], set()
        for cstar, a_r in rpts:
            bs = hull_at(Hb, cstar)
            if a_r - bs < 1.0:
                continue
            key = (round(cstar, 4), round(a_r, 2))
            if key in seen:
                continue
            seen.add(key)
            a_rh = max(hull_at(Hr, cstar), a_r)  # guard: see dollar_weighted_8x3.py
            rows.append([a_r - bs,
                         a_r - hull_at(Ht['aware'], cstar),
                         a_r - hull_at(Ht['agnostic'], cstar),
                         a_rh - hull_at(Ht['aware'], cstar),
                         a_rh - hull_at(Ht['agnostic'], cstar)])
        R = np.array(rows)
        cols = ['gain', 'resid_aware', 'resid_agnostic',
                'resid_aware_rhull', 'resid_agnostic_rhull']
        res = {'n_points': len(R)}
        if len(R):
            for i, c in enumerate(cols):
                res[c] = dict(median=float(np.median(R[:, i])),
                              min=float(R[:, i].min()), max=float(R[:, i].max()))
        out[wname] = res
        msg = "  ".join(f"{c}={res[c]['median']:+.2f}" for c in cols) if len(R) else "no rows"
        print(f"{name:4s} {wname:8s} n={len(R):3d}  {msg}")
    return out


def main():
    allr = {name: run_pool(name, b, f) for name, b, f in POOLS}
    p = H / "dollar_weighted_hull.json"
    p.write_text(json.dumps(allr, indent=1, default=float))
    print(f"wrote {p}")


if __name__ == "__main__":
    main()
