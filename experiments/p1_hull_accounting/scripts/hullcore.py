#!/usr/bin/env python3
"""Shared hull-accounting core for the p1_hull_accounting suite.

Single source of truth for the cost-matched (convex-hull) decomposition, so
that every robustness axis is measured on the SAME accounting the abstract and
Table 3 headline. Numerically equivalent to
routing/llmrouterbench/decomp/cost_matched_decomp_hull.py for the default
(dataset) partition; generalized to accept an arbitrary partition T and
vectorized over the mu grid so the bootstrap is affordable.

Policy classes at a router operating point (lambda -> realized cost c*, macro a_r):
  BS(c*)      hull over FIXED models
  TASKPOL(c*) hull over TRAIN-selected per-cell policies (mu sweep)
  TASKORC(c*) hull over TEST-selected  per-cell policies (mu sweep)
  ORC(c*)     hull over per-query oracle policies (mu sweep)

Objective is macro accuracy vs QUERY-weighted mean cost, so per-cell selection
prices cost at mu * (D * n_p / N) and the per-query oracle at mu * (D*n_{p(x)}/N)
-- the 2026-07 audit fix, identical to the committed hull script.
"""
import numpy as np

MU = np.geomspace(1e-4, 1e4, 300)
LAMS = np.geomspace(1e-3, 50, 40)
GAIN_MIN = 1.0


def upper_hull(points):
    pts = sorted(set(points))
    if len(pts) == 1:
        return list(pts)
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (p[0] - x1) * (y2 - y1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull


def hull_at(hull, c):
    xs = [p[0] for p in hull]
    ys = [p[1] for p in hull]
    if c <= xs[0]:
        return ys[0]
    if c >= xs[-1]:
        return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))


def cell_tables(C, Ctr, ptr, pte):
    """Per-cell test/train mean-accuracy tables and cell weights.

    Cells with no train queries fall back to the global train mean (matching the
    committed scripts, which leave such cells at model 0 only when the cell is
    absent from train; here the pooled train mean is the honest no-peek choice).
    """
    cells = sorted(set(pte))
    TEm = np.stack([C[pte == p].mean(0) for p in cells])
    TRm = np.stack([Ctr[ptr == p].mean(0) if (ptr == p).sum() else Ctr.mean(0)
                    for p in cells])
    n = np.array([(pte == p).sum() for p in cells], dtype=float)
    return cells, TEm, TRm, n


def per_query_oracle(C, cost, pte, cells, wq):
    """ORC frontier: per-query test-optimal mixes over the mu grid."""
    N = len(C)
    masks = [pte == p for p in cells]
    pts = []
    for mu in MU:
        op = np.argmax(C - mu * wq[:, None] * cost[None, :], 1)
        acc = np.mean([C[m, :][np.arange(m.sum()), op[m]].mean() for m in masks]) * 100
        pts.append((float(cost[op].mean()), float(acc)))
    return pts


def decompose(C, Ctr, P, cost, ptr, pte, with_orc=True, lams=LAMS, gain_min=GAIN_MIN):
    """Hull-accounting decomposition at every non-trivial router budget.

    Returns a list of dicts (one per unique operating point) with BS/TASKPOL/
    TASKORC/ORC/RTR, gain, between, residual, share_pct, room and the
    accounting-invariant slack RTR - TASKORC.
    """
    N, M = C.shape
    cells, TEm, TRm, n = cell_tables(C, Ctr, ptr, pte)
    D = len(cells)
    nshare = n / n.sum()
    w = D * nshare
    idx = np.arange(D)
    masks = [pte == p for p in cells]

    macro_fixed = TEm.mean(0) * 100
    bs_pts = [(float(cost[j]), float(macro_fixed[j])) for j in range(M)]
    tpol_pts, tkor_pts = list(bs_pts), list(bs_pts)
    for mu in MU:
        pk = np.argmax(TRm - mu * w[:, None] * cost[None, :], 1)
        tpol_pts.append((float((nshare * cost[pk]).sum()), float(TEm[idx, pk].mean() * 100)))
        po = np.argmax(TEm - mu * w[:, None] * cost[None, :], 1)
        tkor_pts.append((float((nshare * cost[po]).sum()), float(TEm[idx, po].mean() * 100)))

    H_bs, H_tp, H_tk = map(upper_hull, (bs_pts, tpol_pts, tkor_pts))
    H_or = None
    if with_orc:
        wq = np.zeros(N)
        for m, wi in zip(masks, w):
            wq[m] = wi
        H_or = upper_hull(per_query_oracle(C, cost, pte, cells, wq))

    def macro(v):
        return float(np.mean([v[m].mean() for m in masks]) * 100)

    out, seen = [], set()
    for lam in lams:
        rp = (P - lam * cost[None, :]).argmax(1)
        cstar = float(cost[rp].mean())
        a_r = macro(C[np.arange(N), rp])
        bs = hull_at(H_bs, cstar); tp = hull_at(H_tp, cstar); tk = hull_at(H_tk, cstar)
        gain = a_r - bs
        if gain < gain_min:
            continue
        key = (round(cstar, 4), round(a_r, 2))
        if key in seen:
            continue
        seen.add(key)
        rec = {"lam": float(lam), "cost_per_query": cstar, "BS": float(bs),
               "TASKPOL": float(tp), "TASKORC": float(tk), "RTR": float(a_r),
               "gain": float(gain), "between": float(tp - bs),
               "residual": float(a_r - tp), "share_pct": float((tp - bs) / gain * 100),
               "slack_vs_taskorc": float(a_r - tk)}
        if with_orc:
            oc = hull_at(H_or, cstar)
            rec["ORC"] = float(oc)
            rec["room"] = float(oc - tk)
        out.append(rec)
    return out


POOLS = [
    ('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
            "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            "router_data/supervised_pca96_seed42.p_te.npz"),
    ('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
            "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
            "router_data/routerbench/supervised_seed42.p_te.npz"),
]


def load_pool(H, trf, tef, bcef):
    import sys
    sys.path.insert(0, str(H))
    from pareto_macro import _score_tables, _load_jsonl
    from pathlib import Path
    tr = _load_jsonl(Path(H) / trf); te = _load_jsonl(Path(H) / tef)
    z = np.load(Path(H) / bcef, allow_pickle=False)
    models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    return dict(tr=tr, te=te, C=C, Ctr=Ctr, P=P, cost=cost, ds=ds, dtr=dtr,
                models=models)
