#!/usr/bin/env python3
"""Dollar-weighted residual on the 8-split x 3-head protocol.

Also reports each weighting with the router on its own upper hull (`<w>_rhull`),
the symmetric accounting of p1_router_mixing (a reviewer.

Same estimand as dollar_weighted_hull.py (weighted-macro exact hull, residual =
RTR - TPOL_aware at the router's raw lambda points, budgets with gain >= 1pp),
but read off the saved per-split, per-head predictions of the multi-seed audits:

  LRB  p1_trainfit_multiview  (train-only seven-view PCA-96 head)
  RB   p1_seed_split_hull     (raw MiniLM-384 head)

Rows = committed train.jsonl followed by test.jsonl, as in seed_split_hull.load_pool.
Each npz carries test_indices; train = the complement. Task weights (S_d from
per-query train costs) are recomputed inside each split's train rows. Heads are
averaged within split; the 95% interval bootstraps the 8 split means
(RandomState(0), 10,000 draws). Run on EC2.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H / "decomp"))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402
from exact_hull_decomp import LAMS, upper_hull, hull_at  # noqa: E402
from dollar_weighted_hull import sweep_w  # noqa: E402

POOLS = {
    'LRB': ("baselines/AvengersPro/data/seed42_split0.7", "pred/LRB"),
    'RB': ("baselines/RouterBench/data/seed42_split0.7", "pred/RB"),
}
WEIGHTS = ('macro', 'spread', 'dollars')
KEYS = WEIGHTS + tuple(w + '_rhull' for w in WEIGHTS)


def cell(C_all, q_all, ds_all, tr, te, P, cost):
    Ctr, dtr, ctr = C_all[tr], ds_all[tr], q_all[tr]
    C, ds = C_all[te], ds_all[te]
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    n_d = {d: int((ds == d).sum()) for d in uds}
    Cq = np.tile(cost, (N, 1))
    S = {}
    for d in uds:
        cc = ctr[dtr == d]
        S[d] = float(np.nanmean(np.nanmax(cc, 1) - np.nanmin(cc, 1)))
    W = {'macro': np.full(D, 1 / D), 'spread': np.array([S[d] for d in uds]),
         'dollars': np.array([S[d] * n_d[d] for d in uds])}
    out = {}
    for wn in WEIGHTS:
        a = W[wn] / W[wn].sum()
        ai = dict(zip(uds, a))
        g = []
        for d in uds:
            mtr, mte = dtr == d, ds == d
            ev = C[mte].mean(0)
            g.append(dict(ds=d, k=n_d[d], w=n_d[d] / (N * ai[d]), ev=ev,
                          sel=Ctr[mtr].mean(0) if mtr.sum() else ev))
        score = lambda v: float(sum(ai[d] * v[ds == d].mean() for d in uds) * 100)
        bs_pts = [(float(cost[j]), score(C[:, j])) for j in range(M)]
        Hb = upper_hull(bs_pts + [(0.0, 0.0)])
        Ht = upper_hull(sweep_w(g, cost, uds, a, n_d, N) + bs_pts)
        rpts = []
        for lam in LAMS:
            rp = (P - lam * Cq).argmax(1)
            rpts.append((float(Cq[np.arange(N), rp].mean()),
                         score(C[np.arange(N), rp])))
        Hr = upper_hull(rpts)
        res, resh, seen = [], [], set()
        for cs, ar in rpts:
            if ar - hull_at(Hb, cs) < 1.0:
                continue
            key = (round(cs, 4), round(ar, 2))
            if key in seen:
                continue
            seen.add(key)
            res.append(ar - hull_at(Ht, cs))
            # the router's hull at its own point is >= the point by construction; the max
            # guards upper_hull's 12-decimal cost rounding, which can put cs just left of
            # the hull's first vertex, where hull_at returns -inf
            resh.append(max(hull_at(Hr, cs), ar) - hull_at(Ht, cs))
        out[wn] = float(np.median(res)) if res else None
        out[wn + '_rhull'] = float(np.median(resh)) if resh else None
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=H / "dollar_weighted_8x3.json")
    args = ap.parse_args()
    allr = {}
    for pool, (base, pdir) in POOLS.items():
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        files = sorted((H / pdir).glob("split_*_head_*.npz"))
        z0 = np.load(files[0], allow_pickle=True)
        models = [str(m) for m in z0['model_names']]
        s1, q1, d1 = _score_tables(tr, models)
        s2, q2, d2 = _score_tables(te, models)
        C_all = np.nan_to_num(np.vstack([s1, s2]), nan=0.0)
        q_all = np.vstack([q1, q2])
        ds_all = np.array(list(d1) + list(d2))
        per_split = defaultdict(lambda: defaultdict(list))
        dropped = defaultdict(int)
        for f in files:
            sp, hd = map(int, re.findall(r"split_(\d+)_head_(\d+)", f.name)[0])
            z = np.load(f, allow_pickle=True)
            assert [str(m) for m in z['model_names']] == models
            te_idx = np.asarray(z['test_indices'])
            tr_idx = np.setdiff1d(np.arange(len(C_all)), te_idx)
            r = cell(C_all, q_all, ds_all, tr_idx, te_idx,
                     np.nan_to_num(z['predictions'], nan=0.0),
                     np.asarray(z['model_costs'], float))
            for wn, v in r.items():
                if v is None:
                    dropped[wn] += 1
                else:
                    per_split[wn][sp].append(v)
            print(pool, sp, hd, {k: None if v is None else round(v, 3)
                                 for k, v in r.items()}, flush=True)
        rng = np.random.RandomState(0)
        pr = {}
        for wn in KEYS:
            m = np.array([np.mean(v) for _, v in sorted(per_split[wn].items())])
            b = [rng.choice(m, len(m)).mean() for _ in range(10000)]
            pr[wn] = dict(mean=float(m.mean()), ci95=list(map(float, np.percentile(b, [2.5, 97.5]))),
                          split_means=m.tolist(), n_splits=len(m),
                          n_cells_no_row=dropped[wn])
            print(f"{pool} {wn:8s} mean={m.mean():+.2f} "
                  f"CI=[{pr[wn]['ci95'][0]:+.2f},{pr[wn]['ci95'][1]:+.2f}] splits={len(m)} "
                  f"dropped_cells={dropped[wn]}", flush=True)
        allr[pool] = pr
    args.out.write_text(json.dumps(allr, indent=1))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
