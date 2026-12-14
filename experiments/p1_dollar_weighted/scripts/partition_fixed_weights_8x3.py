#!/usr/bin/env python3
"""Partition control with FIXED evaluation weights on the 8-split x 3-head protocol (a reviewer.

hull_partition_sweep.py scores each partition by the macro over that partition's own groups, so a
K-means partition changes both the task policy's grouping and the scoring objective. Here every
partition is scored with the dataset macro (the paper's metric); only the grouping the task-level
policy routes by changes. Same estimand and code path as dollar_weighted_8x3.py ('macro' and
'macro_rhull'): exact weighted hull via sweep_w, router at its raw lambda points and on its own upper
hull, budgets with gain >= 1pp over the mixing hull of single models.

Partition cells. Dataset partition: one group per dataset, identical to dollar_weighted_8x3.py (parity
check). K-means partition (fitted on the split's TRAIN embeddings only, K = D/2, D, 2D): one group per
(dataset, cluster) cell so that the dataset macro is kept; every cell of a cluster shares the cluster's
selector (dataset-macro-weighted train mean) and the cluster-level cost weight
w_c = (n_c / N) / sum_d a_d n_dc / n_d, so all cells of a cluster pick the same model at every mu and
the policy never sees the dataset label.

Two quantities per budget, reported separately (they use different comparators):
  actual within-task residual  = router - train-selected task policy (TPOL)
  ideal within-task opportunity = per-query oracle (ORC) - task-level oracle (TASKORC, selected on test)
Heads are averaged within split; across splits: mean and Nadeau-Bengio 95% CI. Run on EC2.
"""
import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats

H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
sys.path.insert(0, str(H / "decomp"))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402
from exact_hull_decomp import LAMS, upper_hull, hull_at  # noqa: E402
from dollar_weighted_hull import sweep_w  # noqa: E402

POOLS = {
    'LRB': ("baselines/AvengersPro/data/seed42_split0.7", "pred/LRB", "emb/minilm_384d.npy"),
    'RB': ("baselines/RouterBench/data/seed42_split0.7", "pred/RB", "emb/routerbench_minilm_384d.npy"),
}


def groups_for(C, Ctr, ds, dtr, part_te, part_tr, uds, a, n_d, N, test_selected):
    """Task-level policy groups that keep the dataset macro. part_* = None means the dataset partition."""
    if part_te is None:
        g = []
        for d in uds:
            mtr, mte = dtr == d, ds == d
            ev = C[mte].mean(0)
            g.append(dict(ds=d, k=n_d[d], w=n_d[d] / (N * a[uds.index(d)]), ev=ev,
                          sel=ev if test_selected else (Ctr[mtr].mean(0) if mtr.sum() else ev)))
        return g
    ai = dict(zip(uds, a))
    ntr = {d: max(int((dtr == d).sum()), 1) for d in uds}
    g = []
    for c in sorted(set(part_te)):
        cte = part_te == c
        # cluster-level cost weight from test counts (as the dataset policy uses test n_d)
        acc_w = sum(ai[d] * ((ds == d) & cte).sum() / n_d[d] for d in uds)
        w_c = (cte.sum() / N) / acc_w
        if test_selected:
            wq = np.array([ai[d] / n_d[d] for d in ds[cte]])
            sel = (wq[:, None] * C[cte]).sum(0) / wq.sum()
        else:
            ctr = part_tr == c
            if ctr.sum():
                wq = np.array([ai[d] / ntr[d] for d in dtr[ctr]])
                sel = (wq[:, None] * Ctr[ctr]).sum(0) / wq.sum()
            else:
                sel = Ctr.mean(0)
        for d in uds:
            m = (ds == d) & cte
            if m.sum():
                g.append(dict(ds=d, k=int(m.sum()), w=w_c, ev=C[m].mean(0), sel=sel))
    return g


def oracle_groups(C, ds, uds, a, n_d, N):
    keys = defaultdict(list)
    for i in range(N):
        keys[(ds[i], C[i].tobytes())].append(i)
    return [dict(ds=d, k=len(ix), w=n_d[d] / (N * a[uds.index(d)]), ev=C[ix[0]], sel=C[ix[0]])
            for (d, _), ix in keys.items()]


def cell(C_all, ds_all, E_all, tr, te, P, cost, K_list, km_seed):
    from sklearn.cluster import KMeans
    Ctr, dtr = C_all[tr], ds_all[tr]
    C, ds = C_all[te], ds_all[te]
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    n_d = {d: int((ds == d).sum()) for d in uds}
    a = np.full(D, 1 / D)
    ai = dict(zip(uds, a))
    score = lambda v: float(sum(ai[d] * v[ds == d].mean() for d in uds) * 100)
    bs_pts = [(float(cost[j]), score(C[:, j])) for j in range(M)]
    Hb = upper_hull(bs_pts + [(0.0, 0.0)])
    Horc = upper_hull(sweep_w(oracle_groups(C, ds, uds, a, n_d, N), cost, uds, a, n_d, N) + bs_pts)
    Cq = np.tile(cost, (N, 1))
    rpts = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rpts.append((float(Cq[np.arange(N), rp].mean()), score(C[np.arange(N), rp])))
    Hr = upper_hull(rpts)
    parts = {'dataset': (None, None)}
    for name, K in K_list:
        km = KMeans(K, n_init=5, random_state=km_seed).fit(E_all[tr])
        parts[name] = (km.predict(E_all[te]), km.labels_)
    out = {}
    for pname, (pte, ptr) in parts.items():
        Ht = upper_hull(sweep_w(groups_for(C, Ctr, ds, dtr, pte, ptr, uds, a, n_d, N, False),
                                cost, uds, a, n_d, N) + bs_pts)
        Hto = upper_hull(sweep_w(groups_for(C, Ctr, ds, dtr, pte, ptr, uds, a, n_d, N, True),
                                 cost, uds, a, n_d, N) + bs_pts)
        res, resh, opp, seen = [], [], [], set()
        for cs, ar in rpts:
            if ar - hull_at(Hb, cs) < 1.0:
                continue
            key = (round(cs, 4), round(ar, 2))
            if key in seen:
                continue
            seen.add(key)
            res.append(ar - hull_at(Ht, cs))
            resh.append(max(hull_at(Hr, cs), ar) - hull_at(Ht, cs))
            opp.append(hull_at(Horc, cs) - hull_at(Hto, cs))
        out[pname] = {'resid': float(np.median(res)) if res else None,
                      'resid_rhull': float(np.median(resh)) if resh else None,
                      'opportunity': float(np.median(opp)) if opp else None, 'n_budgets': len(res),
                      'n_groups': D if pte is None else int(len(set(pte)))}
    return out


def nb(v, frac):
    v = np.asarray(v, float)
    J = len(v)
    se = v.std(ddof=1) * np.sqrt(1 / J + frac)
    t = stats.t.ppf(0.975, J - 1)
    return dict(mean=float(v.mean()), nb95=[float(v.mean() - t * se), float(v.mean() + t * se)],
                n_positive=int((v > 0).sum()), n_splits=J, split_means=v.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=list(POOLS), required=True)
    ap.add_argument("--km-seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base, pdir, embf = POOLS[args.pool]
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    files = sorted((H / pdir).glob("split_*_head_*.npz"))
    z0 = np.load(files[0], allow_pickle=False)
    models = [str(m) for m in z0['model_names']]
    s1, _, d1 = _score_tables(tr, models)
    s2, _, d2 = _score_tables(te, models)
    C_all = np.nan_to_num(np.vstack([s1, s2]), nan=0.0)
    ds_all = np.array(list(d1) + list(d2))
    E_all = np.load(H / embf)
    assert len(E_all) == len(C_all), (len(E_all), len(C_all))
    D = len(set(ds_all))
    K_list = [('kmeans_halfD', max(2, round(D / 2))), ('kmeans_D', D), ('kmeans_2D', 2 * D)]
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in files:
        sp, hd = map(int, re.findall(r"split_(\d+)_head_(\d+)", f.name)[0])
        z = np.load(f, allow_pickle=False)
        assert [str(m) for m in z['model_names']] == models
        te_idx = np.asarray(z['test_indices'])
        tr_idx = np.setdiff1d(np.arange(len(C_all)), te_idx)
        r = cell(C_all, ds_all, E_all, tr_idx, te_idx, np.nan_to_num(z['predictions'], nan=0.0),
                 np.asarray(z['model_costs'], float), K_list, args.km_seed)
        for pname, v in r.items():
            for k in ('resid', 'resid_rhull', 'opportunity'):
                if v[k] is not None:
                    per[pname][k][sp].append(v[k])
        print(args.pool, sp, hd, {p: {k: (None if v[k] is None else round(v[k], 3)) for k in ('resid', 'resid_rhull', 'opportunity')}
                                  for p, v in r.items()}, flush=True)
    frac = (1 - 0.7) / 0.7
    summary = {}
    for pname, d in per.items():
        summary[pname] = {k: nb([np.mean(v) for _, v in sorted(d[k].items())], frac) for k in d}
        s = summary[pname]
        print(f"{args.pool} {pname:13s} resid {s['resid']['mean']:+.2f} {np.round(s['resid']['nb95'],2)} | "
              f"resid_rhull {s['resid_rhull']['mean']:+.2f} {np.round(s['resid_rhull']['nb95'],2)} | "
              f"opportunity {s['opportunity']['mean']:.2f} {np.round(s['opportunity']['nb95'],2)}", flush=True)
    args.out.write_text(json.dumps({"pool": args.pool, "n_datasets": D, "K_list": K_list,
                                    "weights": "dataset macro, fixed for every partition",
                                    "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
