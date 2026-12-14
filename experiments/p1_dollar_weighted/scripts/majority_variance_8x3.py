#!/usr/bin/env python3
"""AI-reviewer items (ANALYSIS_PLAN_20261027.md, "majority attribution test and variance decomposition").

On the headline 8 splits x 3 heads (dataset partition, router and comparator both hulled; the code path of
partition_fixed_weights_8x3.py, which reproduces +0.19 / -0.21):
  D = (T - H) - 1/2 (R - H) per retained budget (R router on its own hull, T train-selected task-policy hull,
  H single-model mixing hull); per (split, head) the median over budgets; heads averaged within split;
  mean and Nadeau-Bengio 95% CI over splits. "Majority" is supported iff the lower bound is > 0.
Also: median share (T-H)/(R-H), median R-H, and a seed / split variance decomposition of R - T.
Usage (EC2 CPU): majority_variance_8x3.py --pool LRB --out <json>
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
from partition_fixed_weights_8x3 import POOLS, groups_for  # noqa: E402


def cell(C_all, ds_all, tr, te, P, cost):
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
    Ht = upper_hull(sweep_w(groups_for(C, Ctr, ds, dtr, None, None, uds, a, n_d, N, False), cost, uds, a, n_d, N) + bs_pts)
    Cq = np.tile(cost, (N, 1))
    rpts = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rpts.append((float(Cq[np.arange(N), rp].mean()), score(C[np.arange(N), rp])))
    Hr = upper_hull(rpts)
    Ds, shares, gains, resid, seen = [], [], [], [], set()
    for cs, ar in rpts:
        h = hull_at(Hb, cs)
        if ar - h < 1.0:
            continue
        key = (round(cs, 4), round(ar, 2))
        if key in seen:
            continue
        seen.add(key)
        R = max(hull_at(Hr, cs), ar); T = hull_at(Ht, cs)
        Ds.append((T - h) - 0.5 * (R - h)); shares.append((T - h) / (R - h)); gains.append(R - h); resid.append(R - T)
    if not Ds:
        return None
    return {"D": float(np.median(Ds)), "share": float(np.median(shares)), "gain": float(np.median(gains)),
            "resid_rhull": float(np.median(resid)), "n_budgets": len(Ds)}


def nb(v, frac):
    v = np.asarray(v, float); J = len(v)
    se = v.std(ddof=1) * np.sqrt(1 / J + frac); t = stats.t.ppf(0.975, J - 1)
    return dict(mean=float(v.mean()), nb95=[float(v.mean() - t * se), float(v.mean() + t * se)],
                n_positive=int((v > 0).sum()), n_splits=J, split_means=v.tolist())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", choices=list(POOLS), required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    base, pdir, _ = POOLS[args.pool]
    tr = _load_jsonl(H / base / "train.jsonl"); te = _load_jsonl(H / base / "test.jsonl")
    files = sorted((H / pdir).glob("split_*_head_*.npz"))
    z0 = np.load(files[0], allow_pickle=True)
    models = [str(m) for m in z0['model_names']]
    s1, _, d1 = _score_tables(tr, models); s2, _, d2 = _score_tables(te, models)
    C_all = np.nan_to_num(np.vstack([s1, s2]), nan=0.0); ds_all = np.array(list(d1) + list(d2))
    per = defaultdict(lambda: defaultdict(list))
    runs = []                                                 # per-(split, head) cells, full precision (2026-10-31)
    for f in files:
        sp, hd = map(int, re.findall(r"split_(\d+)_head_(\d+)", f.name)[0])
        z = np.load(f, allow_pickle=True)
        assert [str(m) for m in z['model_names']] == models
        te_idx = np.asarray(z['test_indices']); tr_idx = np.setdiff1d(np.arange(len(C_all)), te_idx)
        r = cell(C_all, ds_all, tr_idx, te_idx, np.nan_to_num(z['predictions'], nan=0.0), np.asarray(z['model_costs'], float))
        print(args.pool, sp, hd, None if r is None else {k: round(v, 3) for k, v in r.items()}, flush=True)
        if r:
            for k in ("D", "share", "gain", "resid_rhull"):
                per[k][sp].append(r[k])
            runs.append({"split_seed": sp, "head_seed": hd, **{k: float(v) for k, v in r.items()}})
    frac = 0.3 / 0.7
    summ = {k: nb([np.mean(v) for _, v in sorted(d.items())], frac) for k, d in per.items()}
    rr = [v for _, v in sorted(per["resid_rhull"].items())]
    seed_var = float(np.mean([np.var(v, ddof=1) for v in rr if len(v) > 1]))
    split_means = np.array([np.mean(v) for v in rr])
    nh = np.mean([len(v) for v in rr])
    var_split = float(np.var(split_means, ddof=1) - seed_var / nh)
    summ["variance_resid_rhull"] = {"seed_var_per_run": seed_var, "split_var_component": var_split,
                                    "var_of_split_means": float(np.var(split_means, ddof=1)), "heads_per_split": float(nh)}
    summ["majority_supported"] = bool(summ["D"]["nb95"][0] > 0)
    print(json.dumps({k: (v if not isinstance(v, dict) or "split_means" not in v else
                          {kk: v[kk] for kk in ("mean", "nb95", "n_positive")}) for k, v in summ.items()}, indent=1), flush=True)
    args.out.write_text(json.dumps({"pool": args.pool, "summary": summ, "per_run": runs}, indent=1))


if __name__ == "__main__":
    main()
