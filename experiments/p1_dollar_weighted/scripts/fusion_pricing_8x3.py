#!/usr/bin/env python3
"""FusionBench pricing rule, one pipeline (a reviewer: "per-query pricing changes the incentives").

Same outputs, scores, dataset-macro weights, splits and router heads; only the cost accounting changes:
  model_mean : every policy is charged the model's train-mean cost per query (the other pools' rule)
  per_query  : every policy is charged the cost each query actually incurred with the chosen model.
Decisions that happen before generation (router, train-selected task policy) can only use model-level
train-mean costs under both rules; the per-query oracle sees actual costs. Per rule and budget:
  actual within-task residual  = router - train-selected task policy (router also on its own hull)
  ideal within-task opportunity = per-query oracle - task-level oracle (selected on test)
reported separately. Budgets with gain >= 1pp over the single-model mixing hull, and all budgets.
Heads averaged within split; mean and Nadeau-Bengio 95% CI over splits. Run on EC2.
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
from exact_hull_decomp import LAMS, envelope, upper_hull, hull_at  # noqa: E402

BASE, PDIR = "baselines/FusionBench/data/seed42_split0.7", "pred/FUSION"


def sweep(groups, sel_cost, uds, a, n_d, N):
    """Exact mu-sweep; selection slopes use sel_cost, accounting uses each group's realized cost 'cev'."""
    di = {d: i for i, d in enumerate(uds)}
    nd = np.array([n_d[d] for d in uds], float)
    envs, cur = [], []
    for g in groups:
        e = envelope([-g['w'] * c for c in g.get('sc', sel_cost)], list(g['sel']))
        envs.append(e)
        cur.append(e[0][1])
    cost_num = sum(g['k'] * g['cev'][j] for g, j in zip(groups, cur))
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
                cost_num += g['k'] * (g['cev'][j] - g['cev'][old])
                acc_num[di[g['ds']]] += g['k'] * (g['ev'][j] - g['ev'][old])
                cur[gi] = j
            i += 1
        pts.append((cost_num / N, score()))
    return pts


def cell(C_all, Q_all, ds_all, tr, te, P, rule):
    Ctr, Qtr, dtr = C_all[tr], Q_all[tr], ds_all[tr]
    C, Q, ds = C_all[te], Q_all[te], ds_all[te]
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    n_d = {d: int((ds == d).sum()) for d in uds}
    a = np.full(D, 1 / D)
    ai = dict(zip(uds, a))
    model_cost = np.nanmean(Qtr, 0)                  # deployable, train-mean per model
    Qc = np.where(np.isnan(Q), model_cost[None, :], Q)
    charge = (lambda rows: Qc[rows].mean(0)) if rule == "per_query" else (lambda rows: model_cost)
    score = lambda v: float(sum(ai[d] * v[ds == d].mean() for d in uds) * 100)
    allrows = np.arange(N)
    bs_pts = [(float(charge(allrows)[j]), score(C[:, j])) for j in range(M)]
    Hb = upper_hull(bs_pts + [(0.0, 0.0)])

    def task_groups(test_selected):
        g = []
        for d in uds:
            mtr, mte = dtr == d, ds == d
            ev = C[mte].mean(0)
            g.append(dict(ds=d, k=n_d[d], w=n_d[d] / (N * ai[d]), ev=ev, cev=charge(np.where(mte)[0]),
                          sel=ev if test_selected else (Ctr[mtr].mean(0) if mtr.sum() else ev)))
        return g
    Ht = upper_hull(sweep(task_groups(False), model_cost, uds, a, n_d, N) + bs_pts)
    Hto = upper_hull(sweep(task_groups(True), model_cost, uds, a, n_d, N) + bs_pts)
    # per-query oracle: selects with the cost it is actually charged under this rule
    og = []
    for i in range(N):
        ci = Qc[i] if rule == "per_query" else model_cost
        og.append(dict(ds=ds[i], k=1, w=n_d[ds[i]] / (N * ai[ds[i]]), ev=C[i], sel=C[i], cev=ci, sc=ci))
    Horc = upper_hull(sweep(og, model_cost, uds, a, n_d, N) + bs_pts)
    rpts = []
    for lam in LAMS:
        rp = (P - lam * model_cost[None, :]).argmax(1)
        realized = float(Qc[allrows, rp].mean()) if rule == "per_query" else float(model_cost[rp].mean())
        rpts.append((realized, score(C[allrows, rp])))
    Hr = upper_hull(rpts)
    out = defaultdict(list)
    seen = set()
    for cs, ar in rpts:
        key = (round(cs, 6), round(ar, 3))
        if key in seen:
            continue
        seen.add(key)
        r = ar - hull_at(Ht, cs)
        rh = max(hull_at(Hr, cs), ar) - hull_at(Ht, cs)
        op = hull_at(Horc, cs) - hull_at(Hto, cs)
        out['resid_all'].append(r); out['resid_rhull_all'].append(rh); out['opp_all'].append(op)
        if ar - hull_at(Hb, cs) >= 1.0:
            out['resid_ge1'].append(r); out['resid_rhull_ge1'].append(rh); out['opp_ge1'].append(op)
    return {k: (float(np.median(v)) if v else None) for k, v in out.items()}


def nb(v, frac):
    v = np.asarray(v, float)
    J = len(v)
    if J < 2:
        return None
    se = v.std(ddof=1) * np.sqrt(1 / J + frac)
    t = stats.t.ppf(0.975, J - 1)
    return dict(mean=float(v.mean()), nb95=[float(v.mean() - t * se), float(v.mean() + t * se)],
                n_positive=int((v > 0).sum()), n_splits=J)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    tr = _load_jsonl(H / BASE / "train.jsonl")
    te = _load_jsonl(H / BASE / "test.jsonl")
    files = sorted((H / PDIR).glob("split_*_head_*.npz"))
    z0 = np.load(files[0], allow_pickle=True)
    models = [str(m) for m in z0['model_names']]
    s1, q1, d1 = _score_tables(tr, models)
    s2, q2, d2 = _score_tables(te, models)
    C_all = np.nan_to_num(np.vstack([s1, s2]), nan=0.0)
    Q_all = np.vstack([q1, q2]).astype(float)
    ds_all = np.array(list(d1) + list(d2))
    per = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    for f in files:
        sp, hd = map(int, re.findall(r"split_(\d+)_head_(\d+)", f.name)[0])
        z = np.load(f, allow_pickle=True)
        assert [str(m) for m in z['model_names']] == models
        te_idx = np.asarray(z['test_indices'])
        tr_idx = np.setdiff1d(np.arange(len(C_all)), te_idx)
        P = np.nan_to_num(z['predictions'], nan=0.0)
        for rule in ("model_mean", "per_query"):
            r = cell(C_all, Q_all, ds_all, tr_idx, te_idx, P, rule)
            for k, v in r.items():
                if v is not None:
                    per[rule][k][sp].append(v)
            print("FUSION", sp, hd, rule, {k: (None if v is None else round(v, 3)) for k, v in r.items()}, flush=True)
    frac = (1 - 0.7) / 0.7
    summary = {rule: {k: nb([np.mean(v) for _, v in sorted(d[k].items())], frac) for k in d} for rule, d in per.items()}
    for rule, s in summary.items():
        print(rule, {k: (None if v is None else (round(v['mean'], 2), [round(x, 2) for x in v['nb95']])) for k, v in s.items()}, flush=True)
    args.out.write_text(json.dumps({"pool": "FUSION", "rules": ["model_mean", "per_query"], "summary": summary}, indent=1))


if __name__ == "__main__":
    main()
