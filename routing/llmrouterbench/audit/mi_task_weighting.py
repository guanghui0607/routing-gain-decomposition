#!/usr/bin/env python3
"""MI task-weighting alignment (reviewer consensus item 6: "match the MI task
weighting to AvgAcc").

The four mi/ scripts aggregate per-task within-task MI query-weighted:

  mi_within_between.py:75   within = np.average(within_I, weights=weights)
  mi_within_between.py:86   Hwithin_mean = np.average(HW, weights=WW)
  mi_robustness.py:73       within = np.average(WI, weights=WW); Hw = ...
  mi_neural_decoder.py:82   within = np.average(WI, weights=WW); Hw = ...

The paper's headline accuracy metric AvgAcc is MACRO: the unweighted mean of
per-dataset accuracy. So the MI column and the accuracy column average over
tasks with different weights. Task sizes are skewed 72x (LRB) / 100x (RB), so
this is not a priori negligible.

This script recomputes the within-task MI lower bound under BOTH aggregations
from the SAME per-task values, so the paper can either report the macro figure
or state that the choice does not matter. It also prints the per-task spread
and the correlation between task size and per-task MI, since a query-weighted
mean can only differ from a macro mean if large and small tasks differ.

No new estimator and no new inputs: same cheapest-correct M*, same MiniLM
embeddings the routers use, same 5-fold cross-fit logistic CE lower bound
I >= H(M*|T) - CE, same >=50-routable-query task filter as
mi_within_between.py. The only thing varied is the aggregation.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402

LOG2 = np.log(2)
POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz",
     "../../routing_artifacts/ec2_minilm_384d.npy"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz",
     "../../routing_artifacts/routerbench_minilm_384d.npy"),
]
MIN_TASK = 50          # mi_within_between.py's filter
NFOLD = 5


def Hdist(labels, K):
    c = np.bincount(labels, minlength=K).astype(float)
    p = c / c.sum()
    p = p[p > 0]
    return float(-(p * np.log(p)).sum() / LOG2)


def cross_fit_ce(X, y, K, nfold=NFOLD, seed=0):
    """Held-out CE in bits, identical to mi_within_between.cross_fit_ce."""
    if len(np.unique(y)) < 2 or len(y) < 2 * nfold:
        return None
    mn = np.bincount(y).min()
    skf = StratifiedKFold(n_splits=min(nfold, mn if mn >= 2 else 2),
                          shuffle=True, random_state=seed)
    ce = []
    for tr, te in skf.split(X, y):
        if len(np.unique(y[tr])) < 2:
            continue
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
        P = clf.predict_proba(X[te])
        full = np.full((len(te), K), 1e-9)
        for j, c in enumerate(clf.classes_):
            full[:, c] = P[:, j]
        full = full / full.sum(1, keepdims=True)
        ll = np.log(full[np.arange(len(te)), y[te]] + 1e-12) / LOG2
        ce.extend((-ll).tolist())
    return float(np.mean(ce)) if ce else None


def run(name, base, bce, embp):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bce, allow_pickle=True)
    models = [str(m) for m in z['models']]
    rows = tr + te
    s, c, ds = _score_tables(rows, models)
    ds = np.array(ds)
    emb = np.load(H / embp).astype(np.float32)
    assert len(emb) >= len(rows), f"{name}: emb {len(emb)} < rows {len(rows)}"
    emb = emb[:len(rows)]
    X = Normalizer('l2').fit_transform(emb)

    correct = np.nan_to_num(s, nan=0.0) >= 0.999
    cost = np.where(np.isnan(c), 1e9, c)
    has = correct.any(1)
    Mstar = np.where(correct, cost, 1e18).argmin(1)

    tasks = sorted(set(ds))
    WI, WW, HW, TN = [], [], [], []
    for t in tasks:
        idx = np.where((ds == t) & has)[0]
        if len(idx) < MIN_TASK:
            continue
        y = Mstar[idx]
        uy = np.unique(y)
        remap = {v: i for i, v in enumerate(uy)}
        yr = np.array([remap[v] for v in y])
        Kt = len(uy)
        if Kt < 2:
            # one model always cheapest-correct here: zero within-task info,
            # zero label entropy. mi_within_between.py appends I=0 but skips
            # H; we append both so the two aggregations see the same task set.
            WI.append(0.0); WW.append(len(idx)); HW.append(0.0); TN.append(t)
            continue
        h = Hdist(yr, Kt)
        ce = cross_fit_ce(X[idx], yr, Kt)
        if ce is None:
            continue
        WI.append(max(0.0, h - ce)); WW.append(len(idx))
        HW.append(h); TN.append(t)

    WI, WW, HW = np.array(WI), np.array(WW, dtype=float), np.array(HW)
    q_I = float(np.average(WI, weights=WW)); q_H = float(np.average(HW, weights=WW))
    m_I = float(WI.mean());                  m_H = float(HW.mean())
    q_pct = 100 * q_I / max(q_H, 1e-9)
    m_pct = 100 * m_I / max(m_H, 1e-9)

    print(f"\n===== {name}: within-task MI, query-weighted vs macro =====")
    print(f"  tasks kept {len(WI)}/{len(tasks)} (>={MIN_TASK} routable), "
          f"N_routable {int(has.sum())}/{len(ds)}, "
          f"task size {int(WW.min())}-{int(WW.max())} ({WW.max()/WW.min():.0f}x skew)")
    print(f"  QUERY-weighted (as shipped in mi/): I={q_I:.4f} bits  "
          f"H={q_H:.4f}  -> {q_pct:.2f}% of label entropy")
    print(f"  MACRO / task-equal (AvgAcc-aligned): I={m_I:.4f} bits  "
          f"H={m_H:.4f}  -> {m_pct:.2f}% of label entropy")
    print(f"  DELTA (macro - query): I {m_I-q_I:+.4f} bits, "
          f"pct {m_pct-q_pct:+.2f}pp")
    print(f"  per-task I range [{WI.min():.4f}, {WI.max():.4f}], "
          f"H range [{HW.min():.3f}, {HW.max():.3f}]")
    if len(WI) > 2:
        r = float(np.corrcoef(WW, WI)[0, 1])
        print(f"  corr(task size, per-task I) = {r:+.3f} "
              f"(0 => the weighting cannot matter)")
    return dict(pool=name, n_tasks=len(WI), n_tasks_all=len(tasks),
                query_I=q_I, query_H=q_H, query_pct=q_pct,
                macro_I=m_I, macro_H=m_H, macro_pct=m_pct,
                delta_I=m_I - q_I, delta_pct=m_pct - q_pct,
                size_min=int(WW.min()), size_max=int(WW.max()),
                per_task_I=[float(v) for v in WI],
                per_task_H=[float(v) for v in HW],
                per_task_n=[int(v) for v in WW],
                tasks=[str(t) for t in TN])


def main():
    out = [run(*p) for p in POOLS]
    p = H / "results" / "mi_task_weighting.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
