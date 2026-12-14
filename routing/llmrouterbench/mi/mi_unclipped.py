#!/usr/bin/env python3
"""Post-review artifact (panel Q: 'Are negative H(M*|T)-CE estimates clipped to
zero? Report raw fold-level values'): re-run the headline within-task MI
estimate WITHOUT the max(0, .) clip, reporting raw per-task H-CE values,
their weighted mean, and dispersion. A negative raw value means the
cross-fit CE exceeds the label entropy -- estimator variance around zero,
not negative information; clipping only affects presentation, not the
conclusion, and this script quantifies by exactly how much.

Same protocol as mi_robustness.py (MiniLM encoder, logistic-CE variational
lower bound, 5-fold cross-fit, tasks with >=60 labeled queries).
"""
import sys, json
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

def Hd(y, K):
    p = np.bincount(y, minlength=K) / len(y)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())

def xfit_ce(X, y, K, seed=0):
    """5-fold cross-fit cross-entropy of logistic phi->y (nats)."""
    if len(np.unique(y)) < 2: return None
    n_splits = min(5, np.bincount(y).min())
    if n_splits < 2: return None
    ces, ws = [], []
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        clf = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr])
        P = clf.predict_proba(X[te])
        cls = {c: i for i, c in enumerate(clf.classes_)}
        idx = np.array([cls[v] for v in y[te]])
        ce = -np.log(np.clip(P[np.arange(len(te)), idx], 1e-12, 1)).mean()
        ces.append(ce); ws.append(len(te))
    return float(np.average(ces, weights=ws))

def run(name, trf, tef, embf):
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
    models = [str(m) for m in z['models']]
    rows_all = tr + te
    s, c, ds = _score_tables(rows_all, models); ds = np.array(ds)
    correct = (np.nan_to_num(s, nan=0.0) >= 0.999)
    cost = np.where(np.isnan(c), 1e9, c)
    has = correct.any(1)
    cc = np.where(correct, cost, 1e18)
    Mstar = cc.argmin(1)
    X = np.load(H / embf).astype(np.float32)
    from sklearn.preprocessing import Normalizer
    X = Normalizer('l2').fit_transform(X)
    assert len(X) == len(rows_all), (len(X), len(rows_all))
    rows = []
    for t_ in sorted(set(ds)):
        idx = np.where((ds == t_) & has)[0]
        if len(idx) < 60: continue
        y = Mstar[idx]; uy = np.unique(y)
        rm = {v: i for i, v in enumerate(uy)}
        yr = np.array([rm[v] for v in y]); Kt = len(uy)
        if Kt < 2:
            rows.append({"task": t_, "n": len(idx), "H": 0.0, "CE": 0.0, "raw_I": 0.0}); continue
        Hval = Hd(yr, Kt); ce = xfit_ce(X[idx], yr, Kt)
        if ce is None: continue
        rows.append({"task": t_, "n": len(idx), "H": round(Hval, 4),
                     "CE": round(ce, 4), "raw_I": round(Hval - ce, 4)})
    ws = np.array([r["n"] for r in rows]); raw = np.array([r["raw_I"] for r in rows])
    Hs = np.array([r["H"] for r in rows])
    mean_raw = float(np.average(raw, weights=ws))
    mean_clip = float(np.average(np.maximum(raw, 0), weights=ws))
    print(f"\n===== {name}: unclipped within-task MI (nats), per task =====")
    for r in rows:
        print(f"  {r['task'][:28]:30s} n={r['n']:5d}  H={r['H']:.3f}  CE={r['CE']:.3f}  raw I={r['raw_I']:+.4f}")
    print(f"  weighted mean raw I = {mean_raw:+.4f} nats "
          f"({100*mean_raw/max(np.average(Hs,weights=ws),1e-9):+.2f}% of H)")
    print(f"  weighted mean clipped I = {mean_clip:+.4f} nats  (paper's number)")
    print(f"  clip inflation = {mean_clip - mean_raw:+.4f} nats")
    return rows

if __name__ == "__main__":
    out = {}
    out['LRB'] = run('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
                     "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
                     "../../routing_artifacts/ec2_minilm_384d.npy")
    with open(Path(__file__).parent / "mi_unclipped_results.json", "w") as f:
        json.dump(out, f, indent=2, default=str)
    print("\nsaved mi_unclipped_results.json")
