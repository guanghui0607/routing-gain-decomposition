#!/usr/bin/env python3
"""Within-task MI when none-correct queries are RETAINED as an explicit class.

Why this exists. The cheapest-correct target M*(x) is only defined when some
model is correct, so `mi/mi_within_between.py` estimates the within-task bound on
the routable subset (`has = correct.any(1)`). That conditioning is not free: it
drops 17.8% of LRB and 3.5% of RB. A reviewer asked the right question -- if the
none-correct queries are exactly the hard ones, might the embedding predict
*them* even if it cannot rank models, so that excluding them hides recoverable
within-task signal?

This script answers it by adding an (M+1)-th label, "no model correct", and
re-estimating on ALL queries. Everything else is held identical to the shipped
estimator: same L2-normalized MiniLM features, same cross-fit cross-entropy
(`cross_fit_ce`), same H - CE lower bound clipped at 0, same >=50-row per-task
filter, same query-weighted pooling, same denominator convention (mean
H(label|T), the label's own entropy, not log2 K).

Result (committed run, see results/none_correct_class_results.txt):
  LRB  routable-only 2.00%  ->  none-correct as class 2.53%
  RB   routable-only 1.57%  ->  none-correct as class 1.48%
The extra class adds detectable-but-tiny signal on LRB and none on RB: the
none-correct queries are mildly identifiable (they concentrate in the hard
datasets, which the embedding already tells apart via task identity), but the
within-task figure stays in the same near-zero regime either way. The reported
conditioning is therefore not what keeps the within-task column small.

The routable-only column reproduces mi_within_between.py exactly (2.00/1.57),
which is the check that this harness is faithful to the shipped one.

CPU-only, ~1 minute. Run from routing/llmrouterbench.
"""
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from pareto_macro import _load_jsonl, _score_tables  # noqa: E402
from sklearn.preprocessing import Normalizer  # noqa: E402


def _borrow_estimator():
    """Take Hdist/cross_fit_ce from the shipped script without running it.

    mi_within_between.py calls run() at module level (no __main__ guard), so a
    plain import would re-print its whole table into this script's output. We
    exec only the source above those calls, which is exactly the estimator
    definitions -- guaranteeing this script uses the same code path rather than
    a re-implementation of it.
    """
    src = (HERE / "mi" / "mi_within_between.py").read_text()
    head = src.split('\nrun("')[0]
    ns = {"__file__": str(HERE / "mi" / "mi_within_between.py"), "__name__": "_mwb"}
    exec(compile(head, "mi_within_between.py", "exec"), ns)
    return ns["Hdist"], ns["cross_fit_ce"]


Hdist, cross_fit_ce = _borrow_estimator()

POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
     "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
     "router_data/supervised_pca96_seed42.p_te.npz",
     "../../routing_artifacts/ec2_minilm_384d.npy"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
     "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
     "router_data/routerbench/supervised_seed42.p_te.npz",
     "../../routing_artifacts/routerbench_minilm_384d.npy"),
]


def within_bound(X, y_all, ds, keep):
    """Query-weighted mean of per-task (H - CE), and of per-task H."""
    Is, Hs, ws = [], [], []
    for t in sorted(set(ds)):
        idx = np.where((ds == t) & keep)[0]
        if len(idx) < 50:
            continue
        y = y_all[idx]
        uy = np.unique(y)
        remap = {v: i for i, v in enumerate(uy)}
        yr = np.array([remap[v] for v in y])
        Kt = len(uy)
        H = Hdist(yr, Kt) if Kt >= 2 else 0.0
        if Kt < 2:                     # one label in this task -> no within info
            Is.append(0.0); Hs.append(0.0); ws.append(len(idx)); continue
        ce = cross_fit_ce(X[idx], yr, Kt, seed=0)
        if ce is None:
            continue
        Is.append(max(0.0, H - ce)); Hs.append(H); ws.append(len(idx))
    I = np.average(Is, weights=ws)
    Hm = np.average(Hs, weights=ws)
    return I, Hm, 100.0 * I / Hm


def run(name, trp, tep, bcep, embp):
    rows = _load_jsonl(HERE / trp) + _load_jsonl(HERE / tep)
    z = np.load(HERE / bcep, allow_pickle=True)
    models = [str(x) for x in z["models"]]
    s, c, ds = _score_tables(rows, models)
    ds = np.array(ds)
    emb = np.load(HERE / embp).astype(np.float32)[:len(rows)]
    X = Normalizer("l2").fit_transform(emb)

    correct = np.nan_to_num(s, nan=0.0) >= 0.999
    cost = np.where(np.isnan(c), 1e9, c)
    has = correct.any(1)
    Mstar = np.where(correct, cost, 1e18).argmin(1)
    Mstar_aug = np.where(has, Mstar, len(models))   # (M+1)-th class

    n = len(has)
    print(f"\n== {name} (M={len(models)}, tasks={len(set(ds))}, N={n}) ==")
    print(f"  none-correct: {int((~has).sum())}/{n} = {100*(~has).mean():.1f}%"
          f"   (routable {100*has.mean():.1f}%)")
    for tag, y, keep in [("routable-only (as shipped)", Mstar, has),
                         ("none-correct as own class", Mstar_aug,
                          np.ones(n, dtype=bool))]:
        I, Hm, pct = within_bound(X, y, ds, keep)
        print(f"  {tag:28s}: I(phi;label|T) >= {I:.4f} bits"
              f"   H(label|T)={Hm:.3f}   -> {pct:.2f}%")


if __name__ == "__main__":
    print("Within-task MI: does excluding none-correct queries hide signal?")
    for p in POOLS:
        run(*p)
    print("\nBoth pools stay in the same near-zero within-task regime; the "
          "routable conditioning is not what makes the column small.")
