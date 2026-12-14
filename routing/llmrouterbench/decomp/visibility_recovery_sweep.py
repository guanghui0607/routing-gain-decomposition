#!/usr/bin/env python3
"""Visibility -> recovery sweep: merge LRB dataset pairs into pseudo-tasks and
measure, for each merged bucket, the three diagnostic numbers:

  room       = per-query oracle - bucket-best-single (macro over the 2 halves)
  visibility = AUC of a query-embedding classifier for the sub-population
  recovery   = within-bucket kNN(k=50) routing gain over bucket-best single
               (+ length-rule gain, to test whether recovery is tier-matching)

Prediction (Prop info): recovery tracks the query-visible structure -- merged
buckets whose halves have DIFFERENT best models and visible boundaries show
real recovery; real tasks (no visible within-boundary) sit at ~0. Bootstrap
(500 resamples of the test rows) gives a CI on the kNN gain.

Pairs are chosen to span visibility and best-model divergence; the LRB
seed-42 split and MiniLM-384 embedding are the paper's canonical ruler.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

BASE = H / "baselines/AvengersPro/data/seed42_split0.7"
EMB = H / "../../routing_artifacts/ec2_minilm_384d.npy"
B = 500
rng = np.random.RandomState(42)

PAIRS = [
    ('simpleqa', 'livecodebench'),   # short QA vs long code   (max visibility)
    ('simpleqa', 'mmlupro'),         # QA vs MC knowledge
    ('simpleqa', 'hle'),             # easy QA vs frontier-hard
    ('arenahard', 'livecodebench'),  # chat vs code
    ('mmlupro', 'livecodebench'),    # MC vs code
    ('mmlupro', 'hle'),              # same-format, different difficulty
    ('arenahard', 'gpqa'),           # same best model (gemini) - control
    ('mmlupro', 'tau2'),             # same best model (gpt-5)  - control
]

tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
strs, _, trds = _score_tables(tr, models); tes, _, teds = _score_tables(te, models)
Ctr_all = np.nan_to_num(strs, nan=0.0); Cte_all = np.nan_to_num(tes, nan=0.0)
trds = np.array(trds); teds = np.array(teds)
emb = np.load(EMB).astype(np.float32); nrm = Normalizer('l2')
Etr_all = nrm.fit_transform(emb[:len(tr)]); Ete_all = nrm.transform(emb[len(tr):])


def qlen(r):
    q = r.get('query') or r.get('prompt') or r.get('question') or ''
    return len(str(q))
Ltr_all = np.log1p([qlen(r) for r in tr]); Lte_all = np.log1p([qlen(r) for r in te])


def macro2(corr, s):
    return np.mean([corr[s == k].mean() for k in (0, 1)]) * 100


print(f"LRB seed-42, MiniLM-384, kNN k=50, {B} bootstrap resamples per pair\n")
print(f"  {'pair':<28}{'vis':>6}{'room':>7}{'kNN gain [95% CI]':>20}{'len gain':>9}{'same best?':>11}")
print("  " + "-" * 84)
for a, b in PAIRS:
    mtr = np.isin(trds, [a, b]); mte = np.isin(teds, [a, b])
    Xtr, Xte = Etr_all[mtr], Ete_all[mte]
    LTr, LTe = np.asarray(Ltr_all)[mtr], np.asarray(Lte_all)[mte]
    CTr, CTe = Ctr_all[mtr], Cte_all[mte]
    str_, ste = (trds[mtr] == b).astype(int), (teds[mte] == b).astype(int)
    nte = mte.sum()
    # best model of each half (train): same-best pairs are the control rows
    ba = int(np.argmax([CTr[str_ == 0, j].mean() for j in range(M)]))
    bb = int(np.argmax([CTr[str_ == 1, j].mean() for j in range(M)]))
    # visibility
    lr = LogisticRegression(max_iter=2000).fit(Xtr, str_)
    vis = roc_auc_score(ste, lr.predict_proba(Xte)[:, 1])
    # bucket-best single + oracle + kNN + length picks
    bs_j = int(np.argmax([CTr[:, j].mean() for j in range(M)]))
    nn = NearestNeighbors(n_neighbors=min(50, mtr.sum())).fit(Xtr)
    _, nbr = nn.kneighbors(Xte)
    kpick = np.array([int(np.argmax(CTr[nbr[i]].mean(0))) for i in range(nte)])
    edges = np.quantile(LTr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(LTr, edges) - 1, 0, 4)
    bte_ = np.clip(np.digitize(LTe, edges) - 1, 0, 4)
    lbin = [int(np.argmax([CTr[btr == q, j].mean() if (btr == q).sum() else 0
                           for j in range(M)])) for q in range(5)]
    lpick = np.array([lbin[q] for q in bte_])
    # point estimates
    bs = macro2(CTe[:, bs_j] > 0.5, ste)
    orc = macro2((CTe > 0.5).any(1), ste)
    lgain = macro2(CTe[np.arange(nte), lpick] > 0.5, ste) - bs
    # bootstrap the kNN gain
    gains = []
    for _ in range(B):
        r = rng.randint(0, nte, nte)
        s = ste[r]
        if len(set(s)) < 2:
            continue
        gains.append(macro2(CTe[r, kpick[r]] > 0.5, s) - macro2(CTe[r, bs_j] > 0.5, s))
    gains = np.array(gains)
    lo, hi = np.percentile(gains, [2.5, 97.5])
    same = "yes" if ba == bb else "no"
    print(f"  {a+'+'+b:<28}{vis:>6.3f}{orc-bs:>7.1f}{np.mean(gains):>+9.1f} [{lo:+.1f},{hi:+.1f}]{lgain:>+9.1f}{same:>9}")
print("\n  vis = sub-population AUC from query embedding; room = oracle - bucket best-single;")
print("  same best? = both halves share the same train-best model (expect ~0 recovery).")
