#!/usr/bin/env python3
"""Per-dataset within-task probe AUC (supplement tab:pertask, probe-AUC column).

Protocol: for each (dataset, model), train a logistic-regression probe on
MiniLM-384d query embeddings WITHIN the dataset's train split to predict that
model's binarized correctness, evaluate AUC on the dataset's test split; report
the per-dataset mean over models with both classes present in train and test.

NOT identical to mi/within_task_signal.py, in two ways that matter:
  (1) a single fixed seed=42 70/30 split here, vs cross-fitting there -- so
      these are NOT cross-fit AUCs;
  (2) correctness binarized at >=0.5 here vs >=0.999 there.
The per-task column is therefore not numerically comparable to the aggregate
0.795/0.622 figures; it is read only for its spread across tasks.

Added during the 2026-07 numeric audit: tab:pertask previously had no
committed script and its probe-AUC column did not reproduce (stale values
from an unpreserved run). This script is now the canonical source.
"""
import sys, numpy as np
from pathlib import Path
_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.metrics import roc_auc_score
from pareto_macro import _score_tables, _load_jsonl

tr = _load_jsonl(_HERE/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te = _load_jsonl(_HERE/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z = np.load(_HERE/"router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = list(z['models'])
C_tr, _, trds = _score_tables(tr, models); C_te, _, teds = _score_tables(te, models)
trds = np.array(trds); teds = np.array(teds)
C_tr = (np.nan_to_num(C_tr, nan=0.0) >= 0.5).astype(int)
C_te = (np.nan_to_num(C_te, nan=0.0) >= 0.5).astype(int)
E = Normalizer('l2').fit_transform(
    np.load(_HERE/"../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32))
ntr = len(tr); Etr, Ete = E[:ntr], E[ntr:]

print(f"{'task':20s} {'n_te':>6s} {'probeAUC':>9s}")
for d in sorted(set(trds)):
    mtr, mte = trds == d, teds == d
    aucs = []
    for m in range(len(models)):
        ytr, yte = C_tr[mtr, m], C_te[mte, m]
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        lr = LogisticRegression(max_iter=2000).fit(Etr[mtr], ytr)
        aucs.append(roc_auc_score(yte, lr.predict_proba(Ete[mte])[:, 1]))
    print(f"{d:20s} {int(mte.sum()):>6d} {np.mean(aucs):>9.2f}")
