#!/usr/bin/env python3
"""Recompute tab:ladder-pr: does query LENGTH match/beat the MiniLM embedding
on the minority-sensitive metric (PR-AUC + best F1) for the routing-relevant
corner cases?  This reproduces the supplement table that had no committed
source, on the canonical LRB seed-42 split + MiniLM-384 embedding.

Three task-controlled corner-case targets (positive = the minority):
  needs escalation : task-default (train-selected best-single-per-task) FAILS
                     on x but some model succeeds.
  needs frontier   : the per-query best model M*(x) is a frontier model
                     (>= claude-sonnet-4 tier, i.e. one of the strong models).
  none-correct     : NO model answers x correctly.

For each target we compare two pre-generation features:
  emb : 384-d MiniLM query embedding (standardized)
  len : query character length (1-d)
class-balanced logistic, 5-fold stratified CV, pooled out-of-fold scores;
report PR-AUC (random baseline = prevalence) and best achievable F1.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, precision_recall_curve
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

BASE = H / "baselines/AvengersPro/data/seed42_split0.7"
EMB = H / "../../routing_artifacts/ec2_minilm_384d.npy"
# "frontier tier" = strong models whose per-query win means real escalation
FRONTIER = {'claude-sonnet-4', 'gpt-5', 'gemini-2.5-pro', 'deepseek-r1-0528',
            'qwen3-235b-a22b-thinking-2507'}

tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
# full score matrix (train+test) on the same split
strs, _, trds = _score_tables(tr, models); tes, _, teds = _score_tables(te, models)
C = np.vstack([np.nan_to_num(strs, nan=0.0), np.nan_to_num(tes, nan=0.0)])
ds = np.array(list(trds) + list(teds))
emb = np.load(EMB).astype(np.float32)
assert len(emb) == len(C), (len(emb), len(C))


def qlen(r):
    q = r.get('query') or r.get('prompt') or r.get('question') or ''
    return len(str(q))
L = np.array([qlen(r) for r in tr] + [qlen(r) for r in te], dtype=float)

# task-default: train-selected best-single-per-task (per dataset, on train rows)
ntr = len(tr)
is_tr = np.arange(len(C)) < ntr
default = np.zeros(len(C), dtype=int)
for d in sorted(set(ds)):
    m_tr = (ds == d) & is_tr
    if m_tr.sum() == 0:
        continue
    best = int(np.argmax([C[m_tr, j].mean() for j in range(M)]))
    default[ds == d] = best

frontier_idx = [j for j, m in enumerate(models) if m in FRONTIER]
correct = C > 0.5                       # binary correctness

# --- targets (positive = minority corner case) ---
default_correct = correct[np.arange(len(C)), default]
any_correct = correct.any(1)
y_escalation = (~default_correct & any_correct).astype(int)
# needs frontier: some frontier model is correct AND no cheaper model is
cheap_idx = [j for j in range(M) if j not in frontier_idx]
frontier_correct = correct[:, frontier_idx].any(1)
cheap_correct = correct[:, cheap_idx].any(1) if cheap_idx else np.zeros(len(C), bool)
y_frontier = (frontier_correct & ~cheap_correct).astype(int)
y_none = (~any_correct).astype(int)

TARGETS = [("needs escalation", y_escalation),
           ("needs frontier", y_frontier),
           ("none-correct", y_none)]
FEATS = [("emb", StandardScaler().fit_transform(emb)),
         ("len", L[:, None])]


def cv_scores(X, y):
    """pooled out-of-fold predicted probabilities, class-balanced logistic."""
    oof = np.zeros(len(y))
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    for tri, tei in skf.split(X, y):
        sc = StandardScaler().fit(X[tri])
        lr = LogisticRegression(max_iter=2000, class_weight='balanced')
        lr.fit(sc.transform(X[tri]), y[tri])
        oof[tei] = lr.predict_proba(sc.transform(X[tei]))[:, 1]
    return oof


def best_f1(y, s):
    p, r, _ = precision_recall_curve(y, s)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(np.nanmax(f1))


print(f"LRB seed-42, N={len(C)}, MiniLM-384, 5-fold CV, class-balanced logistic\n")
print(f"  {'corner case':<18}{'prev':>6}{'feat':>6}{'PR-AUC':>8}{'F1':>7}")
print("  " + "-" * 46)
for tname, y in TARGETS:
    prev = y.mean()
    for fname, X in FEATS:
        s = cv_scores(X, y)
        pr = average_precision_score(y, s)
        f1 = best_f1(y, s)
        print(f"  {tname:<18}{prev:>6.2f}{fname:>6}{pr:>8.3f}{f1:>7.3f}")
    print()
