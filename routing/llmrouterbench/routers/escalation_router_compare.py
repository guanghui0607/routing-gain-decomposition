#!/usr/bin/env python3
"""Do REAL baseline routers beat query-length on the decision-relevant minority?

On the LRB benchmark (seed-42 split, lambda=0, MiniLM-384), we isolate the
ESCALATION subset -- the queries where the train-selected task-default best
model FAILS but some model succeeds (the only queries where per-query routing
can possibly help) -- and compare actual routers two ways:

  (A) escalation-subset accuracy: of the escalation queries, the fraction on
      which the router's pick is a model that answers correctly. (Random pick
      and the task-default both score ~0 here by construction; a router with
      real per-query skill scores high.)

  (B) escalation PR-AUC: each router emits a per-query "escalate" score
      (how much it prefers a non-default model = max_off-default utility minus
      default utility); we score that against the true escalation label with
      PR-AUC (random = prevalence) and best F1.

Routers compared, all real baselines on the same ruler:
  length   : train-selected best model per query-length quintile (no embedding)
  head     : supervised PCA-96 logistic head (the paper's learned router)
  prox     : ProxRouter (K=32 cluster-prior kernel, faithful reimpl.)
  knn      : within-task embedding kNN (k=50) group-mean argmax

If length matches or beats the learned routers on BOTH, the per-query signal
they share is coarse difficulty, not semantic content.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import average_precision_score, precision_recall_curve
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl
EPS = 1e-9
BASE = H / "baselines/AvengersPro/data/seed42_split0.7"
EMB = H / "../../routing_artifacts/ec2_minilm_384d.npy"

tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
P_head = np.nan_to_num(z['p_te'], nan=0.0)          # supervised head scores
trs, _, trds = _score_tables(tr, models)
tes, tec, teds = _score_tables(te, models)
Ctr = np.nan_to_num(trs, nan=0.0); Cte = np.nan_to_num(tes, nan=0.0)
trds = np.array(trds); teds = np.array(teds)
N = len(te); tev = ~np.isnan(tes)
correct_te = Cte > 0.5
any_correct = correct_te.any(1)

emb = np.load(EMB).astype(np.float32); nrm = Normalizer('l2')
Etr = nrm.fit_transform(emb[:len(tr)]); Ete = nrm.transform(emb[len(tr):])

# --- task-default: train-selected best-single per task ---
default = np.zeros(N, dtype=int)
for d in sorted(set(teds)):
    m_tr = trds == d
    if m_tr.sum() == 0:
        continue
    default[teds == d] = int(np.argmax([Ctr[m_tr, j].mean() for j in range(M)]))
default_correct = correct_te[np.arange(N), default]

# --- escalation label: default fails but some model wins ---
escal = (~default_correct) & any_correct
prev = escal.mean()

# ---------- router per-query pick + escalate-score ----------
def length_scores():
    def qlen(r):
        q = r.get('query') or r.get('prompt') or r.get('question') or ''
        return len(str(q))
    Ltr = np.array([qlen(r) for r in tr]); Lte = np.array([qlen(r) for r in te])
    edges = np.quantile(Ltr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(Ltr, edges) - 1, 0, 4); bte = np.clip(np.digitize(Lte, edges) - 1, 0, 4)
    # per-bin best model (lambda=0) -> constant score profile per bin
    S = np.zeros((N, M))
    for b in range(5):
        acc = np.array([Ctr[btr == b, j].mean() if (btr == b).sum() else 0 for j in range(M)])
        S[bte == b] = acc
    return S

def head_scores():
    return P_head

def prox_scores(K=32, inv_tau=20.0):
    km = KMeans(K, n_init=10, random_state=42).fit(Etr); lab = km.labels_
    cen = Normalizer('l2').fit_transform(km.cluster_centers_)
    V = np.full((K, M), np.nan)
    for c in range(K):
        m = lab == c
        if m.sum():
            V[c] = Ctr[m].mean(0)
    var = np.nanvar(V, 1); var = np.nan_to_num(var, nan=np.nanmean(var)); pinv = 1.0 / (var + 1e-3)
    Vf = np.nan_to_num(V, nan=np.nanmean(V)); Dist = 1 - Ete @ cen.T; out = np.zeros((N, M))
    for i in range(N):
        w = pinv * np.exp(-Dist[i] * inv_tau); w /= (w.sum() + EPS); out[i] = (w[:, None] * Vf).sum(0)
    return out

def knn_scores(k=50):
    S = np.zeros((N, M))
    for d in sorted(set(teds)):
        tr_idx = np.where(trds == d)[0]; te_idx = np.where(teds == d)[0]
        if len(tr_idx) == 0:
            continue
        nn = NearestNeighbors(n_neighbors=min(k, len(tr_idx))).fit(Etr[tr_idx])
        _, nbr = nn.kneighbors(Ete[te_idx])
        for ii, q in enumerate(te_idx):
            S[q] = Ctr[tr_idx[nbr[ii]]].mean(0)
    return S

ROUTERS = [("length", length_scores()), ("head", head_scores()),
           ("prox", prox_scores()), ("knn", knn_scores())]

print(f"LRB seed-42, lambda=0, MiniLM-384. N={N}, escalation prevalence={prev:.3f} "
      f"(n={escal.sum()})\n")
print(f"  {'router':<8}{'esc-subset acc':>16}{'esc PR-AUC':>13}{'(random)':>10}{'best F1':>9}")
print("  " + "-" * 56)
for name, S in ROUTERS:
    Smask = np.where(tev, S, -1e9)
    pick = Smask.argmax(1)
    # (A) accuracy on escalation subset
    acc_esc = correct_te[np.arange(N), pick][escal].mean()
    # (B) escalate score = best off-default score - default score
    off = Smask.copy(); off[np.arange(N), default] = -1e9
    esc_score = off.max(1) - S[np.arange(N), default]
    pr = average_precision_score(escal.astype(int), esc_score)
    p, r, _ = precision_recall_curve(escal.astype(int), esc_score)
    f1 = float(np.nanmax(2 * p * r / (p + r + 1e-12)))
    print(f"  {name:<8}{acc_esc:>16.3f}{pr:>13.3f}{prev:>10.3f}{f1:>9.3f}")
print("\nRandom-pick escalation-subset accuracy baseline "
      f"= mean any-correct rate among off-default models on escalation rows.")
