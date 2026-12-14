#!/usr/bin/env python3
"""Worked example: the three-number routing diagnostic on a merged 'math task'.

Scenario (user-proposed): one task containing two visibly different
populations -- GSM8K grade-school arithmetic (easy) + MATH-500 competition
math (advanced) -- served by the same 8-model answer-side pool
(archive/paper_v2). The arithmetic/advanced boundary is real and
query-visible; does that make within-task routing work?

Diagnostic (computable pre-deployment from a labeled sample):
  1) ROOM       = per-query oracle - best-single (anything to win?)
  2) VISIBILITY = probe AUC of query -> sub-population / per-model correctness
  3) RECOVERY   = gain of query-only routers (kNN, length rule) over
                  best-single, plus the cost-axis alternative
                  (population classifier -> cheap for arithmetic,
                  frontier for advanced).

Finding (this pool): boundary visibility is near-perfect (AUC ~0.98) but the
ACCURACY room is tiny (+4pp) and per-query recovery ~0 -- knowing "this is
advanced math" says how hard it is, not which of 8 models cracks it. The
payoff of the visible boundary is on the COST axis (~1.7x cheaper at ~-0.8pp),
i.e. cost-tier matching, exactly as Prop 1 predicts.

Bootstrap: 1000 resamples of the test split for CIs on the key numbers.
"""
import json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score

H = Path(__file__).resolve().parents[1]
PV2 = H / "../../archive/paper_v2"
rng = np.random.RandomState(42)
B = 1000  # bootstrap resamples

g = [json.loads(l) for l in open(PV2 / 'gsm8k_8m.jsonl')]
mm = [json.loads(l) for l in open(PV2 / 'math500_8m.jsonl')]
models = sorted(g[0]['models'].keys())
M = len(models)

def C_of(rows):
    return np.array([[float(r['models'].get(x, {}).get('correct') or 0) for x in models]
                     for r in rows])
def cost_of(rows):
    return np.array([[float(r['models'].get(x, {}).get('cost') or 0) for x in models]
                     for r in rows])

C = np.vstack([C_of(g), C_of(mm)])
cost = np.vstack([cost_of(g), cost_of(mm)])
E = np.vstack([Normalizer('l2').fit_transform(np.load(PV2 / 'gsm8k_emb.npy').astype(np.float32)),
               Normalizer('l2').fit_transform(np.load(PV2 / 'math_emb.npy').astype(np.float32))])
L = np.log1p([len(r['question']) for r in g] + [len(r['question']) for r in mm])
sub = np.concatenate([np.zeros(len(g)), np.ones(len(mm))]).astype(int)
N = len(C)
idx = rng.permutation(N); ntr = int(0.7 * N)
tr_i, te_i = idx[:ntr], idx[ntr:]

def macro2(corr, s):
    return np.mean([corr[s == k].mean() for k in (0, 1)]) * 100

# ---- point estimates ----
bs_j = int(np.argmax([C[tr_i, j].mean() for j in range(M)]))
sub_lr = LogisticRegression(max_iter=2000).fit(E[tr_i], sub[tr_i])
vis_emb = roc_auc_score(sub[te_i], sub_lr.predict_proba(E[te_i])[:, 1])

aucs_e = []
for j in range(M):
    ytr, yte = (C[tr_i, j] > 0.5).astype(int), (C[te_i, j] > 0.5).astype(int)
    if len(set(ytr)) < 2 or len(set(yte)) < 2:
        continue
    sc = StandardScaler().fit(E[tr_i])
    p = LogisticRegression(max_iter=2000).fit(sc.transform(E[tr_i]), ytr)
    aucs_e.append(roc_auc_score(yte, p.predict_proba(sc.transform(E[te_i]))[:, 1]))

nn = NearestNeighbors(n_neighbors=50).fit(E[tr_i])
_, nbr = nn.kneighbors(E[te_i])
knn_pick = np.array([int(np.argmax(C[tr_i][nbr[i]].mean(0))) for i in range(len(te_i))])
# cheap tier = train-selected best model among those <=25% of the frontier's cost
mcost = cost.mean(0)
cheap_cands = [j for j in range(M) if mcost[j] <= 0.25 * mcost[bs_j]]
cheap = cheap_cands[int(np.argmax([C[tr_i][sub[tr_i] == 0, j].mean() for j in cheap_cands]))]
pop_pick = np.where(sub_lr.predict(E[te_i]) == 0, cheap, bs_j)

# ---- bootstrap over the test set ----
te_sub = sub[te_i]
stats = {k: [] for k in ['room', 'knn_gain', 'pop_acc_drop', 'cost_ratio']}
for _ in range(B):
    b = rng.randint(0, len(te_i), len(te_i))
    # keep both halves represented
    if len(set(te_sub[b])) < 2:
        continue
    s = te_sub[b]; T = te_i[b]
    bs = macro2(C[T, bs_j] > 0.5, s)
    orc = macro2((C[T] > 0.5).any(1), s)
    knn = macro2(C[T, knn_pick[b]] > 0.5, s)
    pop = macro2(C[T, pop_pick[b]] > 0.5, s)
    stats['room'].append(orc - bs)
    stats['knn_gain'].append(knn - bs)
    stats['pop_acc_drop'].append(bs - pop)
    stats['cost_ratio'].append(cost[T, bs_j].mean() / max(cost[T, pop_pick[b]].mean(), 1e-12))

def ci(v):
    v = np.array(v); return f"{np.mean(v):+.1f} [{np.percentile(v,2.5):+.1f},{np.percentile(v,97.5):+.1f}]"
def ci_ratio(v):
    v = np.array(v); return f"{np.mean(v):.2f}x [{np.percentile(v,2.5):.2f},{np.percentile(v,97.5):.2f}]"

print(f"Merged math task: GSM8K({len(g)}) + MATH-500({len(mm)}), {M}-model pool, "
      f"70/30 split, {B} bootstrap resamples\n")
print(f"1) ROOM   oracle - best-single({models[bs_j]}): {ci(stats['room'])} pp")
print(f"2) VISIBILITY  arithmetic/advanced boundary: emb AUC {vis_emb:.3f}")
print(f"   within-merged-task per-model probe AUC: {np.mean(aucs_e):.3f} "
      f"(real-task dead band 0.54-0.65)")
print(f"3) RECOVERY  kNN k=50 gain over best-single: {ci(stats['knn_gain'])} pp")
print(f"   COST axis: pop-router (arith->{models[cheap]}, adv->{models[bs_j]}):")
print(f"     accuracy cost {ci(stats['pop_acc_drop'])} pp cheaper by {ci_ratio(stats['cost_ratio'])}")
