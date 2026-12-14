#!/usr/bin/env python3
"""POSITIVE CONTROL: when the win boundary IS query-visible, does the same
pipeline that reports ~0 within-task signal light up?

Construction (the user's scenario, built from real data): merge two LRB
datasets with DIFFERENT best models into one pseudo-task --
  easy half : simpleqa       (best = gemini-2.5-pro, median len ~87 chars)
  hard half : livecodebench  (best = gpt-5,          median len ~1836 chars)
Within the merged bucket the correct model depends on which sub-population a
query comes from, and that boundary is visible on the query surface.

We then run the EXACT probes used for the negative result, treating the
merged bucket as ONE task:
  (1) within-bucket per-model correctness probe AUC (cross-fit logistic on
      MiniLM-384) -- negative result on real tasks: 0.54-0.65
  (2) within-bucket kNN (k=50) routing gain over the bucket-best single
      model -- negative result on real tasks: -3.6..+2.8pp, mean -0.09
  (3) a 1-d LENGTH probe/router on the same targets -- if length alone
      matches the embedding, the "signal" is tier/difficulty, not semantics.

Expected if the pipeline is sound: (1) and (2) jump far above the real-task
band, and (3) matches (1)/(2). That result validates the estimator (kills
"your probe is broken") and shows the recovered signal is coarse
population-matching -- between-capability matching in disguise.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

EASY, HARD = 'simpleqa', 'livecodebench'
BASE = H / "baselines/AvengersPro/data/seed42_split0.7"
EMB = H / "../../routing_artifacts/ec2_minilm_384d.npy"

tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
strs, _, trds = _score_tables(tr, models); tes, _, teds = _score_tables(te, models)
Ctr = np.nan_to_num(strs, nan=0.0); Cte = np.nan_to_num(tes, nan=0.0)
trds = np.array(trds); teds = np.array(teds)
emb = np.load(EMB).astype(np.float32); nrm = Normalizer('l2')
Etr_all = nrm.fit_transform(emb[:len(tr)]); Ete_all = nrm.transform(emb[len(tr):])


def qlen(r):
    q = r.get('query') or r.get('prompt') or r.get('question') or ''
    return len(str(q))
Ltr_all = np.array([qlen(r) for r in tr], float); Lte_all = np.array([qlen(r) for r in te], float)

# ---- merged pseudo-task ----
mtr = np.isin(trds, [EASY, HARD]); mte = np.isin(teds, [EASY, HARD])
Xtr, Xte = Etr_all[mtr], Ete_all[mte]
LTr, LTe = Ltr_all[mtr], Lte_all[mte]
CTr, CTe = Ctr[mtr], Cte[mte]
sub_tr = (trds[mtr] == HARD).astype(int); sub_te = (teds[mte] == HARD).astype(int)
ntr, nte = mtr.sum(), mte.sum()
print(f"Merged pseudo-task: {EASY} (easy) + {HARD} (hard); train {ntr}, test {nte}")
print(f"  hard-half share: train {sub_tr.mean():.2f}, test {sub_te.mean():.2f}\n")

# (0) is the sub-population query-visible? (sanity: should be ~1.0)
lr = LogisticRegression(max_iter=2000).fit(Xtr, sub_tr)
auc_emb_pop = roc_auc_score(sub_te, lr.predict_proba(Xte)[:, 1])
lr1 = LogisticRegression(max_iter=2000).fit(np.log1p(LTr)[:, None], sub_tr)
auc_len_pop = roc_auc_score(sub_te, lr1.predict_proba(np.log1p(LTe)[:, None])[:, 1])
print(f"(0) sub-population visibility: emb AUC {auc_emb_pop:.3f} | length AUC {auc_len_pop:.3f}")

# (1) within-bucket per-model correctness probe AUC (same recipe as tab:pertask)
def probe_auc(feats_tr, feats_te):
    aucs = []
    for j in range(M):
        ytr = (CTr[:, j] > 0.5).astype(int); yte = (CTe[:, j] > 0.5).astype(int)
        if len(set(ytr)) < 2 or len(set(yte)) < 2:
            continue
        sc = StandardScaler().fit(feats_tr)
        lr = LogisticRegression(max_iter=2000).fit(sc.transform(feats_tr), ytr)
        aucs.append(roc_auc_score(yte, lr.predict_proba(sc.transform(feats_te))[:, 1]))
    return float(np.mean(aucs)), len(aucs)

auc_emb, n1 = probe_auc(Xtr, Xte)
auc_len, _ = probe_auc(np.log1p(LTr)[:, None], np.log1p(LTe)[:, None])
print(f"(1) within-bucket probe AUC: emb {auc_emb:.3f} | length-only {auc_len:.3f} "
      f"(real-task band: 0.54-0.65)")

# (2) within-bucket kNN routing gain over bucket-best single (same recipe as audit)
def macro2(corr, sub):
    return np.mean([corr[sub == s].mean() for s in (0, 1)]) * 100  # equal-weight the two halves

best_single = int(np.argmax([CTr[:, j].mean() for j in range(M)]))
bs = macro2(CTe[:, best_single] > 0.5, sub_te)
nn = NearestNeighbors(n_neighbors=50).fit(Xtr)
_, nbr = nn.kneighbors(Xte)
pick = np.array([int(np.argmax(CTr[nbr[i]].mean(0))) for i in range(nte)])
knn = macro2(CTe[np.arange(nte), pick] > 0.5, sub_te)
# length rule: quintile bins, per-bin argmax
edges = np.quantile(LTr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
btr = np.clip(np.digitize(LTr, edges) - 1, 0, 4); bte = np.clip(np.digitize(LTe, edges) - 1, 0, 4)
lbin = [int(np.argmax([CTr[btr == b, j].mean() if (btr == b).sum() else 0 for j in range(M)]))
        for b in range(5)]
lpick = np.array([lbin[b] for b in bte])
lenr = macro2(CTe[np.arange(nte), lpick] > 0.5, sub_te)
orc = macro2((CTe > 0.5).any(1), sub_te)
print(f"(2) within-bucket routing (macro over the two halves):")
print(f"    bucket-best single ({models[best_single]}): {bs:.1f}")
print(f"    kNN k=50 gain: {knn - bs:+.1f}pp -> {knn:.1f}   (real-task band: -3.6..+2.8)")
print(f"    LENGTH rule gain: {lenr - bs:+.1f}pp -> {lenr:.1f}")
print(f"    per-query oracle: {orc:.1f}")
print(f"\nREADING: if emb/length probe AUC and kNN/length gains jump far above the")
print(f"real-task band, the pipeline detects query-visible signal when it exists;")
print(f"length matching emb shows the recovered signal is population/tier matching.")
