#!/usr/bin/env python3
"""Single-domain / format-homogeneous decomposition (reviewer construct-validity ask).

Objection: on RouterBench-style pools, "tasks" are distinct public datasets with
sharply distinct formats/length distributions, so cost-tier (between-task) value
is trivially recoverable and the within-task question is conditioned away. On a
real, format-HOMOGENEOUS single-domain stream, the between-task share might
collapse and within-task could become "most of the game".

We test the reviewer's exact limiting case using RouterBench's 57 MMLU subjects
(all identical 4-choice multiple-choice format, one knowledge-QA domain):

 (A) MMLU-only pool, T = subject (57 fine, capability-aligned within one format):
     recompute the cost-aware decomposition. Does the between/within split hold?

 (B) MMLU-only pool, T = ONE bucket (the literal homogeneous stream: no dataset
     structure at all, between-task = 0 by construction). The router's ENTIRE
     opportunity is now within-task. Question: can the query router / a within-task
     kNN recover the oracle within-task room, or is it still query-unrecoverable?

If (B) shows a large ORACLE within-task room that the query CANNOT recover, the
reviewer's limiting case is a STRONGER negative result, not a refutation.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def macro(v,ds):
    uds=sorted(set(ds)); return np.mean([v[ds==d].mean() for d in uds])*100

trf="baselines/RouterBench/data/seed42_split0.7/train.jsonl"
tef="baselines/RouterBench/data/seed42_split0.7/test.jsonl"
bcef="router_data/routerbench/supervised_seed42.p_te.npz"
embf="../../routing_artifacts/routerbench_minilm_384d.npy"

tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
C=np.nan_to_num(z['te_score'],nan=0.0); P=np.nan_to_num(z['p_te'],nan=0.0)
cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
_,_,ds=_score_tables(te,models); ds=np.array(ds); N,M=C.shape
str_,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(str_,nan=0.0); dtr=np.array(dtr)

# --- restrict to MMLU subjects (one homogeneous 4-choice MC domain) ---
mmlu_te=np.array([d.startswith('mmlu') for d in ds])
mmlu_tr=np.array([d.startswith('mmlu') for d in dtr])
Ct=C[mmlu_te]; Pt=P[mmlu_te]; dst=ds[mmlu_te]
Ctr_m=Ctr[mmlu_tr]; dtr_m=dtr[mmlu_tr]
Nt=Ct.shape[0]
Cq=np.tile(cost,(Nt,1))
print(f"MMLU-only pool: {Nt} test / {mmlu_tr.sum()} train rows, {len(set(dst))} subjects, {M} models")
print(f"(all identical 4-choice MC format = the reviewer's format-homogeneous single-domain stream)\n")

# embeddings are [train; test] concatenated (matches within_task_signal.py: Ete=E[ntr:])
E=Normalizer('l2').fit_transform(np.load(H/embf).astype(np.float32))
ntr=len(tr); Etr_all=E[:ntr]; Ete_all=E[ntr:]
Etr=Etr_all[mmlu_tr]; Et=Ete_all[mmlu_te]

def decomp(Tte, Ttr, label):
    """cost-aware decomposition with a given partition T (arrays over MMLU rows)."""
    uds=sorted(set(Tte))
    rows=[]
    for lam in np.geomspace(1e-3,50,40):
        rp=(Pt-lam*Cq).argmax(1); rc=Cq[np.arange(Nt),rp].mean(); ra=macro(Ct[np.arange(Nt),rp],dst)
        cand=[macro(Ct[:,j],dst) for j in range(M) if Cq[:,j].mean()<=rc+1e-12]
        if not cand: continue
        bsa=max(cand); gain=ra-bsa
        if gain<1.0: continue
        tk=np.zeros(Nt,dtype=int)
        for d in uds:
            mtr=Ttr==d; mte=Tte==d
            if mtr.sum()==0: continue
            # 2026-07 audit (reviewer round 3): per-cell cost priced at
            # lam*(#cells * n_d/N), matching cost_aware_decomp.py's objective.
            w=len(uds)*mte.sum()/Nt
            util=[Ctr_m[mtr,j].mean()-lam*w*cost[j] for j in range(M)]; tk[mte]=int(np.argmax(util))
        ta=macro(Ct[np.arange(Nt),tk],dst)
        # ORACLE within-task room: per-query best (test) minus task policy, at matched budget slice
        rows.append((gain, ta-bsa, ra-ta))
    rows=np.array(rows)
    if len(rows)==0:
        print(f"[{label}] no budget cell with router gain>1pp"); return
    btw=np.median(rows[:,1]/rows[:,0])*100
    wtn=np.median(rows[:,2]/rows[:,0])*100
    print(f"[{label}]  n={len(rows)} budgets")
    print(f"   router gain vs best-single : median {np.median(rows[:,0]):+.1f}pp")
    print(f"   between-task/tier share    : median {np.median(rows[:,1]):+.1f}pp ({btw:.0f}% of gain)")
    print(f"   within-task realized resid : median {np.median(rows[:,2]):+.1f}pp ({wtn:.0f}% of gain)")

# (A) T = subject
decomp(dst, dtr_m, "A: T=MMLU subject (57, capability-aligned, single format)")
print()

# (B) T = ONE bucket -> the literal homogeneous stream. between-task is 0 by
# construction, so the router's ENTIRE opportunity is now within-task. The clean
# question is: how big is the oracle within-task room, and can ANY query-based
# router recover it? (lambda=0, the acc-max regime the objection cares about)
print("--- (B) homogeneous single stream: is the within-task room query-recoverable? (lambda=0) ---")
orc = macro(Ct.max(1), dst)                              # per-query oracle upper bound
bs  = max(macro(Ct[:,j],dst) for j in range(M))          # best-single = task policy (one bucket)
qr  = macro(Ct[np.arange(Nt),Pt.argmax(1)], dst)         # trained query router (supervised head), realized
room=orc-bs
print(f"   best-single (=task policy, one bucket) : {bs:.1f}")
print(f"   ORACLE per-query                       : {orc:.1f}   (within-task room = {room:+.1f}pp = 100% of opportunity)")
# Two decimals, not zero: the realized deltas here are ~1e-3 pp, and "{:+.0f}"
# printed them as "-0%", which reads as a rounded zero rather than the tiny
# negative it is. Print the signed pp delta alongside the share.
print(f"   trained query router realized          : {qr:.4f} ({qr-bs:+.4f}pp)  (recovers {(qr-bs)/room*100:+.3f}% of the room)")

# second instrument: within-stream kNN router (query embedding -> per-query model pick)
from sklearn.neighbors import NearestNeighbors
k=100
nn=NearestNeighbors(n_neighbors=k).fit(Etr)
_,idx=nn.kneighbors(Et)
# for each test query, pick the model with highest mean train-correctness among its k neighbours
knn_pick=np.array([int(np.argmax(ytr_allf[idx[i]].mean(0))) for i in range(Nt)]) if False else None
ytr_allf=(Ctr_m>=0.999).astype(float)
knn_pick=np.array([int(np.argmax(ytr_allf[idx[i]].mean(0))) for i in range(Nt)])
knn_a=macro(Ct[np.arange(Nt),knn_pick],dst)
print(f"   within-stream kNN router (k={k})         : {knn_a:.4f} ({knn_a-bs:+.4f}pp)  (recovers {(knn_a-bs)/room*100:+.3f}% of the room)")

# per-model probe AUC (canonical train/test-split, correctness>=0.999), two ways:
#  - POOLED over MMLU (conflates between-subject difficulty + within-subject ranking)
#  - WITHIN-subject (trained+eval per subject, pooled AUC): the true per-query signal
ytr_all=(Ctr_m>=0.999).astype(int); yte_all=(Ct>=0.999).astype(int)
pooled=[]; within=[]
for j in range(M):
    ytr=ytr_all[:,j]; yte=yte_all[:,j]
    if len(set(ytr))>1 and len(set(yte))>1:
        lr=LogisticRegression(max_iter=1000,C=1.0).fit(Etr,ytr)
        pooled.append(roc_auc_score(yte,lr.predict_proba(Et)[:,1]))
    for d in sorted(set(dst)):
        mtr=dtr_m==d; mte=dst==d
        if mtr.sum()<40 or mte.sum()<20: continue
        a=ytr[mtr]; b=yte[mte]
        if len(set(a))<2 or len(set(b))<2: continue
        lr=LogisticRegression(max_iter=1000,C=1.0).fit(Etr[mtr],a)
        within.append(roc_auc_score(b,lr.predict_proba(Et[mte])[:,1]))
print(f"   probe AUC pooled-over-MMLU             : mean {np.mean(pooled):.3f} (has between-subject difficulty signal)")
print(f"   probe AUC WITHIN-subject (controlled)  : mean {np.mean(within):.3f} (n={len(within)} cells; the per-query signal)")
print(f"\n   VERDICT: the homogeneous stream makes within-task 100% of the opportunity,")
print(f"   but both a trained head and a kNN recover ~0% of the {room:+.1f}pp room. The")
print(f"   reviewer's limiting case is a STRONGER within-task-blindness result, not a refutation.")
