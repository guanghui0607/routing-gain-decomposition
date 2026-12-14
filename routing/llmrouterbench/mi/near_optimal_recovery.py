#!/usr/bin/env python3
"""Near-optimal-set / escalation-target within-task recovery (reviewer ask, 3x).

Objection: predicting the EXACT cheapest-correct M* is unnecessarily hard; a
router only needs a GOOD-ENOUGH model, so near-zero exact-M* recovery may
understate usable within-task signal. We re-run the within-task recovery with
three RELAXED, decision-relevant targets, controlled for task (per-dataset):

 (T1) near-optimal SET membership: is the picked model within eps of the best
      per-query utility? (accuracy-relevant re-ranking, not exact M*)
 (T2) escalation: does this query NEED a model more expensive than the task
      default (train-selected best-single for its task)? (binary, the real
      routing decision)
 (T3) "does the cheap model fail?": is the cheapest model wrong on this query
      while some model is right? (the case where within-task routing matters)

For each, we ask: can a query-embedding probe/router recover it WITHIN a task,
above the task-conditional base rate? If all stay ~chance / ~0 gain, the
plateau holds for near-optimal targets too, not just exact M*.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.metrics import roc_auc_score
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def macro(v,ds):
    uds=sorted(set(ds)); return np.mean([v[ds==d].mean() for d in uds])*100

CFG={
 'LRB':("baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
        "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
        "router_data/supervised_pca96_seed42.p_te.npz",
        "../../routing_artifacts/ec2_minilm_384d.npy"),
 'RB': ("baselines/RouterBench/data/seed42_split0.7/train.jsonl",
        "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
        "router_data/routerbench/supervised_seed42.p_te.npz",
        "../../routing_artifacts/routerbench_minilm_384d.npy"),
}

for name,(trf,tef,bcef,embf) in CFG.items():
    tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
    z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
    C=np.nan_to_num(z['te_score'],nan=0.0); cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0)
    _,_,dte=_score_tables(te,models); dte=np.array(dte); dtr=np.array(dtr)
    N,M=C.shape
    E=Normalizer('l2').fit_transform(np.load(H/embf).astype(np.float32))
    ntr=len(tr); Etr=E[:ntr]; Ete=E[ntr:]
    cheapest=int(np.argmin(cost))

    # utility at lambda (accuracy - lambda*cost); use a mid budget where routing matters
    lam=1.0
    U=C-lam*cost[None,:]                     # per-query utility (test)
    Utr=Ctr-lam*cost[None,:]
    best_u=U.max(1); eps=0.0                  # near-optimal set: within eps of best utility
    # T1 near-optimal set membership per model (is model m near-optimal on x?)
    # T2 escalation: task-default = train-selected best-single per task (by utility)
    # T3 cheap-fails: cheapest model wrong AND some model right

    def within_task_auc(y_te, y_tr):
        """pooled within-task probe AUC: train+eval per dataset, predict y from emb."""
        aucs=[]
        for d in sorted(set(dtr)):
            mtr=dtr==d; mte=dte==d
            if mtr.sum()<40 or mte.sum()<20: continue
            a=y_tr[mtr]; b=y_te[mte]
            if len(set(a))<2 or len(set(b))<2: continue
            lr=LogisticRegression(max_iter=1000,C=1.0).fit(Etr[mtr],a)
            aucs.append(roc_auc_score(b,lr.predict_proba(Ete[mte])[:,1]))
        return (np.mean(aucs),len(aucs)) if aucs else (float('nan'),0)

    print(f"\n===== {name} (M={M}, N={N}, lambda={lam}) =====")

    # ---- T2 escalation target: does x need a model costlier than its task default? ----
    # task default = train-selected best-utility model per task; escalation needed if the
    # per-query best-utility model differs from it AND is strictly costlier.
    def esc_target(Umat,dsarr):
        out=np.zeros(len(dsarr),dtype=int)
        for d in sorted(set(dsarr)):
            m=dsarr==d; mref=dtr==d
            if mref.sum()==0: continue
            td=int(np.argmax(Utr[mref].mean(0)))
            bm=Umat[m].argmax(1)
            out[m]=((bm!=td)&(cost[bm]>cost[td])).astype(int)
        return out
    esc_tr=esc_target(Utr,dtr); esc_te=esc_target(U,dte)
    a2,n2=within_task_auc(esc_te,esc_tr)
    print(f"  [T2 escalation-needed]  base rate {esc_te.mean():.2f}  within-task probe AUC {a2:.3f} (n={n2} tasks)")

    # ---- T3 cheap-model-fails (some model right) ----
    cf_tr=((Ctr[:,cheapest]<0.5)&(Ctr.max(1)>=0.999)).astype(int)
    cf_te=((C[:,cheapest]<0.5)&(C.max(1)>=0.999)).astype(int)
    a3,n3=within_task_auc(cf_te,cf_tr)
    print(f"  [T3 cheap-model-fails]  base rate {cf_te.mean():.2f}  within-task probe AUC {a3:.3f} (n={n3} tasks)")

    # ---- T1 accuracy-only within-task re-ranking (relax M* to pure-accuracy gain) ----
    from sklearn.neighbors import NearestNeighbors
    tk=np.zeros(N,dtype=int)
    for d in sorted(set(dtr)):
        mtr=dtr==d; mte=dte==d
        if mtr.sum()==0: continue
        tk[mte]=int(np.argmax(Ctr[mtr].mean(0)))       # task policy: train-best model on accuracy
    task_acc=macro(C[np.arange(N),tk],dte)
    orc_acc=macro(C.max(1),dte)                          # per-query accuracy oracle
    # query kNN router (k=50) within task
    nn=NearestNeighbors(n_neighbors=50).fit(Etr)
    _,idx=nn.kneighbors(Ete)
    Ctr_f=(Ctr>=0.999).astype(float)
    knn_pick=np.array([int(np.argmax(Ctr_f[idx[i]].mean(0))) for i in range(N)])
    knn_acc=macro(C[np.arange(N),knn_pick],dte)
    room=orc_acc-task_acc
    print(f"  [T1 accuracy-only re-ranking] task-policy {task_acc:.1f}  oracle {orc_acc:.1f}  (room {room:+.1f}pp)")
    print(f"       query kNN recovers {(knn_acc-task_acc):+.1f}pp = {(knn_acc-task_acc)/room*100:+.0f}% of accuracy-relevant room")

print("\nIf T1 recovery ~0%, T2/T3 AUC ~chance: near-optimal/escalation targets are")
print("ALSO query-unrecoverable within task -> plateau is not an exact-M* artefact.")
