#!/usr/bin/env python3
"""Two-stage router (reviewer Q1): predict TASK from the query embedding, then
apply the train-selected per-task policy. Where does this deployable policy sit
on the cost-accuracy frontier relative to the length rule / the learned router?

Motivation: task identity is 96% recoverable from the embedding (LRB), so
"cheap task classifier -> per-task cost-aware policy" is the natural deployable
baseline the decomposition itself suggests. If it dominates the length rule,
the practitioner advice sharpens from "use length" to "use a cheap task
classifier (length if you cannot)".

Protocol (canonical, matches cost_aware_decomp.py):
  - task classifier: logistic regression on MiniLM embeddings, trained on the
    train split (dataset label as class);
  - per-task policy: train-selected argmax_m of [mean train score - lam*cost_m]
    for the PREDICTED task (fully deployable: no test labels anywhere);
  - sweep lam over the canonical grid; report macro AvgAcc at matched cost vs
    best-single, the true-task policy (oracle-task upper bound), the length
    rule, and the realized supervised router.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def macro(v,ds):
    uds=sorted(set(ds)); return np.mean([v[ds==d].mean() for d in uds])*100

for name,trf,tef,bcef,embf in [
 ('LRB',"baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy"),
 ('RB',"baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")]:
    tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
    z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
    C=np.nan_to_num(z['te_score'],nan=0.0); P=np.nan_to_num(z['p_te'],nan=0.0)
    cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    _,_,ds=_score_tables(te,models); ds=np.array(ds); N,M=C.shape
    strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0); dtr=np.array(dtr)
    Cq=np.tile(cost,(N,1)); uds=sorted(set(ds))
    E=Normalizer('l2').fit_transform(np.load(H/embf).astype(np.float32)); ntr=len(tr)
    Etr,Ete=E[:ntr],E[ntr:]

    # stage 1: task classifier (train once; lambda-independent)
    clf=LogisticRegression(C=1,max_iter=1000).fit(Etr,dtr)
    pred_task=clf.predict(Ete)
    task_acc=(pred_task==ds).mean()

    # length bins (canonical: 5 quantile bins on char length of query text)
    def qlen(r):
        q=r.get('query') or r.get('prompt') or r.get('question') or ''; return len(str(q))
    Ltr=np.array([qlen(r) for r in tr]); Lte=np.array([qlen(r) for r in te])
    edges=np.quantile(Ltr,np.linspace(0,1,6)); edges[0]=-1; edges[-1]=1e18
    btr=np.clip(np.digitize(Ltr,edges)-1,0,4); bte=np.clip(np.digitize(Lte,edges)-1,0,4)

    print(f"\n===== {name}: two-stage router (task-clf acc {task_acc*100:.1f}%) =====")
    print(f"  {'lam':>8} {'bs@cost':>8} {'len':>7} {'2stage':>7} {'truetask':>8} {'router':>7}")
    rows=[]
    for lam in np.geomspace(1e-3,50,40):
        rp=(P-lam*Cq).argmax(1); rc=Cq[np.arange(N),rp].mean(); ra=macro(C[np.arange(N),rp],ds)
        cand=[macro(C[:,j],ds) for j in range(M) if Cq[:,j].mean()<=rc+1e-12]
        if not cand: continue
        bsa=max(cand)
        if ra-bsa<1.0: continue
        # per-task policy table (train-selected)
        pol={}
        for d in uds:
            mtr=dtr==d
            if mtr.sum()==0: pol[d]=0; continue
            # 2026-07 audit (reviewer round 3): per-task cost priced at
            # lam*(D*n_d/N), matching decomp/cost_aware_decomp.py's objective.
            w=len(uds)*(ds==d).sum()/N
            pol[d]=int(np.argmax([Ctr[mtr,j].mean()-lam*w*cost[j] for j in range(M)]))
        # two-stage: predicted task -> policy
        p2=np.array([pol[pred_task[i]] for i in range(N)])
        a2=macro(C[np.arange(N),p2],ds)
        # true-task policy (upper bound of stage-2)
        pt=np.array([pol[ds[i]] for i in range(N)])
        at=macro(C[np.arange(N),pt],ds)
        # length rule
        lb=[int(np.argmax([Ctr[btr==b,j].mean()-lam*(5*(bte==b).sum()/N)*cost[j] for j in range(M)])) if (btr==b).sum() else 0 for b in range(5)]
        la=macro(C[np.arange(N),np.array([lb[bte[i]] for i in range(N)])],ds)
        rows.append((ra-bsa, la-bsa, a2-bsa, at-bsa, ra))
        if len(rows)<=3 or len(rows)%12==0:
            print(f"  {lam:8.4f} {bsa:8.1f} {la:7.1f} {a2:7.1f} {at:8.1f} {ra:7.1f}")
    r=np.array(rows)
    print(f"  --- median gain over cost-matched best-single (n={len(r)} budgets) ---")
    print(f"  length rule : {np.median(r[:,1]):+.1f}pp  ({np.median(r[:,1]/r[:,0])*100:.0f}% of router gain)")
    print(f"  TWO-STAGE   : {np.median(r[:,2]):+.1f}pp  ({np.median(r[:,2]/r[:,0])*100:.0f}% of router gain)")
    print(f"  true-task   : {np.median(r[:,3]):+.1f}pp  ({np.median(r[:,3]/r[:,0])*100:.0f}% of router gain)")
    print(f"  router      : {np.median(r[:,0]):+.1f}pp  (100%)")
