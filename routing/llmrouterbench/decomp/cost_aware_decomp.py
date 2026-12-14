#!/usr/bin/env python3
"""Cost-aware value decomposition for the NEW thesis. At each cost weight lambda,
compare on the realized cost-accuracy frontier:
  best-single(@cost) -> TASK-level cost-aware oracle -> full query router -> oracle
and split the router's gain over best-single into:
  between-task/tier  = TASK-level cost-aware oracle - best-single(@matched cost)
  within-task resid  = router - TASK-level
Also: how much of the router's gain does a LENGTH-only rule reproduce.
Reports the range across a budget sweep (not a single point).
"""
import sys, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def macro(v,ds):
    uds=sorted(set(ds)); return np.mean([v[ds==d].mean() for d in uds])*100

for name,trf,tef,bcef in [
 ('LRB',"baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',"baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz")]:
    tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
    z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
    C=np.nan_to_num(z['te_score'],nan=0.0); P=np.nan_to_num(z['p_te'],nan=0.0)
    cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    _,_,ds=_score_tables(te,models); ds=np.array(ds); N,M=C.shape
    str_,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(str_,nan=0.0); dtr=np.array(dtr)
    Cq=np.tile(cost,(N,1)); uds=sorted(set(ds)); D=len(uds)
    # length quintiles
    def qlen(r):
        q=r.get('query') or r.get('prompt') or r.get('question') or ''; return len(str(q))
    Ltr=np.array([qlen(r) for r in tr]); Lte=np.array([qlen(r) for r in te])
    edges=np.quantile(Ltr,np.linspace(0,1,6)); edges[0]=-1; edges[-1]=1e18
    btr=np.clip(np.digitize(Ltr,edges)-1,0,4); bte=np.clip(np.digitize(Lte,edges)-1,0,4)

    rows=[]
    for lam in np.geomspace(1e-3,50,40):
        rp=(P-lam*Cq).argmax(1); rc=Cq[np.arange(N),rp].mean(); ra=macro(C[np.arange(N),rp],ds)
        cand=[macro(C[:,j],ds) for j in range(M) if Cq[:,j].mean()<=rc+1e-12]
        if not cand: continue
        bsa=max(cand)
        gain=ra-bsa
        if gain<1.0: continue   # only budgets where routing matters
        # task-level cost-aware oracle (train-selected per task).
        # 2026-07 audit (reviewer round 3): the objective is macro accuracy vs
        # QUERY-weighted mean cost, so a per-group selection must price cost at
        # lam*(D*n_d/N), not a uniform lam -- otherwise this row optimizes a
        # different objective than the hull accounting
        # (cost_matched_decomp_hull.py, which already does this). The router is
        # deliberately NOT weighted: it sees only the query, so it cannot know
        # n_d (see cost_aware_decomp_utility.py, retired for that reason).
        tk=np.zeros(N,dtype=int)
        for d in uds:
            mtr=dtr==d; mte=ds==d
            if mtr.sum()==0: continue
            w=D*(ds==d).sum()/N
            util=[Ctr[mtr,j].mean()-lam*w*cost[j] for j in range(M)]; tk[mte]=int(np.argmax(util))
        ta=macro(C[np.arange(N),tk],ds)
        # length rule (train-selected per length bin); same weighting logic, with
        # bin shares standing in for task shares
        lb=[int(np.argmax([Ctr[btr==b,j].mean()-lam*(5*(bte==b).sum()/N)*cost[j] for j in range(M)])) if (btr==b).sum() else 0 for b in range(5)]
        lp=np.array([lb[bte[i]] for i in range(N)]); la=macro(C[np.arange(N),lp],ds)
        rows.append((gain, ta-bsa, ra-ta, (la-bsa)/gain*100))
    rows=np.array(rows)
    print(f"\n===== {name}: across budgets where routing matters (gain>1pp, n={len(rows)}) =====")
    print(f"  router gain vs best-single : median {np.median(rows[:,0]):+.1f}pp  range [{rows[:,0].min():+.1f}, {rows[:,0].max():+.1f}]")
    print(f"  between-task/tier share    : median {np.median(rows[:,1]):+.1f}pp ({np.median(rows[:,1]/rows[:,0])*100:.0f}% of gain)")
    print(f"  within-task per-query resid: median {np.median(rows[:,2]):+.1f}pp ({np.median(rows[:,2]/rows[:,0])*100:.0f}% of gain)")
    print(f"  LENGTH reproduces          : median {np.median(rows[:,3]):.0f}% of router gain  range [{rows[:,3].min():.0f}, {rows[:,3].max():.0f}]%")
