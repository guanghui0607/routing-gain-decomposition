#!/usr/bin/env python3
"""W3 robustness: is the between-task share of the cost-aware router gain an
artefact of the benchmark's dataset-label granularity? We recompute the
between/within split under three task partitions:
  COARSE  : datasets merged into a few broad domains (math/code/qa/other)
  NATIVE  : the benchmark's dataset labels (what the paper uses)
  FINE    : each dataset k-means-split into sub-clusters on query embeddings
For each, sweep lambda and report the median between-task share of the router's
gain over the cost-matched best single model. If between stays dominant even
when COARSENED, the claim is not a granularity artefact.

All selection is TRAIN-side (matching cost_aware_decomp.py's convention):
  - the per-cell best model is argmaxed on TRAIN means (not test);
  - the FINE k-means is fit on TRAIN embeddings and applied to test by predict.
"""
import sys, re, numpy as np
from pathlib import Path
from sklearn.cluster import KMeans
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def macro(v,ds):
    uds=sorted(set(ds)); return np.mean([v[ds==d].mean() for d in uds])*100

DOMAIN=[(r'math|aime|gsm|livemath',' math'),(r'code|swe|livecode|mbpp|humaneval',' code'),
        (r'mmlu|arc|qa|gpqa|hellaswag|winogrande|truthful|openbook|boolq|hle|simpleqa|arena',' qa')]
def to_domain(d):
    dl=d.lower()
    for pat,name in DOMAIN:
        if re.search(pat,dl): return name
    return ' other'

CFG=[('LRB',"baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy"),
     ('RB',"baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")]

for name,trf,tef,bcef,embf in CFG:
    tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
    z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
    C=np.nan_to_num(z['te_score'],nan=0.0); P=np.nan_to_num(z['p_te'],nan=0.0)
    cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    _,_,ds=_score_tables(te,models); ds=np.array(ds); N,M=C.shape
    strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0); dtr=np.array(dtr)
    Ntr=len(tr)
    Cq=np.tile(cost,(N,1))
    E=np.load(H/embf)
    assert len(E)==Ntr+N, f"embedding rows {len(E)} != train {Ntr} + test {N}"
    Etr, Ete = E[:Ntr], E[Ntr:]   # train+test concat

    # build three partitions as (train_labels, test_labels) pairs
    native=(dtr.copy(), ds.copy())
    coarse=(np.array([to_domain(d) for d in dtr]), np.array([to_domain(d) for d in ds]))
    # fine: split each native dataset into ~3 kmeans subclusters, FIT ON TRAIN
    # embeddings and PREDICT test embeddings (no test peeking).
    fine_tr=np.empty(Ntr,dtype=object); fine_te=np.empty(N,dtype=object)
    for d in sorted(set(ds)|set(dtr)):
        itr=np.where(dtr==d)[0]; ite=np.where(ds==d)[0]
        k=max(1,min(3,len(itr)//150))
        if k<2 or len(itr)==0:
            fine_tr[itr]=[f'{d}#0']*len(itr); fine_te[ite]=[f'{d}#0']*len(ite); continue
        km=KMeans(k,n_init=4,random_state=0).fit(Etr[itr])
        for i,l in zip(itr,km.labels_): fine_tr[i]=f'{d}#{l}'
        if len(ite):
            lab=km.predict(Ete[ite])
            for i,l in zip(ite,lab): fine_te[i]=f'{d}#{l}'
    fine=(fine_tr,fine_te)

    def between_share_sweep(part):
        ptr,pte=part
        # global train-best fallback util per lambda handled inline
        shares=[]
        for lam in np.geomspace(1e-3,50,40):
            score=P-lam*Cq; rp=score.argmax(1)
            rc=Cq[np.arange(N),rp].mean(); ra=macro(C[np.arange(N),rp],ds)  # router acc on native macro
            cand=[macro(C[:,j],ds) for j in range(M) if Cq[:,j].mean()<=rc+1e-12]
            if not cand: continue
            bsa=max(cand); gain=ra-bsa
            if gain<1.0: continue
            # TASK-level cost-aware policy under THIS partition, TRAIN-selected
            # 2026-07 audit (reviewer round 3): a per-CELL selection is priced at
            # lam*(#cells * n_p/N) so this row optimizes the same macro-accuracy-
            # vs-query-weighted-cost objective as cost_aware_decomp.py. The global
            # fallback is a single cell covering all queries, so its weight is 1.
            npart=len(set(pte))
            glob=int(np.argmax([Ctr[:,j].mean()-lam*cost[j] for j in range(M)]))
            tk=np.full(N,glob,dtype=int)
            for p in sorted(set(pte)):
                mtr=ptr==p; mte=pte==p
                if mtr.sum()==0: continue   # unseen cell -> global train best
                w=npart*mte.sum()/N
                util=[Ctr[mtr,j].mean()-lam*w*cost[j] for j in range(M)]
                tk[mte]=int(np.argmax(util))
            ta=macro(C[np.arange(N),tk],ds)
            shares.append((ta-bsa)/gain*100)
        return (np.median(shares) if shares else float('nan')), len(set(pte))
    print(f"\n===== {name} (N={N}) — between-task share vs task granularity (train-selected) =====")
    for lab,part in [('COARSE (domains)',coarse),('NATIVE (datasets)',native),('FINE (kmeans-split)',fine)]:
        sh,ncell=between_share_sweep(part)
        print(f"  {lab:22} #tasks={ncell:>3}   between-share median = {sh:.0f}%")
