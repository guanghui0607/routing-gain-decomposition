#!/usr/bin/env python3
"""Selection-clean protocol + FORMAL bootstrap significance.
Select config on validation half; on the held-out eval half, bootstrap test
queries (clustered by dataset) to get a 95% CI on the TriPrior-minus-baseline
macro gap. Averaged over 5 stratified val/eval splits. A gap whose 95% CI
excludes 0 is a significant difference; straddling 0 = statistical tie.
This is the only selection-clean significance test for the paper.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl,_cluster_prior
EPS=1e-9; K_AP=60; NBOOT=2000
BENCH={
 'LRB':dict(tr="baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
            te="baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            bce="router_data/supervised_pca96_seed42.p_te.npz",
            emb="../../routing_artifacts/ec2_minilm_384d.npy", budgets=[10,20,50,100,1e9]),
 'RB':dict(tr="baselines/RouterBench/data/seed42_split0.7/train.jsonl",
           te="baselines/RouterBench/data/seed42_split0.7/test.jsonl",
           bce="router_data/routerbench/supervised_seed42.p_te.npz",
           emb="../../routing_artifacts/routerbench_minilm_384d.npy", budgets=[1,2,5,10,1e9]),
}
VALS=[0,.2,.4,.6,.8,1.]
GRID=[(a,b,round(1-a-b,3)) for a in VALS for b in VALS if round(1-a-b,3) in VALS]
LAM=[0,0.05,0.1,0.2,0.3,0.5,1,2,5,10,50]
SEEDS=[0,1,2,3,42]
def macro(c,ds,idx):
    per={}
    for i in idx: per.setdefault(ds[i],[]).append(c[i])
    return np.mean([np.mean(v) for v in per.values()])*100
def main():
    for name,cfg in BENCH.items():
        tr=_load_jsonl(_HERE/cfg['tr']); te=_load_jsonl(_HERE/cfg['te'])
        z=np.load(_HERE/cfg['bce'],allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
        p=z['p_te'].astype(float); te_score=z['te_score']; cost_by_m=z['cost_by_m'].astype(float)
        tr_score,_,_=_score_tables(tr,models); _,te_cost,te_ds=_score_tables(te,models)
        N=te_score.shape[0]; valid=~np.isnan(te_score)
        cn=(cost_by_m-cost_by_m.min())/(cost_by_m.max()-cost_by_m.min()+EPS)
        emb=np.load(_HERE/cfg['emb']).astype(np.float32); nrm=Normalizer('l2')
        Etr=nrm.fit_transform(emb[:len(tr)]); Ete=nrm.transform(emb[len(tr):])
        km=KMeans(K_AP,n_init=3,random_state=42).fit(Etr)
        clu=_cluster_prior(tr_score,km.labels_,K_AP,M)[km.predict(Ete)]
        mp=np.nan_to_num(np.nanmean(tr_score,0),nan=0.5); mpf=np.broadcast_to(mp[None,:],p.shape)
        ds=np.array(te_ds); corr=np.nan_to_num(te_score,nan=0.0)
        cq=np.where(np.isnan(te_cost),cost_by_m[None,:],te_cost)
        uds=sorted(set(te_ds)); idx_by_ds={d:np.where(ds==d)[0] for d in uds}
        rng=np.random.RandomState(0)
        def pick(base,lam): 
            sc=np.where(valid,base-lam*cn[None,:],-np.inf); return sc.argmax(1)
        def cost_on(pk,idx): return cq[np.arange(N),pk][idx].sum()
        def best_on(idx,B,fam):
            best=None
            for cf in (GRID if fam=='tri' else [None]):
                base = cf[0]*p+cf[1]*mpf+cf[2]*clu if fam=='tri' else (clu if fam=='ap' else (p if fam=='bce' else mpf))
                for lam in LAM:
                    pk=pick(base,lam)
                    if cost_on(pk,idx)<=B:
                        m=macro(corr[np.arange(N),pk],ds,idx)
                        if best is None or m>best[0]: best=(m,base,lam)
            return best
        print(f"\n===== {name}: clean-protocol + bootstrap 95% CI on eval half =====")
        print(f"  {'budget':>7} {'gap pp (mean)':>14} {'95% CI':>18} {'verdict':>8}")
        for B in cfg['budgets']:
            allgap=[]
            for s in SEEDS:
                r=np.random.RandomState(s); val=[];ev=[]
                for d in uds:
                    ii=idx_by_ds[d].copy(); r.shuffle(ii); h=len(ii)//2; val+=list(ii[:h]); ev+=list(ii[h:])
                val=np.array(val); ev=np.array(ev)
                bt=best_on(val,B,'tri'); bb=max([best_on(val,B,f) for f in('ap','bce','prior')],key=lambda x:x[0])
                ct=corr[np.arange(N),pick(bt[1],bt[2])]; cb=corr[np.arange(N),pick(bb[1],bb[2])]
                evd={d:[i for i in ev if ds[i]==d] for d in uds}
                for _ in range(NBOOT//len(SEEDS)):
                    mt=[];ma=[]
                    for d in uds:
                        g=evd[d]
                        if not g: continue
                        bs=np.array(g)[rng.randint(0,len(g),len(g))]
                        mt.append(ct[bs].mean()); ma.append(cb[bs].mean())
                    allgap.append((np.mean(mt)-np.mean(ma))*100)
            allgap=np.array(allgap); lo,hi=np.percentile(allgap,[2.5,97.5])
            v="SIG" if (lo>0 or hi<0) else "tie"
            lbl='unc' if B>1e8 else f'<=${int(B)}'
            print(f"  {lbl:>7} {np.mean(allgap):>+14.2f} [{lo:>+.2f},{hi:>+.2f}]   {v:>6}")
        print("  SIG = 95% CI excludes 0; tie = straddles 0 (saturation, selection-clean).")
if __name__=='__main__': main()
