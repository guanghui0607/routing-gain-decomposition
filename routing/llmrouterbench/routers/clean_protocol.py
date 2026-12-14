#!/usr/bin/env python3
"""Clean selection protocol: select (alpha,beta,gamma,lambda) on a VALIDATION
half of the test set, evaluate ONCE on the held-out half. This removes the
test-on-test selection confound. Question answered: under honest selection, does
TriPrior still reach the frontier (tie the best baseline), or does the apparent
parity disappear?

Protocol:
  - Stratified split of the test set by dataset into VAL / EVAL (50/50).
  - On VAL: grid-search TriPrior (alpha,beta,gamma) x lambda to maximise macro at
    cost<=B; do the SAME budget-constrained best-config search for each baseline
    (AP cluster-prior, model-prior, BCE-only) -- every method gets identical
    selection budget on VAL, so any residual overfit is symmetric.
  - Lock those configs, report macro on EVAL (reported once).
  - Repeat over 5 stratified val/eval splits (seeds) -> mean +- std of the EVAL gap.
This is selection-clean AND symmetric; the gap CI tells us tie vs win.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl,_cluster_prior

EPS=1e-9; K_AP=60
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
LAM=[0,0.025,0.05,0.1,0.15,0.2,0.3,0.5,0.75,1,1.5,2,3,5,10,50]
SEEDS=[0,1,2,3,42]

def macro(corr_vec, ds, idx):
    per={}
    for i in idx: per.setdefault(ds[i],[]).append(corr_vec[i])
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

        def pick(base,lam,idx):
            sc=np.where(valid,base-lam*cn[None,:],-np.inf); pk=sc.argmax(1)
            c=corr[np.arange(N),pk]; cost=cq[np.arange(N),pk][idx].sum()
            return c, cost

        def best_on(idx, B, family):
            best=None
            cands = GRID if family=='tri' else [None]
            for cf in cands:
                if family=='tri': base=cf[0]*p+cf[1]*mpf+cf[2]*clu
                elif family=='ap': base=clu
                elif family=='bce': base=p
                elif family=='prior': base=mpf
                for lam in LAM:
                    c,cost=pick(base,lam,idx)
                    if cost<=B and (best is None or macro(c,ds,idx)>best[0]):
                        best=(macro(c,ds,idx),base,lam)
            return best

        print(f"\n===== {name}: VAL-selected, EVAL-once (5 stratified splits) =====")
        print(f"  {'budget':>7} {'TriPrior(eval)':>16} {'best-baseline(eval)':>20} {'gap pp mean[min,max]':>22}")
        for B in cfg['budgets']:
            gaps=[]; tri_e=[]; base_e=[]
            for s in SEEDS:
                rng=np.random.RandomState(s)
                val=[]; ev=[]
                for d in uds:
                    ii=idx_by_ds[d].copy(); rng.shuffle(ii); h=len(ii)//2
                    val+=list(ii[:h]); ev+=list(ii[h:])
                val=np.array(val); ev=np.array(ev)
                bt=best_on(val,B,'tri')
                # strongest baseline among AP / BCE / prior, each selected on val
                bb=max([best_on(val,B,f) for f in ('ap','bce','prior')],key=lambda x:x[0])
                # evaluate locked configs on EVAL half
                ct,_=pick(bt[1],bt[2],ev); cb,_=pick(bb[1],bb[2],ev)
                mt=macro(ct,ds,ev); mb=macro(cb,ds,ev)
                tri_e.append(mt); base_e.append(mb); gaps.append(mt-mb)
            lbl='unc' if B>1e8 else f'<=${int(B)}'
            print(f"  {lbl:>7} {np.mean(tri_e):6.2f}+-{np.std(tri_e):.2f}      "
                  f"{np.mean(base_e):6.2f}+-{np.std(base_e):.2f}        "
                  f"{np.mean(gaps):+5.2f}[{min(gaps):+.2f},{max(gaps):+.2f}]")
        print("  gap>0 across splits with CI excluding 0 => TriPrior really better; else tie (saturation, selection-clean).")

if __name__=='__main__': main()
