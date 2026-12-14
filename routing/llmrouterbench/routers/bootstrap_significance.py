#!/usr/bin/env python3
"""Test-query bootstrap significance: is TriPrior distinguishable from the
strongest baseline, or are they statistically tied (= saturation)?

This is the ONLY honest significance test for this paper: the existing 5-seed
sigma is init-noise on a SHARED test set, so it cannot speak to test-set
uncertainty. We instead resample TEST QUERIES (clustered bootstrap by dataset to
respect the macro metric) and report, per budget cell:
  - macro CI for TriPrior and for the best baseline
  - the PAIRED difference distribution (same resampled queries for both) and the
    fraction of resamples where TriPrior >= baseline, plus a 95% CI on the gap.
Honest reading: if the gap CI straddles 0, the two are statistically tied
(saturation evidence); if it is strictly >0, TriPrior is significantly better.
Per-cell (alpha,beta,gamma,lambda) are the paper's seed=42 selections; we apply
the SAME locked config to every bootstrap resample (no re-selection), so this
measures test-set sampling uncertainty, not selection.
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
            emb="../../routing_artifacts/ec2_minilm_384d.npy",
            budgets=[10,20,50,100,1e9]),
 'RB':dict(tr="baselines/RouterBench/data/seed42_split0.7/train.jsonl",
           te="baselines/RouterBench/data/seed42_split0.7/test.jsonl",
           bce="router_data/routerbench/supervised_seed42.p_te.npz",
           emb="../../routing_artifacts/routerbench_minilm_384d.npy",
           budgets=[1,2,5,10,1e9]),
}
# paper's seed=42 simplex grid; we sweep to pick best-at-budget per method on full test (matches paper),
# then bootstrap with that locked config.
GRID=[(a,b,round(1-a-b,3)) for a in [0,.2,.4,.6,.8,1.] for b in [0,.2,.4,.6,.8,1.] if round(1-a-b,3) in [0,.2,.4,.6,.8,1.]]
LAM=[0,0.025,0.05,0.1,0.15,0.2,0.3,0.5,0.75,1,1.5,2,3,5,10,50]

def main():
    rng=np.random.RandomState(0)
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
        ds=np.array(te_ds); uds=sorted(set(te_ds))
        corr=np.nan_to_num(te_score,nan=0.0)  # per (q,model) correctness
        cq=np.where(np.isnan(te_cost),cost_by_m[None,:],te_cost)

        def pick_macro_cost(base,lam):
            sc=np.where(valid,base-lam*cn[None,:],-np.inf); pk=sc.argmax(1)
            c=corr[np.arange(N),pk]; cost=cq[np.arange(N),pk].sum()
            # macro = unweighted mean of per-dataset acc
            per={}
            for i in range(N): per.setdefault(ds[i],[]).append(c[i])
            return c, cost, np.mean([np.mean(v) for v in per.values()])*100

        # TriPrior base & AP (cluster-only, alpha-sweep proxy = gamma=1) as the strong baseline
        def best_config(base_fn,B):
            best=None
            for cf in (GRID if base_fn=='tri' else [None]):
                if base_fn=='tri': base=cf[0]*p+cf[1]*mpf+cf[2]*clu
                else: base=clu  # AP cluster prior (alpha=1 equiv)
                for lam in LAM:
                    c,cost,mac=pick_macro_cost(base,lam)
                    if cost<=B and (best is None or mac>best[0]): best=(mac,base,lam,c)
            return best

        print(f"\n===== {name}: test-query bootstrap (clustered by dataset, {NBOOT} resamples) =====")
        print(f"  {'budget':>7} {'TriPrior':>16} {'best-AP':>16} {'gap pp [95% CI]':>22} {'P(Tri>=AP)':>10}")
        # precompute dataset index groups for clustered bootstrap
        idx_by_ds={d:np.where(ds==d)[0] for d in uds}
        for B in cfg['budgets']:
            bt=best_config('tri',B); ba=best_config('ap',B)
            if bt is None or ba is None: continue
            ct, cta = bt[3], ba[3]  # per-query correctness vectors
            # bootstrap: resample queries WITHIN each dataset (clustered), recompute macro for both
            tri_s=[]; ap_s=[]; gap=[]
            for _ in range(NBOOT):
                macs_t=[]; macs_a=[]
                for d in uds:
                    ii=idx_by_ds[d]; bs=ii[rng.randint(0,len(ii),len(ii))]
                    macs_t.append(ct[bs].mean()); macs_a.append(cta[bs].mean())
                mt=np.mean(macs_t)*100; ma=np.mean(macs_a)*100
                tri_s.append(mt); ap_s.append(ma); gap.append(mt-ma)
            tri_s=np.array(tri_s); ap_s=np.array(ap_s); gap=np.array(gap)
            lbl='unc' if B>1e8 else f'<=${int(B)}'
            tci=(np.percentile(tri_s,2.5),np.percentile(tri_s,97.5))
            aci=(np.percentile(ap_s,2.5),np.percentile(ap_s,97.5))
            gci=(np.percentile(gap,2.5),np.percentile(gap,97.5))
            pwin=(gap>0).mean()
            sig = "SIG" if (gci[0]>0 or gci[1]<0) else "tie"
            print(f"  {lbl:>7} {bt[0]:6.2f}[{tci[0]:.1f},{tci[1]:.1f}] {ba[0]:6.2f}[{aci[0]:.1f},{aci[1]:.1f}] "
                  f"{np.mean(gap):+5.2f}[{gci[0]:+.2f},{gci[1]:+.2f}] {pwin:8.2f}  {sig}")
        print("  SIG = gap 95% CI excludes 0 (significant); tie = CI straddles 0 (saturation).")

if __name__=='__main__': main()
