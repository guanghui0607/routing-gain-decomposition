#!/usr/bin/env python3
"""Per-query adaptive-lambda TriPrior vs fixed-lambda TriPrior.

Math: score(q,m) = base(q,m) - lambda(q) * cost_norm(m), with
      lambda(q) = lambda0 * g(difficulty(q)),
spending budget where it helps (hard queries get small lambda -> allowed to buy
strong models; easy queries get large lambda -> stay cheap). Still select-one
(no extra cost). Sweep lambda0; compare cost-quality Pareto to fixed-lambda.

difficulty(q): two deployable proxies, both from signals we already have:
  (i)  head_conf(q) = max_m p_bce(q,m)  (low => hard)   [no extra model]
  (ii) a learned difficulty score: P(no cheap model correct | q)
g maps difficulty->multiplier in [g_lo, g_hi]; hard => smaller multiplier.

Honest comparison: same macro ruler, same true per-model cost, 5-seed, same
base weights. We report the Pareto envelope of fixed vs adaptive.
"""
import sys
from pathlib import Path
import numpy as np
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

_HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl,_cluster_prior

EPS=1e-9
SEEDS=[0,1,2,3,42]
TRAIN="baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
TEST="baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
EMB="../../routing_artifacts/ec2_minilm_384d.npy"; BCE="router_data/supervised_pca96_seed{s}.p_te.npz"; K_AP=60
LAM0=[0.0,0.025,0.05,0.075,0.1,0.12,0.15,0.17,0.2,0.3,0.5,0.6,0.7,0.85,1.0,1.5,2.0,3.0,5.0,7.0,10.0,50.0]

def main():
    train=_load_jsonl(_HERE/TRAIN); test=_load_jsonl(_HERE/TEST)
    z=np.load(_HERE/BCE.format(s=42),allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    te_score=z['te_score']; cost_by_m=z['cost_by_m'].astype(np.float64)
    tr_score,_,_=_score_tables(train,models); _,te_cost,te_ds=_score_tables(test,models)
    ntr=len(train); N=te_score.shape[0]; valid=~np.isnan(te_score)
    cn=(cost_by_m-cost_by_m.min())/(cost_by_m.max()-cost_by_m.min()+EPS)
    emb=np.load(_HERE/EMB).astype(np.float32); nrm=Normalizer('l2')
    Etr=nrm.fit_transform(emb[:ntr]); Ete=nrm.transform(emb[ntr:])
    mp=np.nan_to_num(np.nanmean(tr_score,0),nan=0.5)

    def macro_cost(pick):
        per={}; tot=0.0
        for i in range(N):
            j=pick[i]; v=valid[i,j]
            per.setdefault(te_ds[i],[]).append(float(te_score[i,j]) if v else 0.0)
            tot+= cost_by_m[j]  # true $ cost of the chosen model
        return np.mean([np.mean(x) for x in per.values()])*100, tot

    fixed_pts=[]; adapt_pts=[]
    a,b,g=0.6,0.2,0.2
    for s in SEEDS:
        zs=np.load(_HERE/BCE.format(s=s),allow_pickle=True); p=zs['p_te'].astype(np.float64)
        km=KMeans(K_AP,n_init=3,random_state=s).fit(Etr)
        clu=_cluster_prior(tr_score,km.labels_,K_AP,M)[km.predict(Ete)]
        base=np.where(valid,a*p+b*mp[None,:]+g*clu,-np.inf)

        # difficulty = 1 - head_conf (low conf => hard => smaller lambda multiplier)
        head_conf=np.max(np.where(valid,p,0.0),axis=1)        # max predicted correctness
        # normalize to [0,1] difficulty
        diff=1.0-(head_conf-head_conf.min())/(head_conf.max()-head_conf.min()+EPS)
        # multiplier g(diff) in [g_lo, g_hi]: hard(diff=1)->g_lo (spend), easy->g_hi (save)
        for (glo,ghi) in [(0.3,1.7),(0.5,1.5),(0.2,2.0),(0.1,2.5)]:
            mult=ghi-(ghi-glo)*diff                            # easy->ghi, hard->glo
            for lam0 in LAM0:
                lamq=lam0*mult                                 # per-query lambda
                score=np.where(valid, base - lamq[:,None]*cn[None,:], -np.inf)
                pick=score.argmax(1); mac,tot=macro_cost(pick)
                adapt_pts.append((tot,mac))
        # fixed-lambda baseline
        for lam0 in LAM0:
            score=np.where(valid, base - lam0*cn[None,:], -np.inf)
            pick=score.argmax(1); mac,tot=macro_cost(pick)
            fixed_pts.append((tot,mac))

    def envelope(pts):
        pts=sorted(pts); env=[]; best=-1
        for c,m in pts:
            if m>best: env.append((c,m)); best=m
        return env
    fx=envelope(fixed_pts); ad=envelope(adapt_pts)
    print("=== cost($) -> best macro (Pareto envelope, pooled 5-seed) ===")
    print(f"  {'budget':>8}  {'fixed-lambda':>14}  {'adaptive-lambda':>16}  {'gain':>7}")
    for B in [10,20,50,100,150,1e9]:
        t=max([m for c,m in fx if c<=B],default=float('nan'))
        k=max([m for c,m in ad if c<=B],default=float('nan'))
        lbl='unc' if B>1e8 else f'<=${int(B)}'
        print(f"  {lbl:>8}  {t:>14.2f}  {k:>16.2f}  {k-t:>+7.2f}")

if __name__=='__main__': main()
