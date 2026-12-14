#!/usr/bin/env python3
"""Clustered-bootstrap CIs for the headline between-task share (82% LRB / 95% RB).

Reviewer ask (W2): the shares are point medians over budget cells with no
uncertainty. We bootstrap at the DATASET level (the macro-averaging unit and
the natural cluster): resample datasets with replacement, recompute the entire
canonical cost_aware_decomp.py pipeline on each replicate -- cost-matched
best-single, train-selected task policy, realized router, gain>1pp cell
inclusion, median-over-cells share -- and report percentile CIs.

Everything is derived from per-(dataset, lambda) statistics precomputed once,
so 2000 replicates are cheap. Train-side quantities (task-policy model choice,
per-model train utilities) are FIXED (they do not depend on the test resample),
matching the deployment reading of the decomposition.
"""
import sys, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

B=2000
LAMS=np.geomspace(1e-3,50,40)
rng=np.random.RandomState(42)

for name,trf,tef,bcef in [
 ('LRB',"baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',"baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz")]:
    tr=_load_jsonl(H/trf); te=_load_jsonl(H/tef)
    z=np.load(H/bcef,allow_pickle=True); models=[str(m) for m in z['models']]
    C=np.nan_to_num(z['te_score'],nan=0.0); P=np.nan_to_num(z['p_te'],nan=0.0)
    cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
    _,_,ds=_score_tables(te,models); ds=np.array(ds); N,M=C.shape
    strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0); dtr=np.array(dtr)
    Cq=np.tile(cost,(N,1)); uds=sorted(set(ds)); D=len(uds)
    n_d=np.array([(ds==d).sum() for d in uds],dtype=float)

    # ---- precompute per-(lambda, dataset) statistics ----
    # r_sd[l,k]  router mean score on dataset k at lambda l
    # rc_d[l,k]  router mean per-query cost on dataset k at lambda l
    # t_sd[l,k]  task-policy (train-selected) mean score on dataset k
    # s_dj[k,j]  model j mean score on dataset k (lambda-independent)
    s_dj=np.stack([[C[ds==d,j].mean() for j in range(M)] for d in uds])
    r_sd=np.zeros((len(LAMS),D)); rc_d=np.zeros((len(LAMS),D)); t_sd=np.zeros((len(LAMS),D))
    for li,lam in enumerate(LAMS):
        rp=(P-lam*Cq).argmax(1)
        for k,d in enumerate(uds):
            m=ds==d
            r_sd[li,k]=C[m,rp[m]].mean() if hasattr(rp,'__len__') else 0
            r_sd[li,k]=C[np.where(m)[0],rp[m]].mean()
            rc_d[li,k]=cost[rp[m]].mean()
        # task policy: train-selected per task (FIXED, train side).
        # 2026-07 audit (reviewer round 3): price cost at lam*(D*n_d/N) to match
        # the point estimator in cost_aware_decomp.py and the hull accounting.
        for k,d in enumerate(uds):
            mtr=dtr==d
            if mtr.sum()==0: t_sd[li,k]=np.nan; continue
            w=D*n_d[k]/N
            util=[Ctr[mtr,j].mean()-lam*w*cost[j] for j in range(M)]
            t_sd[li,k]=C[ds==d,int(np.argmax(util))].mean()

    def stats(idx,thr=1.0):
        """(median share %, median within-residual pp, n cells) over gain>thr cells."""
        w=n_d[idx]
        sh=[]; res=[]
        for li in range(len(LAMS)):
            ra=100*r_sd[li,idx].mean()
            rc=(rc_d[li,idx]*w).sum()/w.sum()
            cand=[100*s_dj[idx,j].mean() for j in range(M) if cost[j]<=rc+1e-12]
            if not cand: continue
            bsa=max(cand); gain=ra-bsa
            if gain<thr: continue
            ta=100*np.nanmean(t_sd[li,idx])
            sh.append((ta-bsa)/gain*100); res.append(ra-ta)
        return (np.median(sh) if sh else np.nan, np.median(res) if res else np.nan, len(sh))

    full_sh,full_res,_=stats(np.arange(D))
    bs_sh=[]; bs_res=[]
    for b in range(B):
        idx=rng.randint(0,D,D)
        s,r,_=stats(idx)
        if not np.isnan(s): bs_sh.append(s); bs_res.append(r)
    bs_sh=np.array(bs_sh); bs_res=np.array(bs_res)
    slo,shi=np.percentile(bs_sh,[2.5,97.5]); rlo,rhi=np.percentile(bs_res,[2.5,97.5])
    print(f"===== {name}: dataset-clustered bootstrap (B={len(bs_sh)}, {D} clusters) =====")
    print(f"  between-task share  : point {full_sh:.0f}%  median {np.median(bs_sh):.0f}%  95% CI [{slo:.0f}%, {shi:.0f}%]")
    print(f"  within-task residual: point {full_res:+.1f}pp median {np.median(bs_res):+.1f}pp 95% CI [{rlo:+.1f}, {rhi:+.1f}]pp")
    print(f"  P(share > 50%)      : {np.mean(bs_sh>50)*100:.1f}%   P(residual < 3pp): {np.mean(bs_res<3)*100:.1f}%")
    # ---- sensitivity to the 'gain > 1pp' budget-cell filter (reviewer ask) ----
    print(f"  filter sensitivity (point estimates, full data):")
    for thr in [0.5,1.0,2.0]:
        s,r,n=stats(np.arange(D),thr=thr)
        print(f"    gain>{thr:.1f}pp: share {s:.0f}%  residual {r:+.1f}pp  (n={n}/{len(LAMS)} cells)")
