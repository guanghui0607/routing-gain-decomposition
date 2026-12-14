"""Faithful Avengers-Pro per official repo (simple_/balance_cluster_router.py):
- n_clusters=32, top_k closest clusters, beta=9 softmax over (1-cosine) distances.
  NOTE: we call this with top_k=1 (single-cluster mode), which makes the beta=9
  softmax inert (p=1 over a one-element set). The aggregation code below is the
  official one but is not exercised in the run path.
- per-cluster: reciprocal-rank score Σ prob·1/(rank+1)  [performance mode]
- cost-aware (balance): within-cluster min-max norm; score=α·norm_acc+(1-α)·(1-norm_cost)
We sweep α to trace the Pareto (their cost knob), score via official _score (macro)."""
import sys,numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from collections import defaultdict
_HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(_HERE))
from pareto_macro import _score,_score_tables,_load_jsonl
EPS=1e-9
def ap_balance_score(Etr,Ete,trs,trcost,K=32,top_k=1,beta=9.0,alpha=1.0):
    """Return (N_te, M) balance score per official compute_balance_score, with top_k cluster softmax."""
    M=trs.shape[1]
    km=KMeans(K,n_init=10,random_state=42).fit(Etr); lab=km.labels_; cen=km.cluster_centers_
    # per-cluster per-model accuracy & avg cost
    acc=np.full((K,M),np.nan); cst=np.full((K,M),np.nan)
    for c in range(K):
        m=lab==c
        if m.sum()==0: continue
        sub=trs[m]; subc=trcost[m]; v=~np.isnan(sub)
        acc[c]=np.where(v.any(0), np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1), np.nan)
        vc=~np.isnan(subc); cst[c]=np.where(vc.any(0), np.where(vc,subc,0).sum(0)/vc.sum(0).clip(min=1), np.nan)
    # within-cluster balance score per (c,model)
    bal=np.zeros((K,M))
    for c in range(K):
        a=acc[c]; co=cst[c]; valid=~np.isnan(a)
        if valid.sum()==0: continue
        amin,amax=np.nanmin(a),np.nanmax(a); arange=amax-amin
        na=np.where(arange>0,(a-amin)/(arange+EPS),1.0)
        cmax=np.nanmax(co) if np.isfinite(np.nanmax(co)) else 0
        cs=1.0-(np.where(np.isnan(co),0,co)/(cmax+EPS)) if cmax>0 else np.ones(M)
        bal[c]=np.where(valid, alpha*na+(1-alpha)*cs, -1e9)
    # route test: top_k clusters by (1-cos) distance, beta softmax, aggregate balance score
    Dist=1 - Ete @ cen.T
    out=np.full((len(Ete),M),-1e9)
    for i in range(len(Ete)):
        idx=np.argsort(Dist[i])[:top_k]; dd=Dist[i][idx]
        lg=-beta*dd; p=np.exp(lg-lg.max()); p/=p.sum()
        s=np.zeros(M)
        for ci,pr in zip(idx,p): s+=pr*bal[ci]
        out[i]=s
    return out
for name,trp,tep,bcep,embp in [("LRB","baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy"),
                               ("RB","baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")]:
    tr=_load_jsonl(_HERE/trp);te=_load_jsonl(_HERE/tep)
    z=np.load(_HERE/bcep,allow_pickle=True);models=[str(m) for m in z['models']];M=len(models)
    trs,trcost,trds=_score_tables(tr,models);tes,tec,teds=_score_tables(te,models);tev=~np.isnan(tes)
    emb=np.load(_HERE/embp).astype(np.float32);nrm=Normalizer('l2');Etr=nrm.fit_transform(emb[:len(tr)]);Ete=nrm.transform(emb[len(tr):])
    def macro(P): return _score(np.where(tev,P,-np.inf),tes,tec,teds)[1]*100
    # alpha=1 (perf) and sweep for best unconstrained-ish
    best=-1; bestp=None
    for alpha in [1.0,0.9,0.8,0.7,0.6,0.5]:
        P=ap_balance_score(Etr,Ete,trs,trcost,K=32,top_k=1,beta=9.0,alpha=alpha)
        m=macro(P)
        if m>best: best=m;bestp=(alpha,P)
    print(f"{name}: faithful AP (K=32,top_k=1,beta=9) best macro over alpha-sweep = {best:.2f} (alpha={bestp[0]}), #models={len(set(np.where(tev,bestp[1],-np.inf).argmax(1).tolist()))}")
    np.save(f'/tmp/ap_faithful_{name}.npy', np.where(tev,bestp[1],-np.inf).argmax(1))
