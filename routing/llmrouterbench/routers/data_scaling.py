"""Data-scaling axis: does MORE training data unlock within-task routing?
Routing Plateau blames "larger datasets, stronger encoders, fine-tuning". We've
closed encoder+FT; data is the last untested lever. Subsample train to
{10,25,50,100}% and re-fit the faithful ProxRouter (K=32, 1/tau=20) at lambda=0,
plus the supervised BCE head, on the SAME deployable ruler (test-split eval).
If macro is flat in data too, the third lever is closed.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score,_score_tables,_load_jsonl
EPS=1e-9

def prox_pick(Etr,Ete,trs,K=32,inv_tau=20.0):
    M=trs.shape[1]
    K=min(K,len(Etr))
    km=KMeans(K,n_init=10,random_state=42).fit(Etr); lab=km.labels_
    cen=Normalizer('l2').fit_transform(km.cluster_centers_)
    V=np.full((K,M),np.nan)
    for c in range(K):
        m=lab==c
        if m.sum()==0: continue
        sub=trs[m]; v=~np.isnan(sub); V[c]=np.where(v.any(0),np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1),np.nan)
    var=np.nanvar(V,1); var=np.nan_to_num(var,nan=np.nanmean(var)); pinv=1/(var+1e-3); Vf=np.nan_to_num(V,nan=np.nanmean(V))
    D=1-Ete@cen.T; out=np.zeros((len(Ete),M))
    for i in range(len(Ete)):
        w=pinv*np.exp(-D[i]*inv_tau); w/=w.sum()+EPS; out[i]=(w[:,None]*Vf).sum(0)
    return out

def bce_pick(Etr,Ete,trs):
    M=trs.shape[1]; out=np.zeros((len(Ete),M))
    for m in range(M):
        y=trs[:,m]; ok=~np.isnan(y); b=(y[ok]>=0.999).astype(int)
        if ok.sum()<20 or b.min()==b.max(): out[:,m]=np.nan_to_num(np.nanmean(y)); continue
        clf=LogisticRegression(max_iter=1000).fit(Etr[ok],b); out[:,m]=clf.predict_proba(Ete)[:,1]
    return out

def run(name,trp,tep,bcep,embp,seeds=(0,1,2)):
    tr=_load_jsonl(HERE/trp); te=_load_jsonl(HERE/tep)
    z=np.load(HERE/bcep,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    trs_f,_,_=_score_tables(tr,models); tes,tec,teds=_score_tables(te,models); tev=~np.isnan(tes)
    emb=np.load(HERE/embp).astype(np.float32); nrm=Normalizer('l2')
    Etr_f=nrm.fit_transform(emb[:len(tr)]); Ete=nrm.transform(emb[len(tr):])
    Ntr=len(tr)
    def macro_pick(P): return _score(np.where(tev,P,-np.inf),tes,tec,teds)[1]*100
    print(f"== {name} (Ntrain={Ntr}, M={M}) ==")
    print(f"  {'frac':>6} {'Ntr':>7} {'ProxRouter':>12} {'BCE-head':>12}")
    for frac in [0.1,0.25,0.5,1.0]:
        pr=[];bc=[]
        for sd in seeds:
            r=np.random.RandomState(sd); n=max(50,int(Ntr*frac)); idx=r.choice(Ntr,n,replace=False)
            Etr=Etr_f[idx]; trs=trs_f[idx]
            pr.append(macro_pick(prox_pick(Etr,Ete,trs)))
            bc.append(macro_pick(bce_pick(Etr,Ete,trs)))
        print(f"  {frac*100:>5.0f}% {int(Ntr*frac):>7} {np.mean(pr):>7.2f}±{np.std(pr):>4.2f} {np.mean(bc):>7.2f}±{np.std(bc):>4.2f}")
    print()

if __name__=="__main__":
    run("LRB","baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy")
    run("RB","baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")
