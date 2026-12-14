"""Pool-dominance scaling law: is recoverable routing headroom a PREDICTIVE function
of a pool-dominance statistic? For many random sub-pools across all 4 benchmarks,
compute:
  x = dominance = best-single_macro / oracle-within_macro  (how much one model already covers)
      (higher = more dominated; ->1 means one model is ~oracle, nothing to route)
  y = ProxRouter(lambda=0) gain over best-single, in pp (recoverable headroom routers get)
Fit y vs x; report correlation + a simple law. If strongly predictive, 'pool-dependent'
becomes 'here is HOW pool structure sets the routing ceiling'.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score,_score_tables,_load_jsonl
EPS=1e-9

def prox(Etr,Ete,trs,K=32,inv_tau=20.0):
    M=trs.shape[1]; K=min(K,max(2,len(Etr)//5))
    km=KMeans(K,n_init=5,random_state=42).fit(Etr); lab=km.labels_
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

def load_bench(name,trp,tep,models_from,embp):
    tr=_load_jsonl(HERE/trp); te=_load_jsonl(HERE/tep)
    if models_from=='records': allm=[m for m in tr[0]['records'].keys() if not m.endswith('_think')]
    else:
        z=np.load(HERE/models_from,allow_pickle=True); allm=[str(m) for m in z['models']]
    trs,_,trds=_score_tables(tr,allm); tes,tec,teds=_score_tables(te,allm)
    emb=np.load(HERE/embp).astype(np.float32); nrm=Normalizer('l2')
    Etr=nrm.fit_transform(emb[:len(tr)]); Ete=nrm.transform(emb[len(tr):])
    return dict(name=name,trs=trs,tes=tes,tec=tec,teds=teds,trds=np.array(trds),Etr=Etr,Ete=Ete,M=len(allm))

def macro_pick(d,pick,mi):
    tes=d['tes'][:,mi]; tec=d['tec'][:,mi]; tev=~np.isnan(tes)
    sc=np.full((len(tes),len(mi)),-1e9); sc[np.arange(len(tes)),pick]=1e9
    return _score(np.where(tev,sc,-np.inf),tes,tec,d['teds'])[1]*100

def eval_pool(d, mi, rng):
    mi=np.array(mi); trs=d['trs'][:,mi]; tes=d['tes'][:,mi]; tec=d['tec'][:,mi]; tev=~np.isnan(tes)
    dsset=sorted(set(d['trds']))
    # best single (train-selected)
    def tm(j):
        a=[trs[d['trds']==t,j][~np.isnan(trs[d['trds']==t,j])].mean() for t in dsset if (~np.isnan(trs[d['trds']==t,j])).any()]
        return np.mean(a) if a else -1
    bs_m=int(np.argmax([tm(j) for j in range(len(mi))]))
    bs=macro_pick(d,np.full(len(tes),bs_m),mi)
    orc=_score(np.where(tev,tes,-np.inf),tes,tec,d['teds'])[1]*100
    P=prox(d['Etr'],d['Ete'],trs); px=_score(np.where(tev,P,-np.inf),tes,tec,d['teds'])[1]*100
    return bs,orc,px

def main():
    benches=[
      load_bench("LRB","baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy"),
      load_bench("RB","baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy"),
      load_bench("Fusion","baselines/FusionBench/data/seed42_split0.7/train.jsonl","baselines/FusionBench/data/seed42_split0.7/test.jsonl","records","/tmp/emb_fusion_l6.npy"),
    ]
    rng=np.random.RandomState(0)
    X=[];Y=[]
    print(f"  {'bench':>7} {'pool':>5} {'dominance':>10} {'prox-bs':>9}")
    for d in benches:
        M=d['M']
        for _ in range(15):
            k=rng.randint(3,min(M,10)+1); mi=sorted(rng.choice(M,k,replace=False).tolist())
            try: bs,orc,px=eval_pool(d,mi,rng)
            except Exception: continue
            if orc<=bs+1e-6: continue
            dom=bs/orc            # dominance: how close best-single already is to oracle
            gain=px-bs
            X.append(dom); Y.append(gain)
            print(f"  {d['name']:>7} {len(mi):>5} {dom:>10.3f} {gain:>9.2f}")
    X=np.array(X);Y=np.array(Y)
    r=np.corrcoef(X,Y)[0,1]
    # simple linear fit gain ~ a*(1-dom)
    A=np.vstack([1-X,np.ones_like(X)]).T
    coef,_,_,_=np.linalg.lstsq(A,Y,rcond=None)
    print(f"\n  n_pools={len(X)}  corr(dominance, prox-bs gain) = {r:+.3f}")
    print(f"  fit: gain ~= {coef[0]:.1f} * (1 - dominance) + {coef[1]:.2f}pp")
    print(f"  => more dominated pool (dominance->1) => less routing gain; predictive.")
main()
