"""Audit: is the kNN within-task 'ceiling' (68.2) on the same ruler as ProxRouter (68.5)?
Compute BOTH on the deployable test-split ruler, LRB, lambda=0, MiniLM-384 (the paper's emb)."""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pareto_macro import _score, _score_tables, _load_jsonl
EPS=1e-9
BASE = HERE/"baselines/AvengersPro/data/seed42_split0.7"
EMB  = HERE/"../../routing_artifacts/ec2_minilm_384d.npy"

tr=_load_jsonl(BASE/"train.jsonl"); te=_load_jsonl(BASE/"test.jsonl")
models=[m for m in tr[0]['records'].keys() if not m.endswith('_think')]
trs,trc,trds=_score_tables(tr,models); tes,tec,teds=_score_tables(te,models); M=len(models)
emb=np.load(EMB).astype(np.float32); nrm=Normalizer('l2')
Etr=nrm.fit_transform(emb[:len(tr)]); Ete=nrm.transform(emb[len(tr):])
tev=~np.isnan(tes); trv=~np.isnan(trs)
trds=np.array(trds); teds=np.array(teds)

def macro_from_pick(pick):
    sc=np.full((len(te),M),-1e9); sc[np.arange(len(te)),pick]=1e9
    return _score(np.where(tev,sc,-np.inf),tes,tec,teds)[1]*100

# --- (A) kNN within-task ceiling, SAME test-split ruler (train=fit, test=eval), per-task kNN argmax ---
# For each test query, restrict to TRAIN queries of the SAME task, take k nearest by emb, group-mean correctness argmax.
def knn_within_task(k):
    pick=np.zeros(len(te),dtype=int)
    for d in sorted(set(teds)):
        tr_idx=np.where(trds==d)[0]; te_idx=np.where(teds==d)[0]
        if len(tr_idx)==0:
            pick[te_idx]=0; continue
        nn=NearestNeighbors(n_neighbors=min(k,len(tr_idx))).fit(Etr[tr_idx])
        _,nbr=nn.kneighbors(Ete[te_idx])
        for ii,q in enumerate(te_idx):
            rows=tr_idx[nbr[ii]]
            sub=trs[rows]; v=~np.isnan(sub)
            mean=np.where(v.any(0),np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1),-1)
            pick[q]=int(np.argmax(np.where(tev[q],mean,-1e9)))
    return macro_from_pick(pick)

# --- (B) between-oracle (train-selected per dataset), best-single ---
ds_best={}
for d in sorted(set(trds)):
    idx=np.where(trds==d)[0]; sub=trs[idx]; v=~np.isnan(sub)
    ca=np.where(v.any(0),np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1),-1); ds_best[d]=int(np.argmax(ca))
between=macro_from_pick(np.array([ds_best[teds[i]] for i in range(len(te))]))
# best single train-selected
dsset=sorted(set(trds))
def tmac(j):
    a=[trs[trds==d,j][~np.isnan(trs[trds==d,j])].mean() for d in dsset if (~np.isnan(trs[trds==d,j])).any()]
    return np.mean(a)
bs=macro_from_pick(np.full(len(te),int(np.argmax([tmac(j) for j in range(M)]))))

# --- (C) ProxRouter lambda=0 (same as prox_faithful) ---
def prox(K=32,inv_tau=20.0):
    km=KMeans(K,n_init=10,random_state=42).fit(Etr); lab=km.labels_
    cen=Normalizer('l2').fit_transform(km.cluster_centers_)
    V=np.full((K,M),np.nan)
    for c in range(K):
        m=lab==c
        if m.sum()==0: continue
        sub=trs[m]; v=~np.isnan(sub); V[c]=np.where(v.any(0),np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1),np.nan)
    var=np.nanvar(V,axis=1); var=np.nan_to_num(var,nan=np.nanmean(var)); pinv=1.0/(var+1e-3)
    Vfill=np.nan_to_num(V,nan=np.nanmean(V)); Dist=1-Ete@cen.T; out=np.zeros((len(te),M))
    for i in range(len(te)):
        w=pinv*np.exp(-Dist[i]*inv_tau); w=w/(w.sum()+EPS); out[i]=(w[:,None]*Vfill).sum(0)
    return macro_from_pick(np.where(tev,out,-1e9).argmax(1))

print(f"best-single (train-sel)         : {bs:.2f}")
print(f"between-oracle (train-sel/ds)   : {between:.2f}")
print(f"ProxRouter lambda=0 (K=32)      : {prox():.2f}   (+{prox()-between:.2f} over between)")
for k in [200,50,10]:
    c=knn_within_task(k)
    print(f"kNN within-task ceiling k={k:<3d}  : {c:.2f}   (+{c-between:+.2f} over between)  [SAME test-split ruler]")
