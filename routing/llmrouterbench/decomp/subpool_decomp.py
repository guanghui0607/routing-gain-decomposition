"""Canonical within/between decomposition + non-dominated sub-pool robustness,
for BOTH non-dominated benchmarks (LRB, FusionBench). Single pipeline; reuses the
faithful ProxRouter (K=32, 1/tau=20), pareto_macro scoring, the SAME cached/MiniLM-L6
embeddings the rest of the paper uses. Deployable ruler: train-selected best-single &
per-dataset between-oracle, test-split eval, lambda=0. Reproduces paper Table (apx:subpool).
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
from pareto_macro import _score, _score_tables, _load_jsonl
EPS=1e-9

def prox(Etr,Ete,trs,K=32,inv_tau=20.0):
    M=trs.shape[1]
    km=KMeans(K,n_init=10,random_state=42).fit(Etr); lab=km.labels_
    cen=Normalizer('l2').fit_transform(km.cluster_centers_)
    V=np.full((K,M),np.nan)
    for c in range(K):
        m=lab==c
        if m.sum()==0: continue
        sub=trs[m]; v=~np.isnan(sub)
        V[c]=np.where(v.any(0), np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1), np.nan)
    var=np.nanvar(V,axis=1); var=np.nan_to_num(var,nan=np.nanmean(var)); pinv=1.0/(var+1e-3)
    Vfill=np.nan_to_num(V,nan=np.nanmean(V))
    Dist=1-Ete@cen.T; out=np.zeros((len(Ete),M))
    for i in range(len(Ete)):
        w=pinv*np.exp(-Dist[i]*inv_tau); w=w/(w.sum()+EPS); out[i]=(w[:,None]*Vfill).sum(0)
    return out

def run(name, base, emb_loader, sub_size):
    tr=_load_jsonl(base/"train.jsonl"); te=_load_jsonl(base/"test.jsonl")
    models=[m for m in tr[0]['records'].keys() if not m.endswith('_think')]
    trs_f,_,trds=_score_tables(tr,models); tes_f,tec_f,teds=_score_tables(te,models)
    M=len(models)
    emb=emb_loader(tr,te); nrm=Normalizer('l2')
    Etr=nrm.fit_transform(emb[:len(tr)]); Ete=nrm.transform(emb[len(tr):])
    dsset=sorted(set(trds))
    tr_ds_idx={d:[i for i in range(len(tr)) if trds[i]==d] for d in dsset}
    def col_train_acc(trs):
        out=np.zeros((len(dsset),trs.shape[1]))
        for di,d in enumerate(dsset):
            sub=trs[tr_ds_idx[d]]; v=~np.isnan(sub)
            out[di]=np.where(v.any(0),np.where(v,sub,0).sum(0)/v.sum(0).clip(min=1),-1)
        return out
    def decomp(mi,label):
        mi=np.array(mi); trs=trs_f[:,mi]; tes=tes_f[:,mi]; tec=tec_f[:,mi]; tev=~np.isnan(tes)
        ca=col_train_acc(trs)
        bs_m=int(np.argmax(ca.mean(0)))
        sc=np.full((len(te),len(mi)),-1e9); sc[:,bs_m]=1e9
        bs=_score(sc,tes,tec,teds)[1]*100
        ds_best={d:int(np.argmax(ca[di])) for di,d in enumerate(dsset)}
        bp=np.array([ds_best[teds[i]] for i in range(len(te))])
        sc=np.full((len(te),len(mi)),-1e9); sc[np.arange(len(te)),bp]=1e9
        btw=_score(sc,tes,tec,teds)[1]*100
        orc=_score(np.where(tev,tes,-np.inf),tes,tec,teds)[1]*100
        P=prox(Etr,Ete,trs); px=_score(np.where(tev,P,-np.inf),tes,tec,teds)[1]*100
        print(f"  {label:14s} bs {bs:5.2f} btw {btw:5.2f} prox {px:5.2f} orc {orc:5.2f} "
              f"| -bs {px-bs:+5.2f} -btw {px-btw:+5.2f}")
        return px-btw
    def n_distinct_winners(mi):
        mi=np.array(mi); ca=col_train_acc(trs_f[:,mi])
        return len({int(np.argmax(ca[di])) for di in range(len(dsset))})
    print(f"== {name}: {M} models, {len(tr)}tr/{len(te)}te, {len(dsset)} datasets ==")
    decomp(list(range(M)), f"FULL({M})")
    rng=np.random.RandomState(0); wt=[]; got=0; tries=0
    while got<3 and tries<200:
        tries+=1
        pick=sorted(rng.choice(M,size=sub_size,replace=False).tolist())
        if n_distinct_winners(pick)<2: continue   # dominated by one model -> nothing to route, skip
        wt.append(decomp(pick, f"sub{got}({sub_size},{n_distinct_winners(pick)}w)")); got+=1
    print(f"  mean prox-between over sub-pools = {np.mean(wt):+.2f}\n")

def cached_emb(path):
    def f(tr,te): return np.load(path).astype(np.float32)
    return f
def minilm_emb(cache):
    def f(tr,te):
        if Path(cache).exists(): return np.load(cache)
        from sentence_transformers import SentenceTransformer
        m=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        e=m.encode([r['query'] for r in tr]+[r['query'] for r in te],batch_size=256,
                   show_progress_bar=False,convert_to_numpy=True).astype(np.float32)
        np.save(cache,e); return e
    return f

run("LRB", HERE/"baselines/AvengersPro/data/seed42_split0.7",
    cached_emb(HERE/"../../routing_artifacts/ec2_minilm_384d.npy"), sub_size=7)
run("FusionBench", HERE/"baselines/FusionBench/data/seed42_split0.7",
    minilm_emb("/tmp/emb_fusion_minilm.npy"), sub_size=7)
