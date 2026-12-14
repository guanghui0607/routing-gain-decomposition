import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score_tables,_load_jsonl
LOG2=np.log(2)
def Hdist(labels,K):
    c=np.bincount(labels,minlength=K).astype(float); p=c/c.sum(); p=p[p>0]; return -(p*np.log(p)).sum()/LOG2
def cross_fit_ce(X,y,K,nfold=5,seed=0):
    if len(np.unique(y))<2 or len(y)<2*nfold: return None
    mn=np.bincount(y).min()
    skf=StratifiedKFold(n_splits=min(nfold,mn if mn>=2 else 2),shuffle=True,random_state=seed)
    ce=[]
    for tr,te in skf.split(X,y):
        if len(np.unique(y[tr]))<2: continue
        clf=LogisticRegression(max_iter=2000,C=1.0).fit(X[tr],y[tr])
        P=clf.predict_proba(X[te]); full=np.full((len(te),K),1e-9)
        for j,c in enumerate(clf.classes_): full[:,c]=P[:,j]
        full=full/full.sum(1,keepdims=True)
        ce.extend((-np.log(full[np.arange(len(te)),y[te]]+1e-12)/LOG2).tolist())
    return np.mean(ce) if ce else None
def _embed(rows, cache):
    """MiniLM-L6 query embeddings (train+test concat order). Regenerates inline
    if the cache is absent, so the script is self-contained."""
    cache=Path(cache)
    if cache.exists():
        return np.load(cache).astype(np.float32)[:len(rows)]
    from sentence_transformers import SentenceTransformer
    qs=[str(r.get('query') or r.get('prompt') or r.get('question') or '') for r in rows]
    E=SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2',device='cpu').encode(
        qs,batch_size=64,show_progress_bar=False,convert_to_numpy=True).astype(np.float32)
    try: np.save(cache,E)
    except Exception: pass
    return E

def run(name,base,cache):
    tr=_load_jsonl(HERE/base/"train.jsonl"); te=_load_jsonl(HERE/base/"test.jsonl"); rows=tr+te
    models=[m for m in rows[0]['records'].keys() if not m.endswith('_think')]; M=len(models)
    s,c,ds=_score_tables(rows,models); ds=np.array(ds)
    emb=_embed(rows,cache)[:len(rows)]; X=Normalizer('l2').fit_transform(emb)
    correct=(np.nan_to_num(s,nan=0.0)>=0.999); cost=np.where(np.isnan(c),1e9,c)
    has=correct.any(1); cc=np.where(correct,cost,1e18); Mstar=cc.argmin(1)
    tasks=sorted(set(ds)); WI=[];WW=[];HW=[]
    for t in tasks:
        idx=np.where((ds==t)&has)[0]
        if len(idx)<50: continue
        y=Mstar[idx]; uy=np.unique(y); remap={v:i for i,v in enumerate(uy)}; yr=np.array([remap[v] for v in y]); Kt=len(uy)
        if Kt<2: WI.append(0.0);WW.append(len(idx));HW.append(0.0); continue
        H=Hdist(yr,Kt); ce=cross_fit_ce(X[idx],yr,Kt)
        if ce is None: continue
        WI.append(max(0.0,H-ce)); WW.append(len(idx)); HW.append(H)
    within=np.average(WI,weights=WW); Hwithin=np.average(HW,weights=WW)
    tmap={t:i for i,t in enumerate(tasks)}; ytask=np.array([tmap[t] for t in ds[has]])
    Htask=Hdist(ytask,len(tasks)); ce_t=cross_fit_ce(X[has],ytask,len(tasks)); Itask=max(0.0,Htask-ce_t) if ce_t else 0.0
    print(f"== {name} (M={M}, tasks={len(tasks)}, N_routable={has.sum()}) ==")
    print(f"  WITHIN-task  I(phi; M*|T) >= {within:.3f} bits   (max H(M*|T)={Hwithin:.3f}  -> {100*within/max(Hwithin,1e-9):.1f}%)")
    print(f"  BETWEEN-task I(phi; T)    >= {Itask:.3f} bits   (max H(T)={Htask:.3f}  -> {100*Itask/max(Htask,1e-9):.1f}%)")
run("FusionBench","baselines/FusionBench/data/seed42_split0.7",HERE/"baselines/FusionBench/emb_minilm_l6.npy")
run("EmbedLLM","baselines/EmbedLLM/data/seed42_split0.7",HERE/"baselines/EmbedLLM/emb_minilm_l6.npy")
