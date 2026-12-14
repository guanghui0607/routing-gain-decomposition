"""Adversarial validation of the MI estimator used for the headline table.
Three conditions, same estimator (cross-fit CE lower bound), LRB, MiniLM:
  REAL      : true (phi, M*) -- should reproduce within 2.0% / between 92.1%
  SHUF-M*   : M* permuted WITHIN each task -> destroys phi->M* dependence -> must read ~0%
  SHUF-PHI  : phi rows permuted -> destroys all phi info -> within & between must read ~0%
A correct estimator returns ~0 on the shuffled controls. If it does, the 2%/92% are
real signal, not estimator bias.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score_tables,_load_jsonl
LOG2=np.log(2)
def Hd(l,K):c=np.bincount(l,minlength=K).astype(float);p=c/c.sum();p=p[p>0];return -(p*np.log(p)).sum()/LOG2
def ce(X,y,K,nf=5):
    if len(np.unique(y))<2 or len(y)<2*nf:return None
    mn=np.bincount(y).min();ns=min(nf,mn if mn>=2 else 2)
    if ns<2:return None
    sk=StratifiedKFold(ns,shuffle=True,random_state=0);out=[]
    for tr,te in sk.split(X,y):
        if len(np.unique(y[tr]))<2:continue
        c=LogisticRegression(max_iter=1000).fit(X[tr],y[tr]);P=c.predict_proba(X[te])
        f=np.full((len(te),K),1e-9)
        for j,cl in enumerate(c.classes_):f[:,cl]=P[:,j]
        f/=f.sum(1,keepdims=True);out+=(-np.log(f[np.arange(len(te)),y[te]]+1e-12)/LOG2).tolist()
    return np.mean(out) if out else None

tr=_load_jsonl(HERE/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te=_load_jsonl(HERE/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z=np.load(HERE/"router_data/supervised_pca96_seed42.p_te.npz",allow_pickle=True);models=[str(m) for m in z['models']];M=len(models)
rows=tr+te;s,c,ds=_score_tables(rows,models);ds=np.array(ds)
corr=(np.nan_to_num(s,nan=0.0)>=0.999);cost=np.where(np.isnan(c),1e9,c)
has=corr.any(1);cc=np.where(corr,cost,1e18);Mstar=cc.argmin(1)
emb=np.load(HERE/"../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32)
X=Normalizer('l2').fit_transform(emb[:len(rows)])
tasks=sorted(set(ds)); rng=np.random.RandomState(0)

def within(Mlab, Xuse):
    WI=[];WW=[];HW=[]
    for t in tasks:
        idx=np.where((ds==t)&has)[0]
        if len(idx)<60:continue
        y=Mlab[idx];uy=np.unique(y)
        if len(uy)<2:WI.append(0);WW.append(len(idx));HW.append(0);continue
        rm={v:i for i,v in enumerate(uy)};yr=np.array([rm[v] for v in y]);K=len(uy)
        H=Hd(yr,K);e=ce(Xuse[idx],yr,K)
        if e is None:continue
        WI.append(max(0.0,H-e));WW.append(len(idx));HW.append(H)
    return np.average(WI,weights=WW),np.average(HW,weights=WW)
def between(Xuse):
    tm={t:i for i,t in enumerate(tasks)};yt=np.array([tm[t] for t in ds[has]])
    H=Hd(yt,len(tasks));e=ce(Xuse[has],yt,len(tasks));return (max(0.0,H-e) if e else 0.0),H

# REAL
wI,wH=within(Mstar,X); bI,bH=between(X)
print(f"REAL      within {100*wI/wH:.1f}%  between {100*bI/bH:.1f}%   (expect ~2 / ~92)")
# SHUF-M*: permute M* within each task
Msh=Mstar.copy()
for t in tasks:
    idx=np.where(ds==t)[0]; Msh[idx]=Mstar[idx][rng.permutation(len(idx))]
wI2,wH2=within(Msh,X)
print(f"SHUF-M*   within {100*wI2/wH2:.1f}%                          (expect ~0; estimator bias floor)")
# SHUF-PHI: permute phi rows globally
Xsh=X[rng.permutation(len(X))]
wI3,wH3=within(Mstar,Xsh); bI3,bH3=between(Xsh)
print(f"SHUF-PHI  within {100*wI3/wH3:.1f}%  between {100*bI3/bH3:.1f}%   (expect ~0 / ~0)")
print("VERDICT: estimator sound iff both shuffles ~0 and REAL matches 2/92.")
