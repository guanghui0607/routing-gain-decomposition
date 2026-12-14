"""Direct measurement of I(phi(X); M*(X) | T) -- the keystone quantity in Prop 2.
M*(x) = cheapest-correct model (deterministic routing target), restricted to queries
with >=1 correct model. Variational lower bound on conditional entropy via a trained
classifier (logistic on the SAME MiniLM embedding the routers use), 5-fold cross-fit
so CE is held-out (no overfit inflation).

  I(phi; M* | T) >= H(M*|T) - CE_test(phi->M* within task)   [bits]
  between-task signal: I(phi; T) lower bound via phi->task classifier (for contrast)

If within-task MI ~= 0, the query carries essentially no information about WHICH model
to pick beyond task identity -> the routing ceiling is informational, measured directly.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score_tables,_load_jsonl
LOG2=np.log(2)

def Hdist(labels, K):
    c=np.bincount(labels,minlength=K).astype(float); p=c/c.sum()
    p=p[p>0]; return -(p*np.log(p)).sum()/LOG2  # bits

def cross_fit_ce(X, y, K, nfold=5, seed=0):
    """Held-out cross-entropy of phi->y classifier, in bits. Returns mean CE per sample."""
    if len(np.unique(y))<2 or len(y)<2*nfold: return None
    skf=StratifiedKFold(n_splits=min(nfold,np.bincount(y).min() if np.bincount(y).min()>=2 else 2),
                        shuffle=True,random_state=seed)
    ce=[]
    classes=np.arange(K)
    for tr,te in skf.split(X,y):
        if len(np.unique(y[tr]))<2: continue
        clf=LogisticRegression(max_iter=2000,C=1.0).fit(X[tr],y[tr])
        P=clf.predict_proba(X[te])  # columns = clf.classes_
        # map to full K
        full=np.full((len(te),K),1e-9); 
        for j,c in enumerate(clf.classes_): full[:,c]=P[:,j]
        full=full/full.sum(1,keepdims=True)
        ll=np.log(full[np.arange(len(te)),y[te]]+1e-12)/LOG2
        ce.extend((-ll).tolist())
    return np.mean(ce) if ce else None

def run(name, trp, tep, bcep, embp):
    tr=_load_jsonl(HERE/trp); te=_load_jsonl(HERE/tep)
    z=np.load(HERE/bcep,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    # combine train+test for a clean MI estimate (cross-fit handles overfit)
    rows=tr+te
    s,c,ds=_score_tables(rows,models); ds=np.array(ds)
    emb=np.load(HERE/embp).astype(np.float32)
    emb=emb[:len(rows)]  # align
    X=Normalizer('l2').fit_transform(emb)
    # M* = cheapest-correct (deterministic), keep queries with >=1 correct
    correct=(np.nan_to_num(s,nan=0.0)>=0.999)
    cost=np.where(np.isnan(c),1e9,c)
    has=correct.any(1)
    cc=np.where(correct,cost,1e18)
    Mstar=cc.argmin(1)
    # ---- WITHIN-TASK conditional MI lower bound ----
    tasks=sorted(set(ds)); within_I=[]; weights=[]
    for t in tasks:
        idx=np.where((ds==t)&has)[0]
        if len(idx)<50: continue
        y=Mstar[idx]; Xt=X[idx]
        # relabel to 0..k-1 present
        uy=np.unique(y); remap={v:i for i,v in enumerate(uy)}; yr=np.array([remap[v] for v in y]); Kt=len(uy)
        if Kt<2:  # only one model ever best in this task -> zero within-task routing info
            within_I.append(0.0); weights.append(len(idx)); continue
        H=Hdist(yr,Kt)
        ce=cross_fit_ce(Xt,yr,Kt,seed=0)
        if ce is None: continue
        I=max(0.0, H-ce)  # lower bound, clip at 0
        within_I.append(I); weights.append(len(idx))
    within=np.average(within_I,weights=weights)
    # max possible within-task info = weighted mean H(M*|t)
    Hwithin=[]
    for t,w in zip(tasks,weights[:len(tasks)]): pass
    # recompute Hwithin cleanly
    HW=[]; WW=[]
    for t in tasks:
        idx=np.where((ds==t)&has)[0]
        if len(idx)<50: continue
        y=Mstar[idx]; uy=np.unique(y); remap={v:i for i,v in enumerate(uy)}; yr=np.array([remap[v] for v in y])
        HW.append(Hdist(yr,len(uy))); WW.append(len(idx))
    Hwithin_mean=np.average(HW,weights=WW)
    # ---- BETWEEN-TASK contrast: I(phi; T) lower bound (does phi recover the task at all?) ----
    tmap={t:i for i,t in enumerate(tasks)}; ytask=np.array([tmap[t] for t in ds[has]])
    Xh=X[has]
    Htask=Hdist(ytask,len(tasks))
    ce_task=cross_fit_ce(Xh,ytask,len(tasks),seed=0)
    Itask=max(0.0,Htask-ce_task) if ce_task else 0.0
    print(f"== {name} (M={M}, tasks={len(tasks)}, N_routable={has.sum()}) ==")
    print(f"  WITHIN-task  I(phi; M*|T) >= {within:.3f} bits   (max possible H(M*|T)={Hwithin_mean:.3f} bits  -> recovers {100*within/max(Hwithin_mean,1e-9):.1f}%)")
    print(f"  BETWEEN-task I(phi; T)    >= {Itask:.3f} bits   (max possible H(T)={Htask:.3f} bits  -> recovers {100*Itask/max(Htask,1e-9):.1f}%)")
    print()

run("LRB","baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy")

run("RB","baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")
