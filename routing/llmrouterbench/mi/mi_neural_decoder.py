"""W3: confirm within-task I(phi; M*|T) ~= 0 is not merely 'undecodable by a
linear/kNN probe' by trying STRONGER trained decoders -- a multilayer perceptron
(trained neural net) and HistGradientBoosting -- under the same cross-fit CE
lower-bound protocol. If a trained nonlinear decoder still recovers ~0% within
task while recovering most of the between-task signal, the near-zero is a
property of the data, not of decoder weakness.

  I(phi; M*|T) >= H(M*|T) - CE_xfit(decoder: phi -> M* within task)   [bits]

Decoders: linear (reference), MLP (trained), HistGBM. Encoders: MiniLM-384 and
Qwen2.5-7B prefill (strongest available representation). M*=cheapest-correct.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score_tables,_load_jsonl
LOG2=np.log(2)

def Hd(lab,K):
    c=np.bincount(lab,minlength=K).astype(float);p=c/c.sum();p=p[p>0];return -(p*np.log(p)).sum()/LOG2
def xfit_ce(X,y,K,clf_fn,nfold=5,seed=0):
    if len(np.unique(y))<2 or len(y)<2*nfold: return None
    mn=np.bincount(y).min(); ns=min(nfold, mn if mn>=2 else 2)
    if ns<2: return None
    skf=StratifiedKFold(n_splits=ns,shuffle=True,random_state=seed); ce=[]
    for tr,te in skf.split(X,y):
        if len(np.unique(y[tr]))<2: continue
        clf=clf_fn().fit(X[tr],y[tr]); P=clf.predict_proba(X[te])
        full=np.full((len(te),K),1e-9)
        for j,c in enumerate(clf.classes_): full[:,c]=P[:,j]
        full/=full.sum(1,keepdims=True)
        ce.extend((-np.log(full[np.arange(len(te)),y[te]]+1e-12)/LOG2).tolist())
    return np.mean(ce) if ce else None

DECODERS={
 'linear': lambda: LogisticRegression(max_iter=2000,C=1.0),
 'MLP':    lambda: MLPClassifier(hidden_layer_sizes=(256,128),alpha=1e-3,max_iter=300,
                                 early_stopping=False,n_iter_no_change=10,random_state=0),
 'HistGBM':lambda: HistGradientBoostingClassifier(max_iter=200,learning_rate=0.1,
                                 max_depth=None,l2_regularization=1.0,random_state=0),
}

def load_phi(path):
    a=np.load(HERE/path)
    if a.ndim==3:
        L=a.shape[1]; a=a[:,L//2:,:].mean(1)
    return Normalizer('l2').fit_transform(a.astype(np.float32))

def run(name, trp, tep, bcep, encoders):
    tr=_load_jsonl(HERE/trp); te=_load_jsonl(HERE/tep)
    z=np.load(HERE/bcep,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    rows=tr+te; s,c,ds=_score_tables(rows,models); ds=np.array(ds)
    correct=(np.nan_to_num(s,nan=0.0)>=0.999); cost=np.where(np.isnan(c),1e9,c)
    has=correct.any(1); cc=np.where(correct,cost,1e18); Mstar=cc.argmin(1)
    tasks=sorted(set(ds))
    print(f"\n=== {name}: M={M} tasks={len(tasks)} N_routable={has.sum()} ===")
    print(f"{'encoder':>15} {'decoder':>8} {'within%':>8} {'between%':>9}")
    for ename,epath in encoders:
        X=load_phi(epath)[:len(rows)]
        tm={t:i for i,t in enumerate(tasks)}; ytask=np.array([tm[t] for t in ds[has]])
        Ht=Hd(ytask,len(tasks))
        for dname,fn in DECODERS.items():
            # skip Qwen7B-prefill x HistGBM: 3584-d GBM cross-fit is ~hours and
            # redundant (Qwen7B+MLP already hits 0.0% within-task).
            if dname=='HistGBM' and 'prefill' in ename:
                print(f"{ename:>15} {dname:>8} {'(skipped: redundant+expensive)':>20}",flush=True); continue
            WI=[];WW=[];HW=[]
            for t in tasks:
                idx=np.where((ds==t)&has)[0]
                if len(idx)<60: continue
                y=Mstar[idx]; uy=np.unique(y); rm={v:i for i,v in enumerate(uy)}
                yr=np.array([rm[v] for v in y]); Kt=len(uy)
                if Kt<2: WI.append(0.0);WW.append(len(idx));HW.append(0.0); continue
                H=Hd(yr,Kt); ce=xfit_ce(X[idx],yr,Kt,fn)
                if ce is None: continue
                WI.append(max(0.0,H-ce));WW.append(len(idx));HW.append(H)
            within=np.average(WI,weights=WW); Hw=np.average(HW,weights=WW)
            cet=xfit_ce(X[has],ytask,len(tasks),fn); Ib=max(0.0,Ht-cet) if cet else 0.0
            print(f"{ename:>15} {dname:>8} {100*within/max(Hw,1e-9):>7.1f}% {100*Ib/max(Ht,1e-9):>8.1f}%",flush=True)

run("LRB","baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
    "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
    "router_data/supervised_pca96_seed42.p_te.npz",
    [('MiniLM-384','../../routing_artifacts/ec2_minilm_384d.npy'),
     ('Qwen7B-prefill','../../routing_artifacts/qwen7b_prefill_acts.npy')])
run("RB","baselines/RouterBench/data/seed42_split0.7/train.jsonl",
    "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
    "router_data/routerbench/supervised_seed42.p_te.npz",
    [('MiniLM-384','../../routing_artifacts/routerbench_minilm_384d.npy')])
