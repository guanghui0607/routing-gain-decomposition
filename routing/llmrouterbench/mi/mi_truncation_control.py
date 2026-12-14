"""Confound-free truncation control: hold the ENCODER fixed (bge-m3, an 8192-token
long-context model) and vary ONLY the input window -- full query vs first-256
tokens -- then measure within-/between-task MI both ways. Because the model is
identical across arms, any difference is attributable to truncation alone (unlike
the cross-encoder Table 5, where model and context length co-vary).

If within-task MI is ~the same truncated vs full, the 256-token cap is not hiding
within-task routing signal. M*=cheapest-correct; 5-fold cross-fit logistic + kNN.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import Normalizer
HERE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(HERE)); from pareto_macro import _score_tables,_load_jsonl
LOG2=np.log(2)

def Hd(lab,K): c=np.bincount(lab,minlength=K).astype(float);p=c/c.sum();p=p[p>0];return -(p*np.log(p)).sum()/LOG2
def xce(X,y,K,fn,seed=0):
    if len(np.unique(y))<2 or len(y)<10: return None
    mn=np.bincount(y).min(); ns=min(5, mn if mn>=2 else 2)
    if ns<2: return None
    ce=[]
    for tr,te in StratifiedKFold(ns,shuffle=True,random_state=seed).split(X,y):
        if len(np.unique(y[tr]))<2: continue
        clf=fn().fit(X[tr],y[tr]); P=clf.predict_proba(X[te])
        full=np.full((len(te),K),1e-9)
        for j,c in enumerate(clf.classes_): full[:,c]=P[:,j]
        full/=full.sum(1,keepdims=True)
        ce.extend((-np.log(full[np.arange(len(te)),y[te]]+1e-12)/LOG2).tolist())
    return np.mean(ce) if ce else None
EST={'linear':lambda:LogisticRegression(max_iter=2000),
     'kNN':lambda:KNeighborsClassifier(n_neighbors=50,weights='distance')}

def mi(X, Mstar, ds, has, tasks):
    WI=[];WW=[];HW=[]
    for t in tasks:
        idx=np.where((ds==t)&has)[0]
        if len(idx)<60: continue
        y=Mstar[idx]; uy=np.unique(y); rm={v:i for i,v in enumerate(uy)}; yr=np.array([rm[v] for v in y]); Kt=len(uy)
        if Kt<2: WI.append(0.0);WW.append(len(idx));HW.append(0.0); continue
        H=Hd(yr,Kt); WI.append((H,yr,X[idx],Kt));WW.append(len(idx));HW.append(H)
    return WI,WW,HW

def run():
    tr=_load_jsonl(HERE/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
    te=_load_jsonl(HERE/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
    z=np.load(HERE/"router_data/supervised_pca96_seed42.p_te.npz",allow_pickle=True)
    models=[str(m) for m in z['models']]; rows=tr+te
    s,c,ds=_score_tables(rows,models); ds=np.array(ds)
    correct=(np.nan_to_num(s,nan=0.0)>=0.999); cost=np.where(np.isnan(c),1e9,c)
    has=correct.any(1); cc=np.where(correct,cost,1e18); Mstar=cc.argmin(1)
    tasks=sorted(set(ds))
    qs=[str(r.get('query') or r.get('prompt','')) for r in rows]

    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer
    enc=SentenceTransformer('BAAI/bge-m3',device='cpu'); enc.max_seq_length=8192
    tk=AutoTokenizer.from_pretrained('BAAI/bge-m3')
    # arm B: truncate each query to first 256 TOKENS, decode back to text
    def trunc256(q):
        ids=tk.encode(q,add_special_tokens=False)[:256]
        return tk.decode(ids,skip_special_tokens=True)
    frac_trunc=np.mean([len(tk.encode(q,add_special_tokens=False))>256 for q in qs])
    print(f"bge-m3 same-encoder truncation control: N={len(qs)} tasks={len(tasks)} frac>256tok={frac_trunc:.1%}",flush=True)

    arms={}
    print("encoding FULL ...",flush=True)
    qs_full=[tk.decode(tk.encode(q,add_special_tokens=False)[:8192],skip_special_tokens=True) for q in qs]
    arms['full']=Normalizer('l2').fit_transform(enc.encode(qs_full,batch_size=64,show_progress_bar=False).astype(np.float32))
    print("encoding FIRST-256-tok ...",flush=True)
    arms['trunc256']=Normalizer('l2').fit_transform(enc.encode([trunc256(q) for q in qs],batch_size=64,show_progress_bar=False).astype(np.float32))

    tm={t:i for i,t in enumerate(tasks)}; ytask=np.array([tm[t] for t in ds[has]]); Ht=Hd(ytask,len(tasks))
    print(f"\n{'arm':>10} {'est':>7} {'within%':>8} {'between%':>9}")
    for arm,X in arms.items():
        for en,fn in EST.items():
            WI,WW,HW=mi(X,Mstar,ds,has,tasks)
            vals=[]; ws=[]
            for item,w in zip(WI,WW):
                if isinstance(item,float): vals.append(0.0); ws.append(w); continue
                H,yr,Xt,Kt=item; ce=xce(Xt,yr,Kt,fn)
                if ce is None: continue
                vals.append(max(0.0,H-ce)); ws.append(w)
            within=np.average(vals,weights=ws); Hw=np.average([h if isinstance(h,float) else h for h in HW],weights=WW)
            cet=xce(X[has],ytask,len(tasks),fn); Ib=max(0.0,Ht-cet) if cet else 0.0
            print(f"{arm:>10} {en:>7} {100*within/max(Hw,1e-9):>7.1f}% {100*Ib/max(Ht,1e-9):>8.1f}%",flush=True)

run()
