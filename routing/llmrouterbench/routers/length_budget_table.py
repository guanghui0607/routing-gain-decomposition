"""Apples-to-apples budget-sliced Macro table with a LENGTH-ONLY router as a
first-class family, scored through the IDENTICAL pipeline as AP/BCE/prior/TriPrior:
pareto_macro._score (per-query summed cost, macro=unweighted per-dataset mean),
canonical budget cells, 5-seed leak-free val-select / eval-once protocol
(matches clean_protocol.py). The Length head is the SAME BCE multihead MLP but on
a single feature = standardized query token count; its p_len(q,m) replaces the
embedding head's p. Output: per-cell EVAL macro for {AP, BCE(emb head), Length,
TriPrior} so a 'Length' row sits next to the paper's baselines on the same ruler."""
import sys,numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer,StandardScaler
from sklearn.cluster import KMeans
import torch, torch.nn as nn
from transformers import AutoTokenizer
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl,_cluster_prior
EPS=1e-9; K_AP=60
VALS=[0,.2,.4,.6,.8,1.]; GRID=[(a,b,round(1-a-b,3)) for a in VALS for b in VALS if round(1-a-b,3) in VALS]
LAM=[0,0.025,0.05,0.1,0.15,0.2,0.3,0.5,0.75,1,1.5,2,3,5,10,50]; SEEDS=[0,1,2,3,42]
BENCH={
 'LRB':dict(tr="baselines/AvengersPro/data/seed42_split0.7/train.jsonl",te="baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            bce="router_data/supervised_pca96_seed42.p_te.npz",emb="../../routing_artifacts/ec2_minilm_384d.npy",budgets=[10,20,50,100,1e9]),
 'RB':dict(tr="baselines/RouterBench/data/seed42_split0.7/train.jsonl",te="baselines/RouterBench/data/seed42_split0.7/test.jsonl",
           bce="router_data/routerbench/supervised_seed42.p_te.npz",emb="../../routing_artifacts/routerbench_minilm_384d.npy",budgets=[1,2,5,10,1e9]),
}
tk=AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
def qtext(r):
    for k in ('query','prompt','question','text','input'):
        if k in r and isinstance(r[k],str): return r[k]
    return str(r)
class Head(nn.Module):
    def __init__(s,d,M): super().__init__(); s.net=nn.Sequential(nn.Linear(d,256),nn.GELU(),nn.Dropout(.1),nn.Linear(256,M))
    def forward(s,x): return s.net(x)
def train_head(X,Ctr,Xte,ep=80,bs=512,seed=0):
    torch.manual_seed(seed); M=Ctr.shape[1]
    msk=~np.isnan(Ctr); Cf=np.nan_to_num(Ctr)
    Xt=torch.tensor(X,dtype=torch.float32);Yt=torch.tensor(Cf,dtype=torch.float32);Mt=torch.tensor(msk,dtype=torch.float32);N=len(X)
    net=Head(X.shape[1],M);opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    for e in range(ep):
        net.train();pm=torch.randperm(N)
        for i in range(0,N,bs):
            ix=pm[i:i+bs];lg=net(Xt[ix])
            l=(nn.functional.binary_cross_entropy_with_logits(lg,Yt[ix],reduction='none')*Mt[ix]).sum()/(Mt[ix].sum()+EPS)
            opt.zero_grad();l.backward();opt.step()
    net.eval()
    with torch.no_grad(): return torch.sigmoid(net(torch.tensor(Xte,dtype=torch.float32))).numpy()
def macro(c,ds,idx):
    per={}
    for i in idx: per.setdefault(ds[i],[]).append(c[i])
    return np.mean([np.mean(v) for v in per.values()])*100
def main():
    for name,cfg in BENCH.items():
        tr=_load_jsonl(_HERE/cfg['tr']); te=_load_jsonl(_HERE/cfg['te'])
        z=np.load(_HERE/cfg['bce'],allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
        p=z['p_te'].astype(float); te_score=z['te_score']; cost_by_m=z['cost_by_m'].astype(float)
        tr_score,_,_=_score_tables(tr,models); _,te_cost,te_ds=_score_tables(te,models)
        N=te_score.shape[0]; valid=~np.isnan(te_score)
        cn=(cost_by_m-cost_by_m.min())/(cost_by_m.max()-cost_by_m.min()+EPS)
        emb=np.load(_HERE/cfg['emb']).astype(np.float32); nrm=Normalizer('l2')
        km=KMeans(K_AP,n_init=3,random_state=42).fit(nrm.fit_transform(emb[:len(tr)]))
        clu=_cluster_prior(tr_score,km.labels_,K_AP,M)[km.predict(nrm.transform(emb[len(tr):]))]
        mp=np.nan_to_num(np.nanmean(tr_score,0),nan=0.5); mpf=np.broadcast_to(mp[None,:],p.shape)
        ds=np.array(te_ds); corr=np.nan_to_num(te_score,nan=0.0); cq=np.where(np.isnan(te_cost),cost_by_m[None,:],te_cost)
        uds=sorted(set(te_ds)); idx_by_ds={d:np.where(ds==d)[0] for d in uds}
        # LENGTH head: train BCE multihead on standardized token count (train->test), same as p
        Ltr=np.array([[len(tk.encode(qtext(r)))] for r in tr],float); Lte=np.array([[len(tk.encode(qtext(r)))] for r in te],float)
        ss=StandardScaler().fit(Ltr); p_len=train_head(ss.transform(Ltr),tr_score,ss.transform(Lte))
        def pick(base,lam,idx):
            sc=np.where(valid,base-lam*cn[None,:],-np.inf); pk=sc.argmax(1)
            return corr[np.arange(N),pk], cq[np.arange(N),pk][idx].sum()
        FAM={'AP':lambda cf:clu,'BCE':lambda cf:p,'Length':lambda cf:p_len,
             'TriPrior':lambda cf:cf[0]*p+cf[1]*mpf+cf[2]*clu}
        def best_on(idx,B,fam):
            best=None; cands=GRID if fam=='TriPrior' else [None]
            for cf in cands:
                base=FAM[fam](cf)
                for lam in LAM:
                    c,cost=pick(base,lam,idx)
                    if cost<=B and (best is None or macro(c,ds,idx)>best[0]): best=(macro(c,ds,idx),base,lam)
            return best
        print(f"\n===== {name}: budget-sliced EVAL macro (5-seed leak-free val-select/eval-once) =====")
        print(f"  {'budget':>7} "+ " ".join(f"{f:>14}" for f in FAM))
        for B in cfg['budgets']:
            acc={f:[] for f in FAM}
            for s in SEEDS:
                rng=np.random.RandomState(s); val=[];ev=[]
                for d in uds:
                    ii=idx_by_ds[d].copy(); rng.shuffle(ii); h=len(ii)//2; val+=list(ii[:h]); ev+=list(ii[h:])
                val=np.array(val); ev=np.array(ev)
                for f in FAM:
                    b=best_on(val,B,f)
                    if b is None: acc[f].append(float('nan')); continue
                    c,_=pick(b[1],b[2],ev); acc[f].append(macro(c,ds,ev))
            lbl='unc' if B>1e8 else f'<=${int(B)}'
            print(f"  {lbl:>7} "+" ".join(f"{np.nanmean(acc[f]):6.2f}±{np.nanstd(acc[f]):4.2f}" for f in FAM))
if __name__=='__main__': main()
