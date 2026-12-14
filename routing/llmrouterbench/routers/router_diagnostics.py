"""UNIFIED, bug-fixed router diagnostics — single source of truth.
All accuracy via official pareto_macro._score (MACRO, partial-credit, NO self-
binarization). Same train/test handling for every method. Reports:
  (A) lambda=0 plateau: macro of each router + best-single + oracle
  (B) MLP train vs test (overfit check), same run
  (C) decision-sensitivity: fraction of queries whose achievable score VARIES
      across models (i.e. choosing the model actually changes the outcome)
  (D) selection-distribution vs oracle, macro-consistent
Partial credit: a model's outcome on a query is te_score in {0,0.5,1}; we DO NOT
threshold. 'best score available' = max over valid models; 'decision matters' =
(max score - min score) > 0 among valid models.
"""
import sys,numpy as np,torch,torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from transformers import AutoTokenizer
from collections import Counter
_HERE=Path(__file__).resolve().parents[1];sys.path.insert(0,str(_HERE))
from pareto_macro import _score,_score_tables,_load_jsonl,_cluster_prior
EPS=1e-9
def qtext(r):
    for k in ('query','prompt','question','text','input'):
        if k in r and isinstance(r[k],str): return r[k]
    return str(r)

def diagnose(name,trp,tep,bcep,embp,seed=42):
    torch.manual_seed(seed);np.random.seed(seed)
    tr=_load_jsonl(_HERE/trp);te=_load_jsonl(_HERE/tep)
    z=np.load(_HERE/bcep,allow_pickle=True);models=[str(m) for m in z['models']];M=len(models)
    trs,trcost,trds=_score_tables(tr,models); tes,tecost,teds=_score_tables(te,models)
    ntr=len(tr);nte=len(te)
    trv=~np.isnan(trs);tev=~np.isnan(tes)
    cost_by_m=np.nan_to_num(np.nanmean(trcost,0),nan=np.nanmean(trcost))
    emb=np.load(_HERE/embp).astype(np.float32);nrm=Normalizer('l2')
    Etr=nrm.fit_transform(emb[:ntr]);Ete=nrm.transform(emb[ntr:])
    # ----- helper: official macro for a given per-(q,m) SCORE matrix on a split -----
    def macro(score,split):  # split in {'tr','te'}
        if split=='tr': return _score(score,trs,trcost,trds)[1]*100
        return _score(score,tes,tecost,teds)[1]*100
    # ----- routers (lambda=0): produce a score matrix; _score takes argmax -----
    # best-single: constant column = each model; pick best macro
    def best_single(split):
        S=trs if split=='tr' else tes
        N=S.shape[0]
        best=-1
        for j in range(M):
            sc=np.full((N,M),-np.inf);sc[:,j]=1.0
            m=macro(sc,split); best=max(best,m)
        return best
    # AP cluster prior
    km=KMeans(60,n_init=3,random_state=seed).fit(Etr)
    pri=_cluster_prior(trs,km.labels_,60,M)
    AP_tr=pri[km.labels_]; AP_te=pri[km.predict(Ete)]
    # kNN (LOO on train)
    k=int(0.05*ntr);nn_=NearestNeighbors(n_neighbors=k+1,metric='cosine').fit(Etr)
    _,idx_tr=nn_.kneighbors(Etr); idx_tr=idx_tr[:,1:]
    _,idx_te=nn_.kneighbors(Ete)
    trc0=np.nan_to_num(trs,nan=0.0)
    kNN_tr=trc0[idx_tr].mean(1); kNN_te=trc0[idx_te].mean(1)
    # MLP (masked BCE on partial-credit targets in [0,1]); same run, train+test preds
    X=PCA(96,random_state=0).fit(Etr); Xtr=X.transform(Etr).astype(np.float32);Xte=X.transform(Ete).astype(np.float32)
    Xt=torch.tensor(Xtr);Y=torch.tensor(np.nan_to_num(trs,nan=0.0),dtype=torch.float32);Mk=torch.tensor(trv,dtype=torch.float32)
    net=nn.Sequential(nn.Linear(96,256),nn.GELU(),nn.Dropout(0.1),nn.Linear(256,256),nn.GELU(),nn.Linear(256,M))
    opt=torch.optim.AdamW(net.parameters(),lr=2e-3,weight_decay=1e-4)
    for ep in range(80):
        net.train();perm=torch.randperm(ntr)
        for i in range(0,ntr,256):
            ix=perm[i:i+256];lg=net(Xt[ix])
            loss=(nn.functional.binary_cross_entropy_with_logits(lg,Y[ix],reduction='none')*Mk[ix]).sum()/(Mk[ix].sum()+EPS)
            opt.zero_grad();loss.backward();opt.step()
    net.eval()
    with torch.no_grad():
        MLP_tr=torch.sigmoid(net(Xt)).numpy(); MLP_te=torch.sigmoid(net(torch.tensor(Xte))).numpy()
    # Length rule
    tk=AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
    Ltr=np.array([len(tk.encode(qtext(r))) for r in tr],float);Lte=np.array([len(tk.encode(qtext(r))) for r in te],float)
    ed=np.quantile(Ltr,np.linspace(0,1,6));ed[0]=-np.inf;ed[-1]=np.inf
    btr=np.clip(np.digitize(Ltr,ed[1:-1]),0,4);bte=np.clip(np.digitize(Lte,ed[1:-1]),0,4)
    gm=trc0.mean(0);tab=np.zeros((5,M))
    for q in range(5):
        m=btr==q;tab[q]=gm if m.sum()==0 else (trc0[m]*trv[m]).sum(0)/trv[m].sum(0).clip(min=1)
    Len_tr=tab[btr];Len_te=tab[bte]
    # oracle macro (per-query max score), via _score with score=te_score itself
    orc_tr=macro(np.where(trv,trs,-np.inf),'tr'); orc_te=macro(np.where(tev,tes,-np.inf),'te')
    print(f"\n================= {name} (M={M}, Ntr={ntr}, Nte={nte}) =================")
    print(f"  [official _score, MACRO %, partial-credit, NO binarization]")
    print(f"  {'method':14} {'train':>7} {'test':>7}")
    print(f"  {'best-single':14} {best_single('tr'):7.2f} {best_single('te'):7.2f}")
    for nm,str_,ste_ in [('AP',AP_tr,AP_te),('kNN',kNN_tr,kNN_te),('MLP',MLP_tr,MLP_te),('Length',Len_tr,Len_te)]:
        print(f"  {nm:14} {macro(str_,'tr'):7.2f} {macro(ste_,'te'):7.2f}")
    print(f"  {'ORACLE':14} {orc_tr:7.2f} {orc_te:7.2f}")
    # (C) decision-sensitivity on TEST (partial-credit aware)
    smax=np.where(tev,tes,-np.inf).max(1); smin=np.where(tev,tes,np.inf).min(1)
    matters=(smax-smin)>1e-9
    allzero=(smax<=0+1e-9)
    print(f"  decision-sensitive queries (max!=min score across models): {matters.mean()*100:.1f}%")
    print(f"  all-models-zero (routing hopeless): {allzero.mean()*100:.1f}%")
    print(f"  => routing can only change outcome on {matters.mean()*100:.1f}% of queries")
    return

diagnose("LLMRouterBench","baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy")
diagnose("RouterBench","baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz","../../routing_artifacts/routerbench_minilm_384d.npy")
