#!/usr/bin/env python3
"""Is within-task routing blindness a real information ceiling, or an
IMBALANCE artefact of imbalance-naive classifiers + AvgAcc/plain-AUC metrics?

Root-cause hypothesis (reviewer/author): within a task one model usually
dominates, so the routing-relevant cases (default model FAILS, another wins)
are a small MINORITY. A BCE/logistic probe rationally collapses to the
majority ("always the default"), giving within-task AUC ~0.62 and AvgAcc that
can't see the minority. This may be METHOD/METRIC failure, not absent signal.

We separate two hypotheses on LRB (the load-bearing pool), controlling for task:
  H-absent    : signal genuinely not on the minority -> plateau is real
  H-suppressed: signal is there but naive-probe + AvgAcc hid it -> wrong instrument

Two targets, both WITHIN task (per-dataset), evaluated on the MINORITY with
imbalance-aware learners and imbalance-aware metrics (PR-AUC lift over base
rate, recall@precision), which AvgAcc/argmax cannot surface:

  (A) per-(task,model) correctness: predict whether model m is correct on x.
  (B) ESCALATION (the real routing decision): within a task, does query x need
      a model OTHER than the task-default best-single (i.e. default fails here
      but some model succeeds)? This is the decision-relevant minority.

For each we compare:
  naive logistic (matches canonical within_task_signal.py) ;
  class-weight='balanced' (cost-sensitive) ; random oversampling.
Metrics: ROC-AUC, PR-AUC and its lift over base rate, recall@precision>=0.5.
If imbalance-aware learners lift minority PR-AUC decisively above base rate,
the plateau is an instrument artefact; if not, it is confirmed under the
CORRECT instrument (closing the 'you used a balanced classifier + AvgAcc' hole).
"""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl

RNG=np.random.RandomState(42)

def recall_at_precision(y,s,pmin=0.5):
    if len(set(y))<2: return float('nan')
    p,r,_=precision_recall_curve(y,s)
    ok=p[:-1]>=pmin
    return float(r[:-1][ok].max()) if ok.any() else 0.0

def oversample(X,y):
    y=np.asarray(y); idx0=np.where(y==0)[0]; idx1=np.where(y==1)[0]
    if len(idx0)==0 or len(idx1)==0: return X,y
    n=max(len(idx0),len(idx1))
    a=RNG.choice(idx0,n,replace=True); b=RNG.choice(idx1,n,replace=True)
    ii=np.concatenate([a,b]); return X[ii],y[ii]

def fit_eval(Xtr,ytr,Xte,yte):
    """returns dict of metrics for naive / balanced / oversample, on MINORITY."""
    out={}
    base=yte.mean()                      # base rate of the positive (minority) class
    for tag,mk in [('naive',dict(C=1,max_iter=500)),
                   ('balanced',dict(C=1,max_iter=500,class_weight='balanced'))]:
        lr=LogisticRegression(**mk).fit(Xtr,ytr); s=lr.predict_proba(Xte)[:,1]
        out[tag]=dict(auc=roc_auc_score(yte,s), pr=average_precision_score(yte,s),
                      lift=average_precision_score(yte,s)/max(base,1e-9),
                      recP=recall_at_precision(yte,s))
    Xo,yo=oversample(Xtr,ytr)
    lr=LogisticRegression(C=1,max_iter=500).fit(Xo,yo); s=lr.predict_proba(Xte)[:,1]
    out['oversample']=dict(auc=roc_auc_score(yte,s), pr=average_precision_score(yte,s),
                           lift=average_precision_score(yte,s)/max(base,1e-9),
                           recP=recall_at_precision(yte,s))
    out['base_rate']=base
    return out

trf="baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
tef="baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
bcef="router_data/supervised_pca96_seed42.p_te.npz"
embf="../../routing_artifacts/ec2_minilm_384d.npy"

tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
z=np.load(_HERE/bcef,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
tr_score,_,_=_score_tables(tr,models); te_score=z['te_score']
_,_,tds=_score_tables(te,models); _,_,trds=_score_tables(tr,models)
tds=np.array(tds); trds=np.array(trds)
cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
E=Normalizer('l2').fit_transform(np.load(_HERE/embf).astype(np.float32)); ntr=len(tr)
Etr,Ete=E[:ntr],E[ntr:]
Ctr=np.nan_to_num(tr_score,nan=0.0); Cte=np.nan_to_num(te_score,nan=0.0)
Ctr_b=Ctr>=0.999; Cte_b=Cte>=0.999

def agg(rows,key):
    v=[r[key] for r in rows if not np.isnan(r[key])]
    return (np.mean(v),len(v)) if v else (float('nan'),0)

# ---------- (A) per-(task,model) correctness, imbalance-aware ----------
print("="*68)
print("(A) WITHIN-TASK per-(task,model) correctness probe (LRB, MiniLM)")
print("    target: is model m correct on x?  minority = whichever class is rarer")
print("="*68)
rows=[]
for m in range(M):
    for d in sorted(set(trds)):
        mtr=(trds==d)&(~np.isnan(tr_score[:,m])); mte=(tds==d)&(~np.isnan(te_score[:,m]))
        if mtr.sum()<40 or mte.sum()<20: continue
        ytr=Ctr_b[mtr,m].astype(int); yte=Cte_b[mte,m].astype(int)
        if len(set(ytr))<2 or len(set(yte))<2: continue
        # orient so positive = MINORITY class in train
        if ytr.mean()>0.5: ytr=1-ytr; yte=1-yte
        rows.append(fit_eval(Etr[mtr],ytr,Ete[mte],yte))
for lab in ['auc','pr','lift','recP']:
    line=f"  {lab:>5}:"
    for tag in ['naive','balanced','oversample']:
        v=np.nanmean([r[tag][lab] for r in rows])
        line+=f"  {tag}={v:.3f}"
    print(line)
print(f"  (n={len(rows)} task-model cells, mean minority base rate {np.mean([r['base_rate'] for r in rows]):.3f})")

# ---------- (B) escalation target: default fails but some model wins ----------
print("\n"+"="*68)
print("(B) ESCALATION target (the routing decision): within a task, does x need")
print("    a model other than the task-default best-single? minority = escalate")
print("="*68)
rowsB=[]
tot_esc=[]
for d in sorted(set(trds)):
    mtr=trds==d; mte=tds==d
    if mtr.sum()<40 or mte.sum()<20: continue
    # task default = train-selected best-single model (pure accuracy) for this task
    td=int(np.argmax(Ctr[mtr].mean(0)))
    # escalation needed: default WRONG on x AND some model right
    ytr=((Ctr[mtr,td]<0.5)&(Ctr[mtr].max(1)>=0.999)).astype(int)
    yte=((Cte[mte,td]<0.5)&(Cte[mte].max(1)>=0.999)).astype(int)
    tot_esc.append(yte.mean())
    if len(set(ytr))<2 or len(set(yte))<2: continue
    rowsB.append(fit_eval(Etr[mtr],ytr,Ete[mte],yte))
for lab in ['auc','pr','lift','recP']:
    line=f"  {lab:>5}:"
    for tag in ['naive','balanced','oversample']:
        v=np.nanmean([r[tag][lab] for r in rowsB])
        line+=f"  {tag}={v:.3f}"
    print(line)
print(f"  (n={len(rowsB)} tasks, mean escalation base rate {np.mean(tot_esc):.3f})")

print("\nREADING: lift = PR-AUC / base_rate. lift~1 and recP~base => query cannot")
print("detect the minority even with imbalance-aware learners -> plateau is REAL")
print("under the correct instrument. lift>>1 => signal was suppressed by the")
print("naive probe + AvgAcc, and imbalance-aware routing is a genuine new method.")
