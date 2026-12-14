#!/usr/bin/env python3
"""Bad-case analysis: WHERE does the within-task classifier fail, and WHAT
observable would have caught the cases it misses? The answer points at the
correct direction (or confirms there is none from the query).

Setup (LRB, load-bearing pool, task-controlled): the routing-relevant minority
is ESCALATION -- within a task, x where the task-default best-single model FAILS
but some model succeeds (base rate ~0.17). The naive query-embedding classifier
recovers little of it (recall@P>=0.5 ~0.13). We now ask, for these corner cases,
which candidate signal separates them:

  (Q)  query embedding                       -- the pre-generation channel (blind)
  (L)  query length                          -- the coarse proxy
  (NN) nearest-neighbour train-label vote    -- is it locally clustered?
  (X1) observe ONE cheap model's correctness -- 1 cheap generation (cascade/CF)
  (X2) observe TWO cheapest models           -- 2 cheap generations
  (ALLB) full correctness profile of the OTHER models (oracle-ish upper bound)

We report, per channel, how well escalation is predicted (ROC-AUC, PR-AUC lift,
recall@P>=0.5), task-controlled. The channel that jumps is the correct
direction. If only the OBSERVED-OUTCOME channels (X1/X2/ALLB) jump while Q/L/NN
stay ~chance, the correct direction is 'spend a cheap observation and exploit
cross-model correctness structure', NOT a better query encoder -- and that is
the answer-side regime (cascade/ABC/Kalayci), quantified here as an information
gap rather than asserted.
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl

def recall_at_precision(y,s,pmin=0.5):
    if len(set(y))<2: return float('nan')
    p,r,_=precision_recall_curve(y,s); ok=p[:-1]>=pmin
    return float(r[:-1][ok].max()) if ok.any() else 0.0
def M(y,s,base):
    return dict(auc=roc_auc_score(y,s), lift=average_precision_score(y,s)/max(base,1e-9),
                recP=recall_at_precision(y,s))

trf="baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
tef="baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
bcef="router_data/supervised_pca96_seed42.p_te.npz"
embf="../../routing_artifacts/ec2_minilm_384d.npy"

tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
z=np.load(_HERE/bcef,allow_pickle=True); models=[str(m) for m in z['models']]; Mn=len(models)
tr_score,_,_=_score_tables(tr,models); te_score=z['te_score']
_,_,tds=_score_tables(te,models); _,_,trds=_score_tables(tr,models)
tds=np.array(tds); trds=np.array(trds)
cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
E=Normalizer('l2').fit_transform(np.load(_HERE/embf).astype(np.float32)); ntr=len(tr)
Etr,Ete=E[:ntr],E[ntr:]
Ctr=np.nan_to_num(tr_score,nan=0.0); Cte=np.nan_to_num(te_score,nan=0.0)
def qlen(r):
    q=r.get('query') or r.get('prompt') or r.get('question') or ''; return len(str(q))
Ltr=np.array([qlen(r) for r in tr]); Lte=np.array([qlen(r) for r in te])
order=np.argsort(cost)                     # cheap -> expensive
cheap1=order[0]; cheap2=order[:2]

print("="*72)
print("BAD-CASE DIRECTION ANALYSIS (LRB, task-controlled): which signal separates")
print("the ESCALATION corner cases (default fails, some model wins)?")
print("="*72)

CH=['Q_embed','L_length','NN_vote','X1_cheap1','X2_cheap2','ALLB_others']
acc={c:{k:[] for k in ['auc','lift','recP']} for c in CH}
brs=[]; ntask=0
# also: overlap diagnostic -- of corner cases, how many are 'caught' (score in top-k) by each channel
for d in sorted(set(trds)):
    mtr=trds==d; mte=tds==d
    if mtr.sum()<60 or mte.sum()<30: continue
    td=int(np.argmax(Ctr[mtr].mean(0)))
    ytr=((Ctr[mtr,td]<0.5)&(Ctr[mtr].max(1)>=0.999)).astype(int)
    yte=((Cte[mte,td]<0.5)&(Cte[mte].max(1)>=0.999)).astype(int)
    if len(set(ytr))<2 or len(set(yte))<2: continue
    base=yte.mean(); brs.append(base); ntask+=1
    Xtr=Etr[mtr]; Xte=Ete[mte]
    sc=StandardScaler().fit(Xtr); Xtr_s=sc.transform(Xtr); Xte_s=sc.transform(Xte)

    # Q: query embedding
    lr=LogisticRegression(C=1,max_iter=500,class_weight='balanced').fit(Xtr_s,ytr)
    for k,v in M(yte,lr.predict_proba(Xte_s)[:,1],base).items(): acc['Q_embed'][k].append(v)
    # L: length (1-d)
    lr=LogisticRegression(C=1,max_iter=500,class_weight='balanced').fit(Ltr[mtr][:,None],ytr)
    for k,v in M(yte,lr.predict_proba(Lte[mte][:,None])[:,1],base).items(): acc['L_length'][k].append(v)
    # NN: nearest-neighbour train escalation-label vote in embedding space
    nn=NearestNeighbors(n_neighbors=min(15,mtr.sum())).fit(Xtr_s)
    idx=nn.kneighbors(Xte_s)[1]; s=ytr[idx].mean(1)
    for k,v in M(yte,s,base).items(): acc['NN_vote'][k].append(v)
    # X1: observe cheapest model's correctness on x (1 cheap generation)
    #   escalation is DEFINED partly by default failing; cheap1 may or may not == td.
    #   signal = is cheap1 wrong on x? (a cheap observed outcome)
    s=(Cte[mte,cheap1]<0.5).astype(float)
    for k,v in M(yte,s,base).items(): acc['X1_cheap1'][k].append(v)
    # X2: observe two cheapest -> fraction wrong
    s=(Cte[mte][:,cheap2]<0.5).mean(1)
    for k,v in M(yte,s,base).items(): acc['X2_cheap2'][k].append(v)
    # ALLB: observe ALL non-default models' correctness -> max over others (near-oracle)
    others=[j for j in range(Mn) if j!=td]
    s=(Cte[mte][:,others]>=0.999).max(1).astype(float)   # some other model right
    for k,v in M(yte,s,base).items(): acc['ALLB_others'][k].append(v)

print(f"n_tasks={ntask}, mean escalation base rate={np.mean(brs):.3f}\n")
print(f"  {'channel':<13} {'ROC-AUC':>8} {'PR-lift':>8} {'recall@P>=0.5':>13}   what it is")
print('  '+'-'*70)
desc={'Q_embed':'query embedding (pre-gen, blind)','L_length':'query length',
      'NN_vote':'kNN train-label vote (locality)','X1_cheap1':'observe 1 cheap model outcome',
      'X2_cheap2':'observe 2 cheap model outcomes','ALLB_others':'observe all others (near-oracle)'}
for c in CH:
    if not acc[c]['auc']: continue
    print(f"  {c:<13} {np.nanmean(acc[c]['auc']):>8.3f} {np.nanmean(acc[c]['lift']):>8.2f} "
          f"{np.nanmean(acc[c]['recP']):>13.3f}   {desc[c]}")

print("\nREADING: pre-generation channels (Q, L, NN) vs observed-outcome channels")
print("(X1, X2, ALLB). If Q/L/NN ~ chance (AUC~0.5, lift~1) but X1/X2 jump, the")
print("correct direction is 'spend one cheap observed outcome + exploit cross-model")
print("correctness structure' (cascade/CF/answer-side), NOT a better query encoder.")
print("ALLB is the near-oracle ceiling (definitionally high).")
