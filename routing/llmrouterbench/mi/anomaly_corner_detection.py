#!/usr/bin/env python3
"""Route-as-corner-case-detection: do DEDICATED anomaly/fraud detectors recover
the within-task routing-relevant minority from the query, where supervised
imbalance-aware learners could not (imbalance_within_task.py)?

The routing decision reframed as detection: within a task, the "corner cases"
are queries where the task-default best-single model FAILS but some model
succeeds (the escalate-worthy minority, base rate ~0.17 on LRB). If the query
embedding separated these, a fraud/anomaly detector should flag them above base
rate. We test the actual anomaly-detection toolkit, task-controlled, on LRB:

  - IsolationForest        (unsupervised, trained on the MAJORITY = default-OK)
  - OneClassSVM            (unsupervised novelty detector on the majority)
  - LocalOutlierFactor     (novelty mode)
  - kNN-distance-to-majority (simple density baseline)
plus, as supervised references already known:
  - supervised logistic (the naive probe) and its class_weight='balanced' twin.

Detection metric on the corner-case minority: ROC-AUC, PR-AUC, lift over base
rate, recall@precision>=0.5. If unsupervised detectors also sit near base rate
(lift ~1), corner-case detection from the QUERY fails even with purpose-built
tools -> the plateau is not a "wrong-model-family" artefact; the query simply
does not separate the corner cases. (Answer-side detection is a separate,
working regime -- C3 / ABC / Kalayci.)
"""
import sys, numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import IsolationForest
from sklearn.svm import OneClassSVM
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl

RNG=np.random.RandomState(42)

def recall_at_precision(y,s,pmin=0.5):
    if len(set(y))<2: return float('nan')
    p,r,_=precision_recall_curve(y,s); ok=p[:-1]>=pmin
    return float(r[:-1][ok].max()) if ok.any() else 0.0

def metrics(y,s,base):
    return dict(auc=roc_auc_score(y,s), pr=average_precision_score(y,s),
                lift=average_precision_score(y,s)/max(base,1e-9),
                recP=recall_at_precision(y,s))

trf="baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
tef="baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
bcef="router_data/supervised_pca96_seed42.p_te.npz"
embf="../../routing_artifacts/ec2_minilm_384d.npy"

tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
z=np.load(_HERE/bcef,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
tr_score,_,_=_score_tables(tr,models); te_score=z['te_score']
_,_,tds=_score_tables(te,models); _,_,trds=_score_tables(tr,models)
tds=np.array(tds); trds=np.array(trds)
E=Normalizer('l2').fit_transform(np.load(_HERE/embf).astype(np.float32)); ntr=len(tr)
Etr,Ete=E[:ntr],E[ntr:]
Ctr=np.nan_to_num(tr_score,nan=0.0); Cte=np.nan_to_num(te_score,nan=0.0)

# reduce dim a bit so density/novelty methods behave (384 -> 48), fit on train
pca=PCA(n_components=48,random_state=42).fit(Etr)
Ptr=pca.transform(Etr); Pte=pca.transform(Ete)

print("="*70)
print("ROUTE-AS-CORNER-CASE-DETECTION (LRB, MiniLM-384->PCA48, task-controlled)")
print("corner case = task-default model FAILS on x but some model succeeds")
print("="*70)

DETS=['isoforest','ocsvm','lof','knndist','logistic','logistic_bal']
acc={d:{k:[] for k in ['auc','pr','lift','recP']} for d in DETS}
base_rates=[]
n_tasks=0
for d in sorted(set(trds)):
    mtr=trds==d; mte=tds==d
    if mtr.sum()<60 or mte.sum()<30: continue
    td=int(np.argmax(Ctr[mtr].mean(0)))                     # task-default best-single
    ytr=((Ctr[mtr,td]<0.5)&(Ctr[mtr].max(1)>=0.999)).astype(int)   # corner in train
    yte=((Cte[mte,td]<0.5)&(Cte[mte].max(1)>=0.999)).astype(int)   # corner in test
    if len(set(ytr))<2 or len(set(yte))<2: continue
    base=yte.mean(); base_rates.append(base); n_tasks+=1
    Xtr=Ptr[mtr]; Xte=Pte[mte]
    # standardize per task (fit on train)
    sc=StandardScaler().fit(Xtr); Xtr_s=sc.transform(Xtr); Xte_s=sc.transform(Xte)
    maj=Xtr_s[ytr==0]                                        # majority = default-OK cases

    # --- unsupervised novelty/anomaly detectors: higher score = more anomalous ---
    try:
        iso=IsolationForest(n_estimators=200,random_state=42).fit(maj)
        s=-iso.score_samples(Xte_s); acc['isoforest']=acc['isoforest']
        for k,v in metrics(yte,s,base).items(): acc['isoforest'][k].append(v)
    except Exception: pass
    try:
        oc=OneClassSVM(nu=0.2,gamma='scale').fit(maj)
        s=-oc.score_samples(Xte_s)
        for k,v in metrics(yte,s,base).items(): acc['ocsvm'][k].append(v)
    except Exception: pass
    try:
        lof=LocalOutlierFactor(n_neighbors=min(20,len(maj)-1),novelty=True).fit(maj)
        s=-lof.score_samples(Xte_s)
        for k,v in metrics(yte,s,base).items(): acc['lof'][k].append(v)
    except Exception: pass
    try:
        nn=NearestNeighbors(n_neighbors=min(10,len(maj))).fit(maj)
        s=nn.kneighbors(Xte_s)[0].mean(1)                   # mean dist to majority
        for k,v in metrics(yte,s,base).items(): acc['knndist'][k].append(v)
    except Exception: pass

    # --- supervised references ---
    for tag,mk in [('logistic',{}),('logistic_bal',dict(class_weight='balanced'))]:
        lr=LogisticRegression(C=1,max_iter=500,**mk).fit(Xtr_s,ytr)
        s=lr.predict_proba(Xte_s)[:,1]
        for k,v in metrics(yte,s,base).items(): acc[tag][k].append(v)

print(f"n_tasks={n_tasks}, mean corner-case base rate={np.mean(base_rates):.3f}\n")
hdr=f"  {'detector':<14} {'ROC-AUC':>8} {'PR-AUC':>8} {'lift':>7} {'recall@P>=0.5':>13}"
print(hdr); print('  '+'-'*52)
for d in DETS:
    if not acc[d]['auc']: continue
    print(f"  {d:<14} {np.nanmean(acc[d]['auc']):>8.3f} {np.nanmean(acc[d]['pr']):>8.3f} "
          f"{np.nanmean(acc[d]['lift']):>7.2f} {np.nanmean(acc[d]['recP']):>13.3f}")

print("\nREADING: lift = PR-AUC / base_rate. If unsupervised anomaly/novelty")
print("detectors sit near lift~1 (like the supervised probes), corner-case")
print("detection FROM THE QUERY fails even with purpose-built fraud-detection")
print("tools -> the query does not separate the routing-relevant minority.")
print("The working regime for corner-case detection is ANSWER-side (C3/ABC),")
print("not the pre-generation query.")
