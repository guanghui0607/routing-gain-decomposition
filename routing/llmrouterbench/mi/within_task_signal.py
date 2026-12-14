#!/usr/bin/env python3
"""Is ANY cheap signal informative about the WITHIN-task best model?
Control for task (dataset): within each dataset, can query-embedding (or length)
predict which model is correct, BEYOND the dataset's base rate? If within-task
AUC ~ 0.5, the within-task headroom is information-theoretically unreachable from
the query -> saturation is fundamental, not a method failure. Free."""
import sys, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer
from sklearn.metrics import roc_auc_score
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl
for name,(trf,tef,bcef,embf) in {
 'LRB':("baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz","../../routing_artifacts/ec2_minilm_384d.npy"),
}.items():
    tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
    z=np.load(_HERE/bcef,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    tr_score,_,_=_score_tables(tr,models); te_score=z['te_score']; _,_,tds=_score_tables(te,models)
    _,_,trds=_score_tables(tr,models)
    E=Normalizer('l2').fit_transform(np.load(_HERE/embf).astype(np.float32)); ntr=len(tr)
    Etr,Ete=E[:ntr],E[ntr:]
    C_tr=np.nan_to_num(tr_score,nan=0.0)>=0.999; C_te=np.nan_to_num(te_score,nan=0.0)>=0.999
    vtr=~np.isnan(tr_score); vte=~np.isnan(te_score); trds=np.array(trds); tds=np.array(tds)
    # for each (dataset, model): predict correctness from query embedding, trained WITHIN that dataset
    # report mean within-task AUC vs the marginal (between-task) AUC
    aucs_within=[]; aucs_global=[]
    for m in range(M):
        # global (between+within): train on all train, eval all test
        ok_tr=vtr[:,m]; ok_te=vte[:,m]
        if C_tr[ok_tr,m].min()==C_tr[ok_tr,m].max(): continue
        g=LogisticRegression(C=1,max_iter=500).fit(Etr[ok_tr],C_tr[ok_tr,m].astype(int))
        if len(set(C_te[ok_te,m]))>1: aucs_global.append(roc_auc_score(C_te[ok_te,m].astype(int),g.predict_proba(Ete[ok_te])[:,1]))
        # within-task: train+eval restricted per dataset, pool AUC
        for d in sorted(set(trds)):
            mtr=ok_tr&(trds==d); mte=ok_te&(tds==d)
            if mtr.sum()<40 or mte.sum()<20: continue
            ytr=C_tr[mtr,m].astype(int); yte=C_te[mte,m].astype(int)
            if len(set(ytr))<2 or len(set(yte))<2: continue
            lr=LogisticRegression(C=1,max_iter=500).fit(Etr[mtr],ytr)
            aucs_within.append(roc_auc_score(yte,lr.predict_proba(Ete[mte])[:,1]))
    print(f"== {name}: query-embedding predictiveness of model correctness ==")
    print(f"  GLOBAL (between+within) mean AUC : {np.mean(aucs_global):.3f}  (n={len(aucs_global)})")
    print(f"  WITHIN-task (task-controlled) AUC: {np.mean(aucs_within):.3f}  (n={len(aucs_within)}, median {np.median(aucs_within):.3f})")
    print(f"  --> if within-task ~0.5, the 79-96%% within-task headroom is UNREACHABLE from the query.")
