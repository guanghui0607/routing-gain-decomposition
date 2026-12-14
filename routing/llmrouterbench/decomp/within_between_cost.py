#!/usr/bin/env python3
"""Cost-AWARE within/between headroom decomposition, using the SAME
train-selected (deployable, no test-peek) estimator as the paper's tab:decomp,
so the lambda=0 column matches that table (LRB 94%, RB >100%). Utility
u_m(x)=correct_m(x) - lambda*cost_m(x)/median. BS and TASK are chosen on the
TRAIN split and evaluated on TEST; ORC is per-query max on TEST.
"""
import sys, numpy as np
from pathlib import Path
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl

SPLITS={
 'LRB':("baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
        "baselines/AvengersPro/data/seed42_split0.7/test.jsonl"),
 'RB':("baselines/RouterBench/data/seed42_split0.7/train.jsonl",
       "baselines/RouterBench/data/seed42_split0.7/test.jsonl"),
}
for name,(trf,tef) in SPLITS.items():
    tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
    models=sorted({m for r in tr+te for m in r['records']})
    str_,ctr,dtr=_score_tables(tr,models); ste,cte,dte=_score_tables(te,models)
    dtr=np.array(dtr); dte=np.array(dte)
    Ctr=np.nan_to_num(str_,nan=0.0); Cte=np.nan_to_num(ste,nan=0.0)
    COSTtr=np.nan_to_num(ctr,nan=np.nanmax(ctr)); COSTte=np.nan_to_num(cte,nan=np.nanmax(cte))
    uds=sorted(set(dte)); M=len(models)
    def macro(v,ds): return np.mean([v[ds==d].mean() for d in uds])*100
    cscale=np.median(COSTte[COSTte>0]) if (COSTte>0).any() else 1.0
    print(f"\n==== {name} (N_te={len(te)}, M={M}, train-selected) ====")
    print(f"  {'lambda':>7} {'BS':>7} {'TASK':>7} {'ORC':>7} {'within%':>8}")
    for lam in [0.0,0.1,0.25,0.5,1.0,2.0]:
        Utr=Ctr-lam*(COSTtr/cscale); Ute=Cte-lam*(COSTte/cscale)
        # BS: best fixed model chosen on TRAIN, evaluated on TEST
        bj=int(np.argmax([macro(Utr[:,j],dtr) for j in range(M)])); bs=macro(Ute[:,bj],dte)
        # TASK: per-dataset best fixed model chosen on TRAIN, evaluated on TEST
        tk=np.zeros(len(te))
        for d in uds:
            mtr=dtr==d; mte=dte==d
            if mtr.sum()==0: continue
            bjd=int(np.argmax([Utr[mtr,j].mean() for j in range(M)])); tk[mte]=Ute[mte,bjd]
        task=macro(tk,dte)
        # ORC: per-query best on TEST
        orc=macro(Ute[np.arange(len(te)),Ute.argmax(1)],dte)
        tot=orc-bs; share=(orc-task)/tot*100 if abs(tot)>1e-9 else float('nan')
        print(f"  {lam:>7.2f} {bs:>7.2f} {task:>7.2f} {orc:>7.2f} {share:>7.0f}%")
