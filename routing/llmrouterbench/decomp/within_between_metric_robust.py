#!/usr/bin/env python3
"""W1 robustness: does the within/between headroom decomposition survive a
NON-macro aggregation? Recomputes BS / oracle-between / oracle-within under
MACRO and MICRO, using the SAME protocol as the paper's tab:decomp:
fractional scores, TRAIN-selected BS/TASK (no test-peek), per-query-max ORC.
If the within-task share stays dominant under micro, the C1/C2 claim is not a
macro-averaging artefact.
"""
import sys, numpy as np
from pathlib import Path
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl

for name,(trf,tef) in {
 'LRB':("baselines/AvengersPro/data/seed42_split0.7/train.jsonl","baselines/AvengersPro/data/seed42_split0.7/test.jsonl"),
 'RB':("baselines/RouterBench/data/seed42_split0.7/train.jsonl","baselines/RouterBench/data/seed42_split0.7/test.jsonl"),
}.items():
    tr=_load_jsonl(_HERE/trf); te=_load_jsonl(_HERE/tef)
    models=sorted({m for r in tr+te for m in r['records']}); M=len(models)
    str_,_,dtr=_score_tables(tr,models); ste,_,dte=_score_tables(te,models)
    dtr=np.array(dtr); dte=np.array(dte)
    Ctr=np.nan_to_num(str_,nan=0.0); Cte=np.nan_to_num(ste,nan=0.0)  # fractional, not binarized
    uds=sorted(set(dte))

    def mk(agg):
        if agg=='MACRO':
            f =lambda v: np.mean([v[dte==d].mean() for d in uds])*100
            ft=lambda v: np.mean([v[dtr==d].mean() for d in sorted(set(dtr))])*100
        else:
            f=lambda v: v.mean()*100; ft=f
        return f,ft

    print(f"\n== {name} headroom decomposition: MACRO vs MICRO (train-selected) ==")
    print(f"  {'':22}{'best-single':>12}{'orc-between':>12}{'orc-within':>12}{'within-share':>14}")
    for lab in ['MACRO','MICRO']:
        f,ft=mk(lab)
        bj=int(np.argmax([ft(Ctr[:,j]) for j in range(M)])); bs=f(Cte[:,bj])
        tk=np.zeros(len(te))
        for d in uds:
            mtr=dtr==d; mte=dte==d
            if mtr.sum()==0: continue
            bjd=int(np.argmax([Ctr[mtr,j].mean() for j in range(M)])); tk[mte]=Cte[mte,bjd]
        ob=f(tk); ow=f(Cte.max(1)); tot=ow-bs; wt=ow-ob
        share=wt/tot*100 if tot!=0 else float('nan')
        print(f"  {lab:22}{bs:>12.1f}{ob:>12.1f}{ow:>12.1f}{share:>13.0f}%")
