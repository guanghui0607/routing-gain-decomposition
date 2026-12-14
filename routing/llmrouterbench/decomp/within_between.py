#!/usr/bin/env python3
# DEPRECATED — DO NOT USE FOR PAPER NUMBERS.
# This early version BINARIZES scores and uses a test-peek oracle, giving
# LRB 64.0/68.3/79%. The paper's tab:decomp uses FRACTIONAL scores and a
# train-selected (no-peek) oracle -> 65.1/66.3/84.7, within-share 94%.
# Canonical script for the decomposition: within_between_metric_robust.py
# (MACRO row). Kept only for provenance. See reproduce/REPRODUCE.md.
"""THE decomposition: split oracle routing headroom into BETWEEN-task vs
WITHIN-task. If headroom is mostly within-task AND no query-method reaches it
while between-task is trivially captured, that's the mechanistic explanation of
saturation. Free (uses existing correctness tables).

Definitions (no budget, pure accuracy ceiling, macro = mean per-dataset acc):
  best_single   : single fixed model, best macro            (no routing at all)
  oracle_between: best FIXED model PER DATASET (uses task id, NO per-query info)
  oracle_within : per-QUERY best model                      (full ceiling)
  supervised    : argmax of supervised head p_te (per-query, query-only)
  cluster       : argmax cluster prior (per-query via cluster=~task)
Gaps: (oracle_between - best_single) = value of knowing the TASK
      (oracle_within - oracle_between) = value of per-query WITHIN-task routing
If supervised/cluster ~ oracle_between << oracle_within: headroom is within-task,
unreached by any query method -> saturation is an information property.
"""
import sys, numpy as np
from pathlib import Path
_HERE=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(_HERE))
from pareto_macro import _score_tables,_load_jsonl
for name,(tef,bcef) in {
 'LRB':("baselines/AvengersPro/data/seed42_split0.7/test.jsonl","router_data/supervised_pca96_seed42.p_te.npz"),
 'RB':("baselines/RouterBench/data/seed42_split0.7/test.jsonl","router_data/routerbench/supervised_seed42.p_te.npz"),
}.items():
    te=_load_jsonl(_HERE/tef)
    z=np.load(_HERE/bcef,allow_pickle=True); models=[str(m) for m in z['models']]; M=len(models)
    p=z['p_te'].astype(float); te_score=z['te_score']
    _,_,ds=_score_tables(te,models); ds=np.array(ds)
    C=np.nan_to_num(te_score,nan=0.0)>=0.999; valid=~np.isnan(te_score); N=len(te)
    uds=sorted(set(ds))
    def macro(corr):
        return np.mean([corr[ds==d].mean() for d in uds])*100
    # best single fixed model (by macro)
    singles=[macro(C[:,j].astype(float)) for j in range(M)]
    best_single=max(singles)
    # oracle_between: best fixed model per dataset
    btw=np.zeros(N)
    for d in uds:
        m=ds==d; accs=[C[m,j].mean() for j in range(M)]; bj=int(np.argmax(accs)); btw[m]=C[m,bj]
    oracle_between=macro(btw)
    # oracle_within: per-query any-correct (best model per query)
    within=C.any(1).astype(float); oracle_within=macro(within)
    # supervised head argmax (query-only per-query)
    sup=C[np.arange(N), np.where(valid,p,-np.inf).argmax(1)].astype(float); sup_macro=macro(sup)
    print(f"\n== {name} routing ceiling decomposition (pure accuracy, no budget) ==")
    print(f"  best single fixed model       : {best_single:6.2f}")
    print(f"  oracle BETWEEN-task (per-dataset best fixed) : {oracle_between:6.2f}   (+{oracle_between-best_single:.2f} = value of TASK id)")
    print(f"  supervised head (query-only)  : {sup_macro:6.2f}")
    print(f"  oracle WITHIN-task (per-query best)          : {oracle_within:6.2f}   (+{oracle_within-oracle_between:.2f} = value of PER-QUERY routing)")
    print(f"  --> headroom above best-single: {oracle_within-best_single:.1f}pp total")
    print(f"      of which BETWEEN-task: {oracle_between-best_single:.1f}pp ({(oracle_between-best_single)/(oracle_within-best_single)*100:.0f}%)  WITHIN-task: {oracle_within-oracle_between:.1f}pp ({(oracle_within-oracle_between)/(oracle_within-best_single)*100:.0f}%)")
    print(f"      supervised head captures: {sup_macro-best_single:.1f}pp; reaches {(sup_macro-best_single)/(oracle_within-best_single)*100:.0f}% of total ceiling")
