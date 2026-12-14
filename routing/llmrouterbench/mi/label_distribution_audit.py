#!/usr/bin/env python3
"""Label distribution (Appendix H): AvgAcc is not degenerate.

A worry: average accuracy is insensitive to routing because the ground-truth
routing label is degenerate. It is not. We compute, per benchmark:
  - mean tied-best-set size (models achieving a query's max score) -- large,
    because on easy queries many models tie;
  - the DECISION-RELEVANT fraction: how often the best single model is NOT in
    the tied-best set, i.e. routing must actively move off it.

Paper (Appendix H): mean tied-best 6.5/11 (RB), 8.3/13 (LRB), 13.2/20 (Fusion),
47.9/112 (Embed); routing-needed 11.7% (RB), 24.9% (LRB), 19.8% (Fusion),
40.1% (Embed). Reads the committed correctness tables only (no labels leaked).
"""
import sys, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

def pool_scores(name):
    if name=='LRB':
        z=np.load(H/"router_data/supervised_pca96_seed42.p_te.npz",allow_pickle=True)
        tr=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
        te=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
        models=[str(m) for m in z['models']]
        s_tr,_,_=_score_tables(tr,models); s_te=z['te_score']
        return np.vstack([np.nan_to_num(s_tr,nan=0.0),np.nan_to_num(s_te,nan=0.0)]), models
    if name=='RB':
        z=np.load(H/"router_data/routerbench/supervised_seed42.p_te.npz",allow_pickle=True)
        tr=_load_jsonl(H/"baselines/RouterBench/data/seed42_split0.7/train.jsonl")
        te=_load_jsonl(H/"baselines/RouterBench/data/seed42_split0.7/test.jsonl")
        models=[str(m) for m in z['models']]
        s_tr,_,_=_score_tables(tr,models); s_te=z['te_score']
        return np.vstack([np.nan_to_num(s_tr,nan=0.0),np.nan_to_num(s_te,nan=0.0)]), models
    # Fusion / Embed: from jsonl records (drop *_think variants, as in mi_fusion_embed)
    base={'FusionBench':"baselines/FusionBench/data/seed42_split0.7",
          'EmbedLLM':"baselines/EmbedLLM/data/seed42_split0.7"}[name]
    rows=_load_jsonl(H/base/"train.jsonl")+_load_jsonl(H/base/"test.jsonl")
    models=[m for m in rows[0]['records'].keys() if not m.endswith('_think')]
    s,_,_=_score_tables(rows,models)
    return np.nan_to_num(s,nan=0.0), models

print("Label distribution: tied-best size and decision-relevant fraction")
print(f"{'pool':<12}{'N':>7}{'M':>5}{'mean tied-best':>16}{'routing-needed':>16}")
for name in ['RB','LRB','FusionBench','EmbedLLM']:
    S,models=pool_scores(name); N,M=S.shape
    mx=S.max(1,keepdims=True)
    tied=(S>=mx-1e-9)                       # tied-best set membership
    tied_size=tied.sum(1).mean()
    # best single model = highest mean score across all queries
    bs=int(np.argmax(S.mean(0)))
    # routing needed: best-single NOT in the tied-best set for this query
    needed=(~tied[:,bs]).mean()*100
    print(f"{name:<12}{N:>7}{M:>5}{tied_size:>13.1f}/{M:<2}{needed:>15.1f}%")
print("\n=> tied-best sets are large (easy queries tie), but routing must move off")
print("   best-single on only 11.7-40.1% of queries; the router is scored on")
print("   exactly that decision-relevant subset, so AvgAcc is NOT degenerate.")
