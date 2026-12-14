#!/usr/bin/env python3
"""Per-group (per-dataset) accuracy dispersion under the recommended per-task
cost-tier policy vs the best single model (reviewer round 4: all three
reviewers asked for a fairness audit, since routing whole task types to cheap
tiers has a disparate-impact reading that per-query routing does not).

Protocol: LRB, lambda=0, train-selected per-task argmax (the deployable
policy the paper recommends), evaluated on the seed-42 test split. Reports
macro, cross-task std, worst-task accuracy, max-min spread, and how many
task groups the policy makes WORSE than best-single.
"""
import sys, numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl

tr=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z=np.load(H/"router_data/supervised_pca96_seed42.p_te.npz",allow_pickle=True)
models=[str(m) for m in z['models']]
C=np.nan_to_num(z['te_score'],nan=0.0)
strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0); dtr=np.array(dtr)
_,_,ds=_score_tables(te,models); ds=np.array(ds)
uds=sorted(set(ds)); M=C.shape[1]

bs=int(np.argmax([np.mean([C[ds==d,j].mean() for d in uds]) for j in range(M)]))
pol={d:int(np.argmax(Ctr[dtr==d].mean(0))) for d in uds}
per_bs=np.array([C[ds==d,bs].mean()*100 for d in uds])
per_tp=np.array([C[ds==d,pol[d]].mean()*100 for d in uds])

print(f"best single model: {models[bs]}")
print("per-dataset AvgAcc (%): best-single -> per-task policy")
for d,a,b in zip(uds,per_bs,per_tp):
    print(f"  {d:16} {a:6.1f} -> {b:6.1f}  ({b-a:+.1f})")
print(f"\nmacro            : {per_bs.mean():.1f} -> {per_tp.mean():.1f}")
print(f"std across tasks : {per_bs.std(ddof=1):.1f} -> {per_tp.std(ddof=1):.1f}")
print(f"worst task       : {per_bs.min():.1f} -> {per_tp.min():.1f}")
print(f"max-min spread   : {per_bs.max()-per_bs.min():.1f} -> {per_tp.max()-per_tp.min():.1f}")
print(f"groups made worse: {(per_tp<per_bs-1e-9).sum()}/{len(uds)}"
      f"  (largest single-group loss {min(per_tp-per_bs):+.1f}pp)")
