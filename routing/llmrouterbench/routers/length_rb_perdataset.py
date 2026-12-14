#!/usr/bin/env python3
"""Per-dataset (grouped) length rule vs best-single & oracle on RouterBench.
RB has 67 datasets (57 MMLU subjects); we report the 10 non-MMLU datasets
individually plus MMLU as a 57-subject macro group. Canonical length rule:
MiniLM token-length Q=5 quintile bins, per-bin train-argmax. gpt-4-1106 wins
every bin (margin 10-15pp), so length == best-single exactly here -- the
genuine single-model-dominated degeneracy. Source table for apx:lenperds-rb.
"""
import numpy as np
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pareto_macro import _score_tables, _load_jsonl
from transformers import AutoTokenizer
H=Path(__file__).resolve().parents[1]
tok=AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
tr=_load_jsonl(H/"baselines/RouterBench/data/seed42_split0.7/train.jsonl")
te=_load_jsonl(H/"baselines/RouterBench/data/seed42_split0.7/test.jsonl")
z=np.load(H/"router_data/routerbench/supervised_seed42.p_te.npz",allow_pickle=True)
models=[str(m) for m in z['models']]
Ctr=np.nan_to_num(_score_tables(tr,models)[0],nan=0.0); Cte=np.nan_to_num(z['te_score'],nan=0.0)
_,_,dtr=_score_tables(tr,models); _,_,dte=_score_tables(te,models)
dtr=np.array(dtr); dte=np.array(dte)
def q(r): return str(r.get('query') or r.get('prompt') or r.get('question') or '')
tl=lambda rs:np.array([len(tok.encode(q(r),add_special_tokens=False)) for r in rs])
Ltr,Lte=tl(tr),tl(te)
edges=np.quantile(Ltr,np.linspace(0,1,6)); edges[0]=-1; edges[-1]=1e18
b=lambda L:np.clip(np.digitize(L,edges)-1,0,4); btr,bte=b(Ltr),b(Lte)
lb=[int(np.argmax([Ctr[btr==k,j].mean() for j in range(len(models))])) for k in range(5)]
lp=np.array([lb[bte[i]] for i in range(len(te))]); bs=int(np.argmax(Ctr.mean(0)))
print(f"per-bin length model: {[models[x] for x in lb]}")
print(f"best-single: {models[bs]}\n")
uds=sorted(set(dte)); mmlu=[d for d in uds if d.startswith('mmlu')]; non=[d for d in uds if not d.startswith('mmlu')]
def a(sel,d): m=np.where(dte==d)[0]; return Cte[m,sel[m]].mean()*100
def orc(d): m=dte==d; return Cte[m].max(1).mean()*100
rows=[(d,a(lp,d),a(np.full(len(te),bs),d),orc(d)) for d in non]
rows.append(('MMLU (57-subj macro)',
   np.mean([a(lp,d) for d in mmlu]), np.mean([a(np.full(len(te),bs),d) for d in mmlu]), np.mean([orc(d) for d in mmlu])))
print(f"{'dataset':26}{'length':>7}{'best-single':>13}{'oracle':>8}{'Δ':>6}")
for d,L,B,O in rows: print(f"{d:26}{L:7.1f}{B:13.1f}{O:8.1f}{L-B:+6.1f}")
La=np.mean([a(lp,d) for d in uds]); Ba=np.mean([a(np.full(len(te),bs),d) for d in uds]); Oa=np.mean([orc(d) for d in uds])
print(f"\n{'MACRO (all 67)':26}{La:7.1f}{Ba:13.1f}{Oa:8.1f}{La-Ba:+6.1f}")
print(f"length == best-single on all 67 datasets: {all(abs(a(lp,d)-a(np.full(len(te),bs),d))<0.05 for d in uds)}")
