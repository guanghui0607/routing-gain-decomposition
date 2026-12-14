#!/usr/bin/env python3
"""Per-dataset length rule vs best-single on the LLMRouterBench performance-oriented
pool (= OpenRouterBench-small: 20 ~7B models incl. Qwen3-8B, 15 datasets, seed42 30%
split). Canonical length rule: MiniLM-tokenizer TOKEN length -> Q=5 quintile bins on
train -> per-bin train-argmax model -> apply to test. Reports per-dataset AvgAcc for
the length rule and best-single, and their macro. Source table for appendix apx:lenperds.
"""
import numpy as np
from pathlib import Path
import sys; sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from pareto_macro import _score_tables, _load_jsonl
from transformers import AutoTokenizer
H=Path(__file__).resolve().parents[1]
tok=AutoTokenizer.from_pretrained('sentence-transformers/all-MiniLM-L6-v2')
base=H/"baselines/OpenRouterBench-small/data/seed42_split0.7"
tr=_load_jsonl(base/"train.jsonl"); te=_load_jsonl(base/"test.jsonl")
models=list(tr[0]['records'].keys())
Ctr=np.nan_to_num(_score_tables(tr,models)[0],nan=0.0)
Cte=np.nan_to_num(_score_tables(te,models)[0],nan=0.0)
_,_,dtr=_score_tables(tr,models); _,_,dte=_score_tables(te,models)
dtr=np.array(dtr); dte=np.array(dte)
def q(r): return str(r.get('query') or r.get('prompt') or '')
tl=lambda rs:np.array([len(tok.encode(q(r),add_special_tokens=False)) for r in rs])
Ltr,Lte=tl(tr),tl(te)
edges=np.quantile(Ltr,np.linspace(0,1,6)); edges[0]=-1; edges[-1]=1e18
b=lambda L:np.clip(np.digitize(L,edges)-1,0,4)
btr,bte=b(Ltr),b(Lte)
lb=[int(np.argmax([Ctr[btr==k,j].mean() for j in range(len(models))])) for k in range(5)]
lp=np.array([lb[bte[i]] for i in range(len(te))])
bs=int(np.argmax(Ctr.mean(0)))
want=[('aime/hybrid','AIME'),('math500/test','MATH500'),('mathbench/test','MathBench'),
 ('mbpp/test','MBPP'),('humaneval/test','HumanEval'),('livecodebench/test','LiveCodeBench'),
 ('korbench/test','KORBench'),('kandk/test','K&K'),('bbh/test','BBH'),('mmlupro/test_1000','MMLU-Pro'),
 ('gpqa/test','GPQA'),('finqa/test','FinQA'),('medqa/test','MedQA'),('emorynlp/test','EmoryNLP'),('meld/test','MELD')]
print(f"per-bin length-selected model: {[models[x] for x in lb]}")
print(f"best-single: {models[bs]}\n")
print(f"{'dataset':13}{'length':>8}{'best-single':>13}{'Δ':>7}{'len-model':>26}")
L=[];B=[]
for k,c in want:
    m=np.where(dte==k)[0]
    la=Cte[m,lp[m]].mean()*100; ba=Cte[m,bs].mean()*100; L.append(la);B.append(ba)
    # which model length used most on this dataset
    from collections import Counter
    mm=models[Counter(lp[m]).most_common(1)[0][0]]
    print(f"{c:13}{la:8.1f}{ba:13.1f}{la-ba:+7.1f}{mm[:25]:>26}")
print(f"\n{'MACRO':13}{np.mean(L):8.1f}{np.mean(B):13.1f}{np.mean(L)-np.mean(B):+7.1f}")
print(f"differs from best-single on {sum(abs(a-b)>=0.05 for a,b in zip(L,B))}/15 datasets")
