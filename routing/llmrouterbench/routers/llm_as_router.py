#!/usr/bin/env python3
"""LLM-as-router (reviewer W5a/Q2): does prompting a frontier LLM to pick the
best pool model for a query break the within-task recoverability plateau?

This is the one untested decoder class: a frontier LLM reading the RAW query
(no embedding bottleneck, arbitrary reasoning) and choosing among pool members.
If it recovers within-task signal the plateau is a decoder artefact; if it
matches the task policy (like every other decoder), the plateau extends to the
strongest available query reader.

Design (task-controlled, deployable-information only):
  - LRB test split, task-stratified subsample (default 60/task x 9 tasks=540).
  - The router LLM (Bedrock claude-sonnet-4-6) gets: the query text, the list
    of 13 pool models WITH their per-task TRAIN mean accuracy and cost (the
    same information the task policy uses), and must pick ONE model for THIS
    query. Task identity is given (we are testing WITHIN-task re-ranking; the
    between-task part is already conceded to be recoverable).
  - Baselines on the same subsample: task policy (train-best per task),
    per-query oracle, best-single.
  - Metric: mean test score of the selected models (flat, plus macro over
    tasks). Success for the plateau claim = LLM ~= task policy << oracle.
Cost: 540 calls x ~600 tok ~= a few dollars.

2026-07-17: migrated the model-call path from invoke_model + CHOICE-regex
parsing to Bedrock converse with FORCED tool-use structured output (user
directive: converse API everywhere, structured output over regex). The enum
schema over the roster makes off-roster answers impossible and toolChoice
forces the call, so 'no_parse' is structurally eliminated (the key is kept,
counting 0, for comparability with the published run).
llm_as_router_tooluse_patch.py is retained for provenance of the published
App-AA numbers (it repaired the 32 no_parse cases of the invoke_model run)
but is superseded by this script for all future runs.
"""
import sys, time, argparse
import numpy as np
from pathlib import Path
H=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(H))
from pareto_macro import _score_tables,_load_jsonl
import boto3

ap=argparse.ArgumentParser()
ap.add_argument('--per-task',type=int,default=60)
ap.add_argument('--model',default='us.anthropic.claude-sonnet-4-6')
ap.add_argument('--region',default='us-east-1')
ap.add_argument('--out',default='results/llm_as_router_results.txt')
a=ap.parse_args()

tr=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te=_load_jsonl(H/"baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z=np.load(H/"router_data/supervised_pca96_seed42.p_te.npz",allow_pickle=True)
models=[str(m) for m in z['models']]; M=len(models)
C=np.nan_to_num(z['te_score'],nan=0.0)
cost=np.nan_to_num(z['cost_by_m'],nan=0.0)
_,_,ds=_score_tables(te,models); ds=np.array(ds)
strn,_,dtr=_score_tables(tr,models); Ctr=np.nan_to_num(strn,nan=0.0); dtr=np.array(dtr)
uds=sorted(set(ds))

rng=np.random.RandomState(42)
idxs=[]
for d in uds:
    cand=np.where(ds==d)[0]
    take=min(a.per_task,len(cand))
    idxs+=list(rng.choice(cand,take,replace=False))
idxs=np.array(sorted(idxs))
print(f"subsample: {len(idxs)} queries over {len(uds)} tasks")

# per-task train stats given to the LLM (same info the task policy has)
task_stats={d:[(models[j], float(Ctr[dtr==d,j].mean()), float(cost[j])) for j in range(M)] for d in uds}
task_pol={d:int(np.argmax([Ctr[dtr==d,j].mean() for j in range(M)])) for d in uds}

br=boto3.client('bedrock-runtime',region_name=a.region)
name2idx={m:j for j,m in enumerate(models)}
_anomaly_dumped=0

# converse tool config: single forced tool with an enum schema over the roster
# — the model can ONLY answer with an exact roster name; no text parsing.
TOOL={"tools":[{"toolSpec":{"name":"route",
        "description":"Select the model most likely to answer this query correctly.",
        "inputSchema":{"json":{"type":"object",
            "properties":{"model":{"type":"string","enum":models}},
            "required":["model"]}}}}],
      "toolChoice":{"tool":{"name":"route"}}}

def extract_pick(resp):
    """Pure extraction from a converse response with forced tool-use.
    Returns (model_name_or_None, stop_reason). No text parsing at all —
    the pick is read from the toolUse input block of the 'route' tool."""
    stop=resp.get('stopReason')
    for b in resp.get('output',{}).get('message',{}).get('content',[]):
        tu=b.get('toolUse')
        if tu and tu.get('name')=='route':
            return tu.get('input',{}).get('model'),stop
    return None,stop

def ask(query,task):
    """Returns (pick_index_or_None, reason). Reasons: 'ok', 'no_parse',
    'context_overflow', 'truncated', 'error'. The FULL query is sent (no
    slicing — no-silent-truncation rule); context errors are caught, counted
    and skipped, never worked around by slicing. With forced toolChoice the
    stop reason should be 'tool_use'; anything else is recorded as an anomaly
    reason ('truncated' for max_tokens, 'error' otherwise) — never silently
    substituted. 'no_parse' is structurally impossible under the enum schema
    and kept only for comparability (should count 0)."""
    stats="\n".join(f"- {m}: train_acc_on_this_task={s:.3f}, cost_per_query=${c:.5f}"
                    for m,s,c in sorted(task_stats[task],key=lambda x:-x[1]))
    prompt=(f"You are a routing system. For the following query (from task '{task}'), "
            f"pick the SINGLE model most likely to answer THIS SPECIFIC query correctly. "
            f"You may use any reasoning about the query's content, difficulty, topic, or style. "
            f"Candidate models with their average training accuracy on this task:\n{stats}\n\n"
            f"QUERY:\n{query}")
    global _anomaly_dumped
    for attempt in range(4):
        try:
            resp=br.converse(modelId=a.model,
                             messages=[{"role":"user","content":[{"text":prompt}]}],
                             toolConfig=TOOL,
                             inferenceConfig={"maxTokens":2048})
            pick,stop=extract_pick(resp)
            if pick is not None and stop=='tool_use':
                if pick in name2idx: return name2idx[pick],'ok'
                # enum schema should make this impossible; record, never guess
                if _anomaly_dumped<5:
                    _anomaly_dumped+=1
                    print(f"  NO_PARSE anomaly (off-roster despite enum): {pick!r}",flush=True)
                return None,'no_parse'
            # forced toolChoice should always stop with 'tool_use'; anything
            # else is an anomaly — record it, never substitute silently
            if _anomaly_dumped<5:
                _anomaly_dumped+=1
                print(f"  STOP anomaly: stopReason={stop!r} pick={pick!r}",flush=True)
            if stop=='max_tokens': return None,'truncated'
            return None,'error'
        except Exception as e:
            s=str(e)
            if 'Throttl' in s or 'throttl' in s or 'TooMany' in s:
                time.sleep(3*(attempt+1)); continue
            # model context overflow: record and skip — NEVER slice the query
            if ('context' in s.lower() and ('length' in s.lower() or 'window' in s.lower() or 'too long' in s.lower())) \
               or 'ValidationException' in s and 'token' in s.lower():
                return None,'context_overflow'
            print('ERR',e); time.sleep(2)
    return None,'error'

raw_picks=np.full(len(idxs),-1)          # LLM's own pick; -1 = None (no valid pick)
picks=np.full(len(idxs),-1)              # substituted: task-policy fallback where raw is -1
reasons={'ok':0,'no_parse':0,'context_overflow':0,'truncated':0,'error':0}
t0=time.time()
for k,i in enumerate(idxs):
    q=te[i].get('query') or te[i].get('prompt') or te[i].get('question') or ''
    p,reason=ask(str(q),ds[i])
    reasons[reason]=reasons.get(reason,0)+1
    raw_picks[k]=p if p is not None else -1
    picks[k]=p if p is not None else task_pol[ds[i]]   # fallback: task policy
    if (k+1)%50==0: print(f"  {k+1}/{len(idxs)}  ({time.time()-t0:.0f}s)  reasons={reasons}",flush=True)

sub_ds=ds[idxs]
def flatmac(sel):
    v=C[idxs,sel]
    flat=v.mean()*100
    mac=np.mean([v[sub_ds==d].mean() for d in sorted(set(sub_ds))])*100
    return flat,mac

llm_f,llm_m=flatmac(picks)
tp=np.array([task_pol[d] for d in sub_ds]); tp_f,tp_m=flatmac(tp)
orc_f=C[idxs].max(1).mean()*100
orc_m=np.mean([C[idxs][sub_ds==d].max(1).mean() for d in sorted(set(sub_ds))])*100
bs=int(np.argmax([np.mean([C[idxs][sub_ds==d,j].mean() for d in sorted(set(sub_ds))]) for j in range(M)]))
bs_f,bs_m=flatmac(np.full(len(idxs),bs))
agree=(picks==tp).mean()

out=[]
out.append(f"===== LLM-as-router (model={a.model}, n={len(idxs)}, {len(uds)} tasks) =====")
out.append(f"  {'policy':<22}{'flat':>7}{'macro':>8}")
out.append(f"  {'best-single':<22}{bs_f:7.1f}{bs_m:8.1f}")
out.append(f"  {'task policy (train)':<22}{tp_f:7.1f}{tp_m:8.1f}")
out.append(f"  {'LLM router':<22}{llm_f:7.1f}{llm_m:8.1f}")
out.append(f"  {'oracle (per-query)':<22}{orc_f:7.1f}{orc_m:8.1f}")
out.append(f"  LLM agrees with task policy on {agree*100:.0f}% of queries")
out.append(f"  within-task recovery: (LLM - taskpol)/(oracle - taskpol) macro = "
           f"{(llm_m-tp_m)/(orc_m-tp_m)*100:+.0f}%")
out.append(f"  non-pick reasons: {reasons} (raw pick = -1 on "
           f"{int((raw_picks<0).sum())}/{len(idxs)} queries; substituted with task policy)")
print("\n".join(out))
with open(H/a.out,'w') as f: f.write("\n".join(out)+"\n")
# save BOTH: row0=test indices, row1=raw LLM picks (-1 = no valid pick),
# row2=substituted picks (task-policy fallback applied)
np.save(H/'results/llm_as_router_picks.npy',np.stack([idxs,raw_picks,picks]))
print("saved:",a.out)
