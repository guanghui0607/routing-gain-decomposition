"""Rerun the 32 no_parse cases of llm_as_router via Bedrock converse
tool-use (structured output). The enum schema makes non-roster answers
impossible; toolChoice forces the call — no_parse is structurally
eliminated. Merges results into the existing 3-row picks npy and
reprints the policy table. (Follow-up to the 2026-07-15 audit; the
parse-failure root cause was the <model-name> placeholder echo.)
"""
import json, sys, time
from pathlib import Path
import numpy as np
import boto3

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _load_jsonl, _score_tables

MODEL = "us.anthropic.claude-sonnet-4-6"
npzf = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in npzf["models"]]
name2idx = {m: j for j, m in enumerate(models)}

tr = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
str_, _, dtr = _score_tables(tr, models)
Ctr = np.nan_to_num(str_, nan=0.0)
dtr = np.array(dtr)
ste, _, dte = _score_tables(te, models)
C = np.nan_to_num(ste, nan=0.0)
ds = np.array(dte)
cost = np.nan_to_num(npzf["cost_by_m"], nan=0.0)
uds = sorted(set(ds))
task_stats = {d: [(models[j], float(Ctr[dtr == d, j].mean()), float(cost[j]))
                  for j in range(len(models))] for d in uds}
task_pol = {d: int(np.argmax([Ctr[dtr == d, j].mean() for j in range(len(models))]))
            for d in uds}

arr = np.load(H / "results/llm_as_router_picks.npy")
assert arr.shape[0] == 3, "expects 3-row npy (idx, raw, substituted)"
idxs, raw, sub = arr[0].astype(int), arr[1].astype(int), arr[2].astype(int)
redo = [k for k in range(len(idxs)) if raw[k] == -1]
print(f"re-running {len(redo)} no_parse cases via converse tool-use", flush=True)

br = boto3.client("bedrock-runtime", region_name="us-east-1")
TOOL = {"tools": [{"toolSpec": {"name": "route",
        "description": "Select the model most likely to answer this query correctly.",
        "inputSchema": {"json": {"type": "object",
            "properties": {"model": {"type": "string", "enum": models}},
            "required": ["model"]}}}}],
        "toolChoice": {"tool": {"name": "route"}}}

fixed = 0
for k in redo:
    i = int(idxs[k])
    r = te[i]
    q = r.get("query") or r.get("prompt") or r.get("question") or ""
    task = ds[i]
    stats = "\n".join(f"- {m}: train_acc_on_this_task={s:.3f}, cost_per_query=${c:.5f}"
                       for m, s, c in sorted(task_stats[task], key=lambda x: -x[1]))
    prompt = (f"You are a routing system. For the following query (from task "
              f"'{task}'), pick the SINGLE model most likely to answer THIS "
              f"SPECIFIC query correctly.\nCandidates:\n{stats}\n\nQUERY:\n{q}")
    for attempt in range(4):
        try:
            resp = br.converse(modelId=MODEL,
                               messages=[{"role": "user", "content": [{"text": prompt}]}],
                               toolConfig=TOOL,
                               inferenceConfig={"maxTokens": 512})
            tu = next(b["toolUse"] for b in resp["output"]["message"]["content"]
                      if "toolUse" in b)
            pick = tu["input"]["model"]
            raw[k] = name2idx[pick]      # enum guarantees membership
            sub[k] = raw[k]
            fixed += 1
            break
        except Exception as e:
            if "Throttl" in str(e) or "throttl" in str(e):
                time.sleep(3 * (attempt + 1)); continue
            print(f"  idx {i}: {type(e).__name__}: {str(e)[:100]}", flush=True)
            break

print(f"fixed {fixed}/{len(redo)}", flush=True)
np.save(H / "results/llm_as_router_picks.npy", np.stack([idxs, raw, sub]))

# recompute the policy table
def macro(v, d):
    u = sorted(set(d)); return float(np.mean([v[d == x].mean() for x in u]) * 100)
sel = C[np.arange(len(te))[:len(idxs)] * 0 + idxs, :]  # rows for sampled idxs
Ci = C[idxs, :]
di = ds[idxs]
bs = max(range(len(models)), key=lambda j: macro(C[:, j], ds))
llm = np.array([Ci[k, sub[k]] for k in range(len(idxs))])
tp  = np.array([Ci[k, task_pol[di[k]]] for k in range(len(idxs))])
orc = Ci.max(1)
out = [f"===== LLM-as-router CONVERSE TOOL-USE PATCH (n={len(idxs)}, {len(uds)} tasks) =====",
       f"  best-single (macro, full test) {macro(C[:, bs], ds):.1f}",
       f"  task policy  flat {tp.mean()*100:.1f}  macro {macro(tp, di):.1f}",
       f"  LLM router   flat {llm.mean()*100:.1f}  macro {macro(llm, di):.1f}",
       f"  oracle       flat {orc.mean()*100:.1f}  macro {macro(orc, di):.1f}",
       f"  agreement with task policy: {np.mean([sub[k]==task_pol[di[k]] for k in range(len(idxs))])*100:.0f}%",
       f"  within-task recovery macro: {(macro(llm, di)-macro(tp, di))/(macro(orc, di)-macro(tp, di))*100:+.0f}%",
       f"  remaining raw -1: {(raw==-1).sum()}"]
print("\n".join(out), flush=True)
(H / "results/llm_as_router_results.txt").write_text(
    (H / "results/llm_as_router_results.txt").read_text()
    + "\n\n" + "\n".join(out) + "\n")
