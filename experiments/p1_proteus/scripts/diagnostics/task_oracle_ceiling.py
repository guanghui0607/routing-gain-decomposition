#!/usr/bin/env python3
"""a reviewer: could PROTEUS's reported 90.1% on RouterBench (at $0.33/1K) be a between-task effect?

Same substrate as proteus_aligned.load_data(pool="RB_PAPER"): routerbench_0shot.pkl, fractional
scores, 70/15/15 query-level split (query_split copied verbatim). Query-average (micro) accuracy,
as PROTEUS reports. For each split seed:
  best_single        best single model on test (hindsight)
  task_oracle        per-task best model chosen ON TEST (hindsight upper bound of any task policy)
  task_policy        per-task best model chosen on train, scored on test
  query_oracle       per-query best model on test
  and the cost ($/1K queries, test rows, realized total_cost) of each.
Also the best TEST-selected task assignment under a cost cap of $0.33/1K and $0.50/1K (greedy over
per-task model swaps is not exact, so we solve it exactly as a multiple-choice knapsack by DP on a
cost grid), to compare with PROTEUS at its own cost.
"""
import json, sys
import numpy as np, pandas as pd
from huggingface_hub import hf_hub_download

OUT = sys.argv[1] if len(sys.argv) > 1 else "task_oracle_ceiling.json"
SEEDS = [1001, 1002, 1003]
CAPS = [0.33, 0.50, 1.0]  # $/1K queries


def query_split(n, seed):
    p = np.random.RandomState(seed).permutation(n)
    a, b = int(round(0.7*n)), int(round(0.85*n))
    return tuple(np.sort(x) for x in (p[:a], p[a:b], p[b:]))


df = pd.read_pickle(hf_hub_download("withmartian/routerbench", "routerbench_0shot.pkl", repo_type="dataset"))
models = [c for c in df.columns if c+"|total_cost" in df.columns]
S = np.nan_to_num(df[models].astype(float).values, nan=0.0)   # missing -> 0, as the pipeline does
Cst = np.nan_to_num(df[[m+"|total_cost" for m in models]].astype(float).values, nan=0.0)
lab = df["eval_name"].astype(str).values
tasks = sorted(set(lab))
print("rows", len(S), "models", len(models), "tasks", len(tasks))
print("full-data best single", round(100*S.mean(0).max(), 2), "oracle", round(100*S.max(1).mean(), 2))


def capped_task_oracle(te, cap_per_1k):
    """Exact max test accuracy over per-task model assignments with mean test cost <= cap."""
    n = len(te); tl = lab[te]
    opts = []
    for t in tasks:
        idx = te[tl == t]
        if len(idx) == 0:
            continue
        opts.append([(S[idx, j].sum(), Cst[idx, j].sum()) for j in range(len(models))])
    budget = cap_per_1k / 1000 * n           # total $ allowed on test rows
    G = 4000; step = budget / G
    best = np.full(G+1, -np.inf); best[0] = 0.0
    for o in opts:
        nb = np.full(G+1, -np.inf)
        for acc, cost in o:
            k = int(np.ceil(cost / step - 1e-9)) if step > 0 else 0
            if k > G:
                continue
            cand = np.full(G+1, -np.inf); cand[k:] = best[:G+1-k] + acc
            nb = np.maximum(nb, cand)
        best = nb
    v = best.max()
    return None if not np.isfinite(v) else float(100 * v / n)


rows = []
for seed in SEEDS:
    ti, vi, te = query_split(len(S), seed)
    tr = np.concatenate([ti, vi])
    r = {"seed": seed, "n_test": int(len(te))}
    j = S[te].mean(0).argmax()
    r["best_single"] = (float(100*S[te, j].mean()), float(1000*Cst[te, j].mean()), models[j])
    pick_te, pick_tr = np.zeros(len(te), int), np.zeros(len(te), int)
    for t in tasks:
        m_te = lab[te] == t; m_tr = lab[tr] == t
        if m_te.sum():
            pick_te[m_te] = S[te][m_te].mean(0).argmax()
            pick_tr[m_te] = S[tr][m_tr].mean(0).argmax() if m_tr.sum() else j
    for name, pk in (("task_oracle", pick_te), ("task_policy", pick_tr)):
        r[name] = (float(100*S[te, pk].mean()), float(1000*Cst[te, pk].mean()))
    qo = S[te].argmax(1)
    r["query_oracle"] = (float(100*S[te].max(1).mean()), float(1000*Cst[te, qo].mean()))
    r["capped_task_oracle"] = {str(c): capped_task_oracle(te, c) for c in CAPS}
    rows.append(r); print(json.dumps(r))

summ = {k: float(np.mean([r[k][0] for r in rows])) for k in ("best_single", "task_oracle", "task_policy", "query_oracle")}
summ["capped_task_oracle"] = {str(c): float(np.mean([r["capped_task_oracle"][str(c)] for r in rows])) for c in CAPS}
json.dump({"_doc": __doc__, "models": models, "tasks": tasks, "per_seed": rows, "mean": summ,
           "proteus_reported": {"accuracy": 90.1, "cost_per_1k": 0.33, "oracle": 91.4, "gpt4": 77.9}},
          open(OUT, "w"), indent=2)
print("MEAN", json.dumps(summ)); print("wrote", OUT)
