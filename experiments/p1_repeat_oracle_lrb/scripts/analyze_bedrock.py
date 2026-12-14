#!/usr/bin/env python3
"""Pre-registered analysis for the Bedrock-only run (PLAN.md Amendment 3; estimators from Amendment 1).
Per matched-cost budget (models allowed = cost <= budget; cost = Bedrock price x measured mean tokens), macro over
the 4 tasks:
  room1_ours     mean over the 10 draws of the single-draw room (per-query oracle - task oracle)   [denominator]
  crossfit       select on draws 0-4, score on 5-9, swap (per-query ties -> higher selection-half task accuracy;
                 task-oracle ties -> cheaper)                                                          [PRIMARY]
  retention      crossfit / room1_ours                                                                [PRIMARY]
  sensitivities  cost tie-break, leave-one-draw-out cross-fit, mean plug-in, k=5/fresh ("room surviving averaging")
  context        LRB's stored-draw room1 of the 6 corresponding LRB family models (never a denominator)
  provider check exact match only (qwen3-235b-a22b-2507): stored draw as an 11th draw (permutation test)
CIs: 2,000 task-stratified question bootstraps (primary quantities). Usage: analyze_bedrock.py q.jsonl graded.jsonl prices.json out.json"""
import ast
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("al", HERE / "analyze_lrb.py")
AL = importlib.util.module_from_spec(spec); spec.loader.exec_module(AL)
TASKS = AL.TASKS
FAMILY = {"qwen3-235b-a22b-2507": "qwen3-235b-a22b-2507", "deepseek-r1": "deepseek-r1-0528", "deepseek-v3.1": "deepseek-v3.1-terminus",
          "glm-4.7": "glm-4.6", "claude-sonnet-4.5": "claude-sonnet-4", "gpt-5.4": "gpt-5"}
B = 2000


def rooms(C, ST, task, order):
    r = {}
    for t in TASKS:
        i = task == t; c = C[i]
        singles = [AL.room_single(c[:, :, g], order) for g in range(c.shape[2])]
        r[t] = {"room1_ours": float(np.nanmean(singles)), "crossfit": AL.crossfit(c, order, "task"),
                "crossfit_costtie": AL.crossfit(c, order, "cost"), "crossfit_loo": AL.crossfit_loo(c, order),
                "mean_plugin": float(AL.room_single(AL.nm(c, 2), order)),
                "k5": float(AL.room_single(AL.nm(c[:, :, :5], 2), order)), "fresh5": float(AL.room_single(c[:, :, 5], order)),
                "room1_lrb_family_stored": float(AL.room_single(ST[i], order))}
    m = {k: float(np.mean([r[t][k] for t in TASKS])) for k in r[TASKS[0]]}
    m["retention"] = m["crossfit"] / m["room1_ours"] if m["room1_ours"] else None
    m["retention_costtie"] = m["crossfit_costtie"] / m["room1_ours"] if m["room1_ours"] else None
    m["retention_loo"] = m["crossfit_loo"] / m["room1_ours"] if m["room1_ours"] else None
    m["k5_over_fresh"] = m["k5"] / m["fresh5"] if m["fresh5"] else None
    r["macro"] = m
    return r


def main():
    qp, gp, pp, op = sys.argv[1:5]
    Q = [json.loads(l) for l in open(qp)]
    for q in Q:
        if isinstance(q["stored"], str):
            q["stored"] = ast.literal_eval(q["stored"])
    G_rows = [json.loads(l) for l in open(gp)]
    price = json.load(open(pp))
    models = [m for m in FAMILY if any(r["model"] == m for r in G_rows)]
    qi = {q["qid"]: k for k, q in enumerate(Q)}; mi = {m: j for j, m in enumerate(models)}
    G = 1 + max(r["g"] for r in G_rows)
    C = np.full((len(Q), len(models), G), np.nan)
    tok = {m: [] for m in models}
    for r in G_rows:
        if r["model"] not in mi:
            continue
        if r.get("correct") is not None and not r.get("missing"):
            C[qi[r["qid"]], mi[r["model"]], r["g"]] = float(r["correct"])
        pin, pout = price[r["model"]]
        tok[r["model"]].append((r.get("prompt_tokens") or 0) * pin / 1e6 + (r.get("tokens") or 0) * pout / 1e6)
    cost = np.array([np.mean(tok[m]) for m in models])
    task = np.array([q["task"] for q in Q])
    ST = np.array([[float(q["stored"][FAMILY[m]]["score"]) for m in models] for q in Q])
    rng = np.random.default_rng(0)
    idx = {t: np.where(task == t)[0] for t in TASKS}
    res = {"models": models, "cost_per_call_usd": dict(zip(models, map(float, cost))), "n_questions": len(Q), "n_draws": G,
           "missing_cells": int(np.isnan(C).sum()), "budgets": []}
    for b in sorted(set(cost)):
        sub = [j for j in range(len(models)) if cost[j] <= b]
        if len(sub) < 2:
            continue
        order = [sub.index(j) for j in np.argsort(cost, kind="stable") if j in sub]
        point = rooms(C[:, sub], ST[:, sub], task, order)
        boots = []
        for _ in range(B):
            sel = np.concatenate([rng.choice(idx[t], len(idx[t]), replace=True) for t in TASKS])
            c = C[sel][:, sub]; tk = task[sel]; mm = {}
            per = []
            for t in TASKS:
                i = tk == t; cc = c[i]
                singles = np.nanmean([AL.room_single(cc[:, :, g], order) for g in range(G)])
                per.append((singles, AL.crossfit(cc, order, "task"), AL.crossfit(cc, order, "cost")))
            r1, cf, cfc = (float(np.mean([p[k] for p in per])) for k in range(3))
            boots.append({"room1_ours": r1, "crossfit": cf, "crossfit_costtie": cfc, "retention": cf / r1 if r1 else np.nan})
        ci = lambda k: [float(np.nanpercentile([x[k] for x in boots], 2.5)), float(np.nanpercentile([x[k] for x in boots], 97.5))]
        e = {"budget_usd_per_call": float(b), "models": [models[j] for j in sub], "per_task": {t: point[t] for t in TASKS},
             "macro": point["macro"], "ci95": {k: ci(k) for k in ("room1_ours", "crossfit", "crossfit_costtie", "retention")}}
        res["budgets"].append(e)
        m = e["macro"]
        print(f"{len(sub)} models ≤ {1000*b:.2f} m$/call: room1_ours {100*m['room1_ours']:+.2f} [{100*e['ci95']['room1_ours'][0]:+.2f},{100*e['ci95']['room1_ours'][1]:+.2f}] | "
              f"crossfit {100*m['crossfit']:+.2f} [{100*e['ci95']['crossfit'][0]:+.2f},{100*e['ci95']['crossfit'][1]:+.2f}] | retention {m['retention']:.2f} "
              f"[{e['ci95']['retention'][0]:.2f},{e['ci95']['retention'][1]:.2f}] | costtie {100*m['crossfit_costtie']:+.2f} loo {100*m['crossfit_loo']:+.2f} | "
              f"k5/fresh {m['k5_over_fresh'] if m['k5_over_fresh'] is None else round(m['k5_over_fresh'],2)} | LRB-family stored room1 {100*m['room1_lrb_family_stored']:+.2f}", flush=True)
    j = models.index("qwen3-235b-a22b-2507")
    ex = AL.exchangeability(C[:, [j]], ST[:, [j]], task, ["qwen3-235b-a22b-2507"], rng)
    res["provider_check_qwen"] = ex
    print("Qwen provider check (stored draw as 11th):", {k: (round(v["p_value"], 3), round(v["acc_stored_minus_ours"], 3)) for k, v in ex.items()})
    Path(op).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
