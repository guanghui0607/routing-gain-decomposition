#!/usr/bin/env python3
"""PLAN.md 2026-10-31 reconciliation: the paper's audit estimator (room of the k=5 draw mean / room of one fresh
draw) vs the cross-fitted room, on the 3b data, per matched-cost budget. Usage: reconcile_paper87.py q.jsonl graded.jsonl prices.json out.json"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("an", Path(__file__).resolve().parent / "analyze.py")
AN = importlib.util.module_from_spec(spec); spec.loader.exec_module(AN)
Q, models, C, TR, cost, task = AN.load(*sys.argv[1:4])
order = list(np.argsort(cost, kind="stable"))


def room(S, tasks):
    out = []
    for t in tasks:
        s = S[task == t]
        pq = np.nanmean(AN.take(s, AN.pick(s, order)))
        tm = AN.nanmean(s, 0)
        out.append(pq - np.nanmax(np.where(np.isnan(tm), -np.inf, tm)))
    return float(np.mean(out))


res = []
for b in sorted(set(cost)):
    allowed = cost <= b
    Cb = np.where(allowed[None, :, None], C, np.nan)
    row = {"budget_m$": 1000 * float(b), "n_models": int(allowed.sum())}
    for name, tasks in (("gpqa+mmlupro", ["gpqa", "mmlupro"]), ("all4", AN.TASKS)):
        k5 = room(AN.nanmean(Cb[:, :, :5], 2), tasks); fresh = room(Cb[:, :, 5], tasks)
        r = AN.rooms(Cb, task, order, None, "task"); r0 = AN.rooms(Cb, task, order, None, "cost")
        cf = float(np.mean([r[t]["cf"] for t in tasks])); cf0 = float(np.mean([r0[t]["cf"] for t in tasks]))
        row[name] = {"room_k5_mean": k5, "room_fresh_single": fresh, "paper_ratio": k5 / fresh if fresh else None,
                     "crossfit_posthoc": cf, "crossfit_ratio": cf / fresh if fresh else None,
                     "crossfit_prereg": cf0, "crossfit_prereg_ratio": cf0 / fresh if fresh else None}
    res.append(row)
    g = row["gpqa+mmlupro"]
    print(f"{row['n_models']:2d} models: GPQA+MMLU-Pro  k5-mean {100*g['room_k5_mean']:+.2f}  fresh {100*g['room_fresh_single']:+.2f}  "
          f"paper-ratio {g['paper_ratio'] if g['paper_ratio'] is None else round(g['paper_ratio'],2)}  cross-fit {100*g['crossfit_posthoc']:+.2f} "
          f"(ratio {g['crossfit_ratio'] if g['crossfit_ratio'] is None else round(g['crossfit_ratio'],2)}) | pre-reg cross-fit {100*g['crossfit_prereg']:+.2f}")
Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
