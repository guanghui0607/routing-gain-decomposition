#!/usr/bin/env python3
"""Pre-registered analysis (PLAN.md). Within-task room = per-query oracle − task-level oracle, per task, macro
over the 4 tasks, under three estimators:
  room1  same-sample plug-in on generation 0 (the paper's convention),
  mean   plug-in on the 10-generation mean,
  cf     cross-fitted (primary): select on half A (g 0-4), score on half B (g 5-9), then swap and average.
Ties are broken by the lower model-level mean cost. 95% CIs: 2,000 bootstrap resamples of questions,
stratified by task (selection is re-done inside each resample). Persistent API errors are missing (NaN), not wrong.
Secondary: the cross-fitted room with both oracles restricted to models no more expensive than a budget.
Usage: analyze.py questions.jsonl graded.jsonl prices.json out.json"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("gen", Path(__file__).resolve().parent / "gen.py")
GEN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(GEN)
TASKS = ["mmlupro", "gpqa", "math500", "aime"]
B = 2000


def load(qpath, gpath, ppath):
    Q = [json.loads(l) for l in open(qpath)]
    models = list(GEN.MODELS)
    qi = {q["qid"]: i for i, q in enumerate(Q)}; mi = {m: j for j, m in enumerate(models)}
    C = np.full((len(Q), len(models), GEN.G), np.nan)
    TR = np.zeros_like(C); cost_sum = np.zeros(len(models)); cost_n = np.zeros(len(models))
    price = json.load(open(ppath))
    for r in map(json.loads, open(gpath)):
        if r["model"] not in mi:
            continue
        i, j = qi[r["qid"]], mi[r["model"]]
        if r.get("correct") is None:
            continue
        C[i, j, r["g"]] = r["correct"]; TR[i, j, r["g"]] = r["truncated"]
        pin, pout = price[r["model"]]
        cost_sum[j] += (r["in_tok"] * pin + r["out_tok"] * pout) / 1e6; cost_n[j] += 1
    task = np.array([q["task"] for q in Q])
    return Q, models, C, TR, cost_sum / np.maximum(cost_n, 1), task


def nanmean(x, axis):
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)         # all-missing cells (e.g. budget-excluded models)
        return np.nanmean(x, axis=axis)


def pick(score, order):
    """argmax over the last axis, ties to the cheapest model; all-NaN rows pick nothing (-1)."""
    s = np.where(np.isnan(score), -np.inf, score)[..., order]
    k = np.argmax(s, axis=-1)
    out = np.asarray(order)[k]
    return np.where(np.isinf(np.take_along_axis(s, k[..., None], -1)[..., 0]), -1, out)


def take(score, p):
    v = np.take_along_axis(score, np.maximum(p, 0)[..., None], -1)[..., 0]
    return np.where(p < 0, np.nan, v)


def rooms(C, task, order, allowed=None, tie="cost"):
    """Per-task rooms under the three estimators for one (possibly resampled) question set. tie="cost" is the
    pre-registered tie-break; tie="task" (POST HOC sensitivity) breaks per-query ties in the cross-fit by the
    model's task-level accuracy on the selection half."""
    if allowed is not None:
        C = np.where(allowed[None, :, None], C, np.nan)
    out = {}
    for t in TASKS:
        c = C[task == t]
        g0 = c[:, :, 0]; mu = nanmean(c, 2)
        r = {}
        for name, s in (("room1", g0), ("mean", mu)):
            pq = np.nanmean(take(s, pick(s, order)))
            tm = nanmean(s, 0); r[name] = pq - np.nanmax(np.where(np.isnan(tm), -np.inf, tm))
        A, Bh = nanmean(c[:, :, :5], 2), nanmean(c[:, :, 5:], 2)
        cf = []
        for S, E in ((A, Bh), (Bh, A)):
            o = order if tie == "cost" else list(np.argsort(-np.where(np.isnan(nanmean(S, 0)), -np.inf, nanmean(S, 0)), kind="stable"))
            pq = np.nanmean(take(E, pick(S, o)))
            tp = pick(nanmean(S, 0)[None, :], order)[0]
            cf.append(pq - (np.nanmean(E[:, tp]) if tp >= 0 else np.nan))
        r["cf"] = float(np.mean(cf))
        out[t] = r
    out["macro"] = {k: float(np.mean([out[t][k] for t in TASKS])) for k in ("room1", "mean", "cf")}
    return out


def main():
    Q, models, C, TR, cost, task = load(*sys.argv[1:4])
    order = list(np.argsort(cost, kind="stable"))
    point = rooms(C, task, order)
    rng = np.random.default_rng(0)
    idx = {t: np.where(task == t)[0] for t in TASKS}
    boot = []
    for _ in range(B):
        sel = np.concatenate([rng.choice(idx[t], len(idx[t]), replace=True) for t in TASKS])
        boot.append(rooms(C[sel], task[sel], order))

    def ci(f):
        v = np.array([f(b) for b in boot]); return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]

    res = {"models": models, "cost_per_call_usd": dict(zip(models, map(float, cost))), "n_questions": len(Q),
           "missing_calls": int(np.isnan(C).sum()), "estimates": {}}
    for t in TASKS + ["macro"]:
        e = {k: {"point": point[t][k], "ci95": ci(lambda b, t=t, k=k: b[t][k])} for k in ("room1", "mean", "cf")}
        e["retention_cf_over_room1"] = {"point": point[t]["cf"] / point[t]["room1"] if point[t]["room1"] else None,
                                        "ci95": ci(lambda b, t=t: b[t]["cf"] / b[t]["room1"] if b[t]["room1"] else np.nan)}
        res["estimates"][t] = e
    acc = nanmean(nanmean(C, 2), 0)
    res["accuracy_by_task"] = {t: dict(zip(models, map(float, nanmean(nanmean(C[task == t], 2), 0)))) for t in TASKS}
    res["accuracy_all"] = dict(zip(models, map(float, acc)))
    res["truncation_rate_by_task"] = {t: dict(zip(models, map(float, TR[task == t].mean(axis=(0, 2))))) for t in TASKS}
    sels = [np.concatenate([rng.choice(idx[t], len(idx[t]), replace=True) for t in TASKS]) for _ in range(B)]
    for tie, key in (("cost", "matched_cost_cf"), ("task", "posthoc_tie_task_matched_cost_cf")):
        res[key] = []                                 # secondary: oracles restricted to models costing <= budget
        for b in sorted(set(cost)):
            allowed = cost <= b
            r = rooms(C, task, order, allowed, tie)
            bb = [rooms(C[s], task[s], order, allowed, tie)["macro"] for s in sels]
            q = lambda k: [float(np.nanpercentile([x[k] for x in bb], 2.5)), float(np.nanpercentile([x[k] for x in bb], 97.5))]
            res[key].append({"budget_usd_per_call": float(b), "n_models": int(allowed.sum()),
                             "models": [m for m, a in zip(models, allowed) if a],
                             "macro_room1": r["macro"]["room1"], "macro_room1_ci95": q("room1"),
                             "macro_mean": r["macro"]["mean"], "macro_cf": r["macro"]["cf"], "macro_cf_ci95": q("cf"),
                             "per_task_cf": {t: r[t]["cf"] for t in TASKS}, "per_task_room1": {t: r[t]["room1"] for t in TASKS}})
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
    for key in ("matched_cost_cf", "posthoc_tie_task_matched_cost_cf"):
        print(f"== {key}: budget (n models) room1 [CI] | cross-fit [CI]")
        for x in res[key]:
            print(f"  {1000 * x['budget_usd_per_call']:7.3f}m$ ({x['n_models']:2d})  {100 * x['macro_room1']:+6.2f} "
                  f"[{100 * x['macro_room1_ci95'][0]:+.2f},{100 * x['macro_room1_ci95'][1]:+.2f}] | {100 * x['macro_cf']:+6.2f} "
                  f"[{100 * x['macro_cf_ci95'][0]:+.2f},{100 * x['macro_cf_ci95'][1]:+.2f}]")
    print(f"{'':8s} {'room1':>22s} {'mean plug-in':>22s} {'cross-fit':>22s} {'retention':>8s}")
    for t in TASKS + ["macro"]:
        e = res["estimates"][t]
        f = lambda k: f"{100 * e[k]['point']:+6.2f} [{100 * e[k]['ci95'][0]:+.2f},{100 * e[k]['ci95'][1]:+.2f}]"
        rt = e["retention_cf_over_room1"]["point"]
        print(f"{t:8s} {f('room1'):>22s} {f('mean'):>22s} {f('cf'):>22s} {rt if rt is None else round(rt, 3)!s:>8s}")


if __name__ == "__main__":
    main()
