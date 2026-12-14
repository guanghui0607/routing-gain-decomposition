#!/usr/bin/env python3
"""Pre-registered analysis of p1_repeat_oracle_lrb (PLAN.md incl. Review-1 amendments). Macro over the 4 tasks,
per matched-cost budget (models allowed = cost <= budget among the run models; costs = the paper's LRB constants).

  room1_ours        mean over g of the single-draw room (per-query oracle - task oracle) on our draw g   [denominator]
  crossfit          select on draws 0-4, score on 5-9, swap (PRIMARY; per-query ties -> higher selection-half task
                    accuracy, task-oracle ties -> cheaper model)          sensitivities: cost tie-break, leave-one-draw-out
  retention         crossfit / room1_ours                                                                     [PRIMARY]
  paper_picks       LRB's stored-draw oracle picks (per-query and task argmax) scored on our 10 draws  [CO-PRIMARY,
                    provider-conditional]
  room1_lrb         room1 on LRB's stored draw: run models and all 13; its percentile among our 10 single-draw rooms;
                    and with stored failed/empty cells excluded
  mean_plugin, k5_over_fresh ("room surviving averaging", the paper's 87% estimator)
Exchangeability per (model, task): stored draw as an 11th draw (permutation p-value). LRB-convention sensitivity:
our missing (infrastructure-failed) cells scored 0. CIs: 2,000 task-stratified question bootstraps.
Usage: analyze_lrb.py questions.jsonl graded.jsonl out.json"""
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
_spec = importlib.util.spec_from_file_location("an", REPO / "experiments/p1_repeat_oracle/scripts/analyze.py")
AN = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(AN)
sys.path.insert(0, str(REPO / "experiments/p1_seed_split_hull/scripts"))
import seed_split_hull as SSH  # noqa: E402

TASKS = ["aime", "livemathbench", "gpqa", "mmlupro"]
B = 2000
warnings.simplefilter("ignore", RuntimeWarning)


def nm(x, axis):
    return np.nanmean(x, axis=axis)


def pick(score, order):
    return AN.pick(score, order)


def take(score, p):
    return AN.take(score, p)


def task_order(S):
    """per-query tie-break order: models by selection-half task accuracy, descending (stable)."""
    m = nm(S, 0)
    return list(np.argsort(-np.where(np.isnan(m), -np.inf, m), kind="stable"))


def room_single(S, cost_order):
    """per-query oracle - task oracle on one score matrix S (q x m) of one task."""
    pq = np.nanmean(take(S, pick(S, cost_order)))
    tm = nm(S, 0)
    return pq - np.nanmax(np.where(np.isnan(tm), -np.inf, tm))


def crossfit(c, cost_order, tie="task"):
    out = []
    for sel, ev in ((slice(0, 5), slice(5, 10)), (slice(5, 10), slice(0, 5))):
        S, E = nm(c[:, :, sel], 2), nm(c[:, :, ev], 2)
        o = task_order(S) if tie == "task" else cost_order
        pq = np.nanmean(take(E, pick(S, o)))
        tp = pick(nm(S, 0)[None, :], cost_order)[0]
        out.append(pq - (np.nanmean(E[:, tp]) if tp >= 0 else np.nan))
    return float(np.mean(out))


def crossfit_loo(c, cost_order):
    G = c.shape[2]; out = []
    for g in range(G):
        keep = [h for h in range(G) if h != g]
        S, E = nm(c[:, :, keep], 2), c[:, :, g]
        pq = np.nanmean(take(E, pick(S, task_order(S))))
        tp = pick(nm(S, 0)[None, :], cost_order)[0]
        out.append(pq - np.nanmean(E[:, tp]))
    return float(np.mean(out))


def paper_picks(stored, c, cost_order):
    """LRB's stored-draw picks scored on our draws (mean over g)."""
    E = nm(c, 2)
    pq = np.nanmean(take(E, pick(stored, task_order(stored))))
    tp = pick(nm(stored, 0)[None, :], cost_order)[0]
    return pq - np.nanmean(E[:, tp])


def per_task(C, ST, ST13, STF, task, cost_order, cost_order13):
    r = {}
    for t in TASKS:
        i = task == t
        c, st, st13, stf = C[i], ST[i], ST13[i], STF[i]
        singles = [room_single(c[:, :, g], cost_order) for g in range(c.shape[2])]
        e = {"room1_ours": float(np.nanmean(singles)), "room1_ours_draws": [float(x) for x in singles],
             "crossfit": crossfit(c, cost_order, "task"), "crossfit_costtie": crossfit(c, cost_order, "cost"),
             "crossfit_loo": crossfit_loo(c, cost_order), "paper_picks": float(paper_picks(st, c, cost_order)),
             "room1_lrb": float(room_single(st, cost_order)), "room1_lrb13": float(room_single(st13, cost_order13)),
             "room1_lrb_nofail": float(room_single(np.where(stf, np.nan, st), cost_order)),
             "mean_plugin": float(room_single(nm(c, 2), cost_order)),
             "k5": float(room_single(nm(c[:, :, :5], 2), cost_order)), "fresh5": float(room_single(c[:, :, 5], cost_order))}
        r[t] = e
    keys = [k for k in r[TASKS[0]] if k != "room1_ours_draws"]
    r["macro"] = {k: float(np.mean([r[t][k] for t in TASKS])) for k in keys}
    r["macro"]["room1_ours_draws"] = [float(np.mean([r[t]["room1_ours_draws"][g] for t in TASKS])) for g in range(C.shape[2])]
    m = r["macro"]
    m["retention"] = m["crossfit"] / m["room1_ours"] if m["room1_ours"] else None
    m["retention_paper_picks"] = m["paper_picks"] / m["room1_ours"] if m["room1_ours"] else None
    m["k5_over_fresh"] = m["k5"] / m["fresh5"] if m["fresh5"] else None
    m["room1_lrb_percentile_in_ours"] = float(np.mean(np.array(m["room1_ours_draws"]) <= m["room1_lrb"]))
    return r


def exchangeability(C, ST, task, models, rng, n_perm=2000):
    """Per (model, task): is LRB's stored draw exchangeable with our 10 draws? Statistic = mean log-lik of a draw under
    the smoothed per-question rate estimated from the OTHER draws; stored draw vs our leave-one-out draws."""
    out = {}
    for j, m in enumerate(models):
        for t in TASKS:
            i = task == t
            ours = C[i, j, :]; st = ST[i, j]
            ok = ~np.isnan(st) & ~np.isnan(ours).any(1)
            ours, st = ours[ok], st[ok]
            if len(st) < 10:
                continue
            G = ours.shape[1]

            def ll(draw, others):
                p = (others.sum(1) + 0.5) / (others.shape[1] + 1.0)
                return float(np.mean(draw * np.log(p) + (1 - draw) * np.log(1 - p)))
            s_stored = ll(st, ours)
            loo = [ll(ours[:, g], np.delete(ours, g, 1)) for g in range(G)]
            # permutation: put the stored draw at a random position among the 11 and recompute its statistic
            allv = np.concatenate([ours, st[:, None]], 1)
            null = []
            for _ in range(n_perm):
                k = rng.integers(0, G + 1)
                null.append(ll(allv[:, k], np.delete(allv, k, 1)))
            p = float(np.mean(np.array(null) <= s_stored))
            acc_d = float(st.mean() - ours.mean())
            se = float(np.sqrt(st.var() / len(st) + ours.mean(1).var() / len(st)))
            out[f"{m}|{t}"] = {"stat_stored": s_stored, "stat_ours_loo_mean": float(np.mean(loo)), "p_value": p,
                               "flag": p <= 0.05, "acc_stored_minus_ours": acc_d,
                               "acc_diff_ci95": [acc_d - 1.96 * se, acc_d + 1.96 * se], "n": int(len(st))}
    return out


def main():
    qpath, gpath, opath = sys.argv[1:4]
    Q = [json.loads(l) for l in open(qpath)]
    G_rows = [json.loads(l) for l in open(gpath)]
    pool = SSH.load_pool("LRB"); pm = list(pool["models"]); pc = np.asarray(pool["costs"], float)
    run_models = sorted({r["model"] for r in G_rows}, key=pm.index)
    cost = np.array([pc[pm.index(m)] for m in run_models]); cost13 = pc
    order = list(np.argsort(cost, kind="stable")); order13 = list(np.argsort(cost13, kind="stable"))
    qi = {q["qid"]: k for k, q in enumerate(Q)}; mi = {m: j for j, m in enumerate(run_models)}
    G = 1 + max(r["g"] for r in G_rows)
    C = np.full((len(Q), len(run_models), G), np.nan); C0 = C.copy()
    for r in G_rows:
        k, j = qi[r["qid"]], mi[r["model"]]
        if r.get("correct") is not None:
            C[k, j, r["g"]] = float(r["correct"]); C0[k, j, r["g"]] = float(r["correct"])
        else:
            C0[k, j, r["g"]] = 0.0                     # LRB-convention sensitivity: infrastructure failures -> 0
    task = np.array([q["task"] for q in Q])
    ST = np.array([[float(q["stored"][m]["score"]) for m in run_models] for q in Q])
    ST13 = np.array([[float(q["stored"][m]["score"]) for m in pm] for q in Q])
    STF = np.array([[bool(q["stored"][m].get("failed") or q["stored"][m].get("empty")) for m in run_models] for q in Q])
    rng = np.random.default_rng(0)
    idx = {t: np.where(task == t)[0] for t in TASKS}
    res = {"run_models": run_models, "n_questions": len(Q), "n_draws": G, "missing_calls": int(np.isnan(C).sum()),
           "budgets": []}
    for b in sorted(set(cost)):
        allowed = cost <= b
        sub = [j for j in range(len(run_models)) if allowed[j]]
        if len(sub) < 2:
            continue
        o = [j for j in order if allowed[j]]; o_local = [sub.index(j) for j in o]
        a13 = cost13 <= b; o13 = [k for k in order13 if a13[k]]; s13 = [k for k in range(13) if a13[k]]
        o13_local = [s13.index(k) for k in o13]

        def run(Cx, sel=None):
            sel = np.arange(len(Q)) if sel is None else sel
            return per_task(Cx[sel][:, sub], ST[sel][:, sub], ST13[sel][:, s13], STF[sel][:, sub], task[sel], o_local, o13_local)
        point = run(C)
        boots = [run(C, np.concatenate([rng.choice(idx[t], len(idx[t]), replace=True) for t in TASKS]))["macro"] for _ in range(B)]

        def ci(k):
            v = np.array([x[k] for x in boots if x.get(k) is not None], float)
            return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
        e = {"budget_usd_per_call": float(b), "models": [run_models[j] for j in sub], "n_models_13": int(a13.sum()),
             "per_task": {t: point[t] for t in TASKS}, "macro": point["macro"],
             "ci95": {k: ci(k) for k in ("room1_ours", "crossfit", "crossfit_costtie", "crossfit_loo", "paper_picks",
                                         "room1_lrb", "room1_lrb13", "retention", "retention_paper_picks")},
             "lrb_convention_macro": run(C0)["macro"]}
        res["budgets"].append(e)
        m = e["macro"]
        print(f"{len(sub)} models (13-pool {e['n_models_13']}): room1_ours {100*m['room1_ours']:+.2f} | crossfit {100*m['crossfit']:+.2f} "
              f"[{100*e['ci95']['crossfit'][0]:+.2f},{100*e['ci95']['crossfit'][1]:+.2f}] retention {m['retention']} | paper_picks "
              f"{100*m['paper_picks']:+.2f} | room1_lrb {100*m['room1_lrb']:+.2f} (13: {100*m['room1_lrb13']:+.2f}, pct {m['room1_lrb_percentile_in_ours']:.1f})", flush=True)
    res["exchangeability"] = exchangeability(C, ST, task, run_models, rng)
    flagged = sorted({k.split("|")[0] for k, v in res["exchangeability"].items() if v["flag"]})
    res["flagged_models"] = flagged
    res["provider_confounded"] = len(flagged) > 2
    res["note"] = "duplicate-rate is computed from raw text by the generation pipeline (graded.jsonl), not here"
    Path(opath).write_text(json.dumps(res, indent=1))
    print("flagged models:", flagged, "provider_confounded:", res["provider_confounded"])


if __name__ == "__main__":
    main()
