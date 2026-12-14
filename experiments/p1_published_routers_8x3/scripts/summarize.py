#!/usr/bin/env python3
"""Summarise the published-router 8x3 runs beside the head's Table 3 numbers.

For every pool x router: split-mean of router minus out-of-split predicted-task
lookup (all-budget aggregate, the estimand of Table 3), the Nadeau-Bengio
overlap-corrected one-sided 95% upper limit and two-sided 95% interval computed
by the same `certificate.corrected_summary` used for the head, the gain>=1pp
variant, the number of negative splits, and the lambda=0 macro accuracy.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import t as student_t

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "p1_matched_budget_certificate" / "scripts"))
from certificate import corrected_summary  # noqa: E402

RES = REPO / "experiments" / "p1_published_routers_8x3" / "results"
POOLS = ["LRB", "RB", "FUSION", "SPROUT", "ORBF", "ORBF_native"]
ROUTERS = None  # discovered per pool from manifest.json
# head, primary protocol (values from an earlier draft): mean [two-sided corrected 95%]
HEAD = {"LRB": (0.00, -1.18, 1.18), "RB": (-0.17, -0.38, 0.04), "FUSION": (-2.25, -3.14, -1.36),
        "SPROUT": (-0.59, -1.38, 0.19), "ORBF": (-0.47, -0.89, -0.04)}

def nb(vals, tf, alpha=0.05):
    ratio = (1 - tf) / tf
    one = corrected_summary(vals, ratio, alpha)
    two = corrected_summary(vals, ratio, alpha / 2)
    crit = student_t.ppf(1 - alpha / 2, len(vals) - 1)
    return one["one_sided_upper_95_pp"], [two["mean_pp"] - crit * two["corrected_se_pp"], two["mean_pp"] + crit * two["corrected_se_pp"]], one["corrected_se_pp"]

out = {}
lines = ["| pool | router | λ=0 macro | router − lookup (all budgets) | NB 95% two-sided | NB one-sided upper | gain≥1pp variant | neg. splits | task acc (micro) |", "|---|---|---|---|---|---|---|---|---|"]
for pool in POOLS:
    man = json.loads((RES / pool / "manifest.json").read_text())
    h = HEAD.get(pool)
    if h:
        lines.append(f"| {pool} | **head (Table 3)** | | {h[0]:+.2f} | [{h[1]:+.2f}, {h[2]:+.2f}] | | | | |")
    prev = {}
    if (RES / "summary.json").exists():
        prev = json.loads((RES / "summary.json").read_text()).get(pool, {})
    routers = sorted([q.name for q in (RES / pool / "predicted_task_hull").iterdir() if q.is_dir()],
                     key=lambda x: (x.split("_")[0] not in ("avengers", "prox", "shnitzer"), x))
    for r in routers:
        d = json.loads((RES / pool / "predicted_task_hull" / r / f"predicted_task_hull_{pool}.json").read_text())
        tf = d["protocol"]["train_fraction"]
        rows = d["aggregate_all_budgets"]["split_summaries"]
        vals = np.asarray([x["router_minus_predicted"] for x in rows], float)
        assert len(vals) == 8 and np.isfinite(vals).all(), (pool, r, vals)
        upper, two, se = nb(vals, tf)
        g = d["aggregate_router_gain_ge_1pp"].get("router_minus_predicted")
        gtxt = f"{g['mean']:+.2f} (n={d['aggregate_router_gain_ge_1pp']['n_splits']})" if g else "no cell with gain ≥ 1pp"
        micro = d["task_prediction"]["micro_mean"]
        lam0 = (man["routers"].get(r) or {}).get("lambda0_macro_mean", (prev.get(r) or {}).get("lambda0_macro", float("nan")))
        if r == "head" and lam0 != lam0:
            import numpy as _np
            lam0 = float(_np.mean([c["budget_rows"][0]["router_accuracy"] for c in d["cells"] if c["budget_rows"]])) if False else float("nan")
        out.setdefault(pool, {})[r] = {"lambda0_macro": lam0, "mean_pp": float(vals.mean()), "split_values_pp": vals.tolist(),
            "nb_two_sided_95": two, "nb_one_sided_upper_95": upper, "nb_corrected_se": se,
            "gain_ge_1pp_mean": (g["mean"] if g else None), "n_negative_splits": int((vals < 0).sum()),
            "task_micro": micro, "train_fraction": tf}
        lines.append(f"| {pool} | {r} | {lam0:.2f} | {vals.mean():+.2f} | [{two[0]:+.2f}, {two[1]:+.2f}] | {upper:+.2f} | {gtxt} | {int((vals<0).sum())}/8 | {100*micro:.1f}% |")
(RES / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
(RES / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
