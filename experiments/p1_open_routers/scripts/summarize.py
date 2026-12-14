#!/usr/bin/env python3
"""Nadeau–Bengio-corrected summary of every open-router variant (PLAN.md), from the per-split values in each
predicted_task_hull JSON. Both aggregates are reported: gain >= 1pp (PLAN primary) and all budgets (the Table 3
certificate). ratio = (1 - train_fraction) / train_fraction, t with 7 df, the same corrected_summary (p1_matched_budget_certificate) as
p1_realtraffic_pool/scripts/run_pipeline.py::certificate. Usage: summarize.py <results_root> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "p1_matched_budget_certificate" / "scripts"))
from certificate import corrected_summary  # noqa: E402

root, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
for pj in sorted(root.glob("*/predicted_task_hull/*/predicted_task_hull_*.json")):
    pool, variant = pj.parts[-4], pj.parts[-2]
    d = json.loads(pj.read_text()); tf = d["protocol"]["train_fraction"]; ratio = (1 - tf) / tf
    e = {}
    for key in ("aggregate_router_gain_ge_1pp", "aggregate_all_budgets"):
        rows = d[key]["split_summaries"]
        v = np.asarray([r["router_minus_predicted"] for r in rows], float)
        if len(v) != 8 or not np.isfinite(v).all():
            e[key] = {"error": f"expected 8 finite split means, got {v.tolist()}"}; continue
        s = corrected_summary(v, ratio, 0.025)
        t = stats.t.ppf(0.975, 7)
        e[key] = {"mean": s["mean_pp"], "nb_two_sided_95": [s["mean_pp"] - t * s["corrected_se_pp"], s["mean_pp"] + t * s["corrected_se_pp"]],
                  "n_negative_splits": int((v < 0).sum()), "split_values": v.tolist(), "ratio": ratio}
    res[f"{pool}|{variant}"] = e
    g, a = e["aggregate_router_gain_ge_1pp"], e["aggregate_all_budgets"]
    f = lambda x: f"{x['mean']:+.2f} [{x['nb_two_sided_95'][0]:+.2f},{x['nb_two_sided_95'][1]:+.2f}] neg {x['n_negative_splits']}/8" if "mean" in x else x["error"]
    print(f"{pool:4s} {variant:22s} gain>=1pp {f(g)} | all budgets {f(a)}")
out.write_text(json.dumps(res, indent=1))
