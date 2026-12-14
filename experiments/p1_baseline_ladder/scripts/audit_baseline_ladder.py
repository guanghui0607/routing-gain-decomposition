#!/usr/bin/env python3
"""Re-score cached routing predictions: discrete -> mixing -> task baseline.

No training, API calls, or paid compute. Outputs are new post-review audit artifacts.
Every contrast within a row uses the same router budget. Saved exact task-policy
frontiers are retained; this audit independently verifies router scores and the
fixed-model mixing frontier, and permits mixing the router's operating points.

All saved, deduplicated budget rows are included (no gain-based filtering).
We report both within-cell medians and means. Means are additive across the
baseline ladder; differences of separately computed medians need not be.
Head seeds are averaged within split. Approximate Nadeau--Bengio intervals
describe repeated-holdout variability on these pools, not new-task transfer.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "experiments/p1_seed_split_hull/scripts"))
import seed_split_hull as SSH  # noqa: E402
from exact_hull_decomp import LAMS, hull_at, macro, upper_hull  # noqa: E402

SPLITS = list(range(1001, 1009))
METRICS = (
    "router_minus_discrete", "router_minus_mixing",
    "router_minus_true_task", "router_minus_predicted_task",
    "symmetric_router_minus_discrete", "symmetric_router_minus_mixing",
    "symmetric_router_minus_true_task", "symmetric_router_minus_predicted_task",
    "mixing_minus_discrete", "true_task_minus_mixing",
    "predicted_task_minus_mixing",
)


def inputs(pool, method):
    if method == "head" and pool == "LRB":
        return (
            "experiments/p1_trainfit_multiview/results_ec2/FULL/"
            "trainfit_multiview_hull_LRB.json",
            "experiments/p1_trainfit_multiview/results_ec2/FULL/predictions/"
            "LRB/trainfit_multiview_pca96",
            "predicted_task_cells", 3,
        )
    if method == "head":
        return (
            f"experiments/p1_predicted_task_hull/results_ec2/{pool}_CANONICAL/"
            f"predicted_task_hull_{pool}.json",
            f"experiments/p1_seed_split_hull/results_ec2/{pool}/predictions/"
            f"{pool}/raw_minilm384",
            "cells", 3,
        )
    return (
        f"experiments/p1_published_routers_8x3/results/{pool}/"
        f"predicted_task_hull/{method}/predicted_task_hull_{pool}.json",
        f"experiments/p1_published_routers_8x3/results/{pool}/predictions/{method}",
        "cells", 3 if method == "avengers" else 1,
    )


def corrected(values, train_fraction):
    v = np.asarray(values, dtype=float)
    assert len(v) == 8 and np.isfinite(v).all()
    se = v.std(ddof=1) * np.sqrt(1 / len(v) + (1-train_fraction)/train_fraction)
    half = t.ppf(0.975, len(v)-1) * se
    return {
        "mean": float(v.mean()),
        "approximate_nb95": [float(v.mean()-half), float(v.mean()+half)],
        "split_sd": float(v.std(ddof=1)),
        "n_positive_splits": int((v > 0).sum()),
        "split_values": v.tolist(),
    }


def score_cell(pool_data, cell, prediction_file, train_fraction):
    with np.load(prediction_file, allow_pickle=True) as z:
        te = np.asarray(z["test_indices"], dtype=int)
        P = np.nan_to_num(z["predictions"], nan=0.0)
        costs = np.asarray(z["model_costs"], dtype=float)
        assert list(map(str, z["model_names"])) == pool_data["models"]
    _, expected = SSH.stratified_split(
        pool_data["labels"], train_fraction, int(cell["split_seed"])
    )
    assert np.array_equal(te, expected)
    assert np.allclose(costs, pool_data["costs"], rtol=1e-6, atol=1e-10)
    C = np.nan_to_num(pool_data["scores"][te], nan=0.0).astype(np.float32)
    ds = pool_data["labels"][te]
    tasks = sorted(set(ds))
    model_accuracy = np.array([macro(C[:, j], ds, tasks)
                               for j in range(C.shape[1])])
    Hmix = upper_hull(list(zip(costs, model_accuracy)) + [(0.0, 0.0)])
    points = []
    Cq = np.tile(costs, (len(C), 1))
    for lam in LAMS:
        route = (P - lam*Cq).argmax(1)
        points.append((float(Cq[np.arange(len(C)), route].mean()),
                       macro(C[np.arange(len(C)), route], ds, tasks)))
    Hr = upper_hull(points)
    rows = []
    for saved in cell["budget_rows"]:
        budget, ar = saved["cost"], saved["router_accuracy"]
        route = (P - saved["lambda"]*Cq).argmax(1)
        assert np.isclose(budget, costs[route].mean(), rtol=2e-6, atol=1e-9)
        assert np.isclose(ar, macro(C[np.arange(len(C)), route], ds, tasks),
                          rtol=0, atol=3e-4)
        mix = hull_at(Hmix, budget)
        assert np.isclose(mix, saved["best_single_accuracy"], atol=3e-4)
        affordable = costs <= budget + 1e-9
        assert affordable.any(), (prediction_file, budget, costs.min())
        discrete = float(model_accuracy[affordable].max())
        true, pred = saved["true_task_accuracy"], saved["predicted_task_accuracy"]
        ah = max(hull_at(Hr, budget), ar)
        assert np.isfinite(ah)
        assert mix >= discrete - 3e-4
        row = {
            "cost": budget, "lambda": saved["lambda"],
            "discrete_accuracy": discrete, "mixing_accuracy": mix,
            "true_task_accuracy": true, "predicted_task_accuracy": pred,
            "router_accuracy": ar, "router_hull_accuracy": ah,
            "router_minus_discrete": ar-discrete,
            "router_minus_mixing": ar-mix,
            "router_minus_true_task": ar-true,
            "router_minus_predicted_task": ar-pred,
            "symmetric_router_minus_discrete": ah-discrete,
            "symmetric_router_minus_mixing": ah-mix,
            "symmetric_router_minus_true_task": ah-true,
            "symmetric_router_minus_predicted_task": ah-pred,
            "mixing_minus_discrete": mix-discrete,
            "true_task_minus_mixing": true-mix,
            "predicted_task_minus_mixing": pred-mix,
        }
        assert np.isclose(row["router_minus_discrete"],
                          row["router_minus_true_task"]
                          + row["true_task_minus_mixing"]
                          + row["mixing_minus_discrete"])
        rows.append(row)
    assert rows
    return {
        "split_seed": int(cell["split_seed"]), "head_seed": int(cell["head_seed"]),
        "n_budgets": len(rows),
        "median": {m: float(np.median([r[m] for r in rows])) for m in METRICS},
        "mean": {m: float(np.mean([r[m] for r in rows])) for m in METRICS},
        "rows": rows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path(__file__).with_name(
        "baseline_ladder_results.json"))
    args = ap.parse_args()
    out = {"protocol": {
        "training": "none; re-score existing EC2 prediction caches",
        "pools": ["LRB", "RB"], "split_seeds": SPLITS,
        "filter": "all saved deduplicated lambda budget rows; no gain threshold",
        "budget": "same within each row, router operating costs",
        "frontier": "retrospective; deployment mixture selection requires validation",
        "uncertainty": "approximate repeated-holdout correction; heads averaged within split",
        "scope": "native partitions; not official Li or Bench-CoE reproduction",
    }, "results": {}}
    for pool in ("LRB", "RB"):
        data = SSH.load_pool(pool)
        for method in ("head", "prox", "shnitzer", "avengers"):
            source, prediction_root, cell_key, n_heads = inputs(pool, method)
            path = ROOT/source
            result = json.loads(path.read_text())
            tf = result["protocol"]["train_fraction"]
            scored = []
            by_split = defaultdict(list)
            for c in result[cell_key]:
                sp, hd = int(c["split_seed"]), int(c["head_seed"])
                pf = ROOT/prediction_root/f"split_{sp}_head_{hd}.npz"
                sc = score_cell(data, c, pf, tf)
                scored.append(sc)
                by_split[sp].append(sc)
            assert sorted(by_split) == SPLITS
            assert all(len(cells) == n_heads for cells in by_split.values())
            aggregate = {}
            for stat in ("median", "mean"):
                aggregate[stat] = {
                    m: corrected([np.mean([c[stat][m] for c in by_split[s]])
                                  for s in SPLITS], tf) for m in METRICS
                }
            out["results"][f"{pool}/{method}"] = {
                "source": source,
                "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "train_fraction": tf, "n_splits": 8, "n_heads_per_split": n_heads,
                "aggregate": aggregate, "cells": scored,
            }
            a = aggregate["median"]
            print(pool, method, "median raw ladder:",
                  [round(a[m]["mean"], 3) for m in METRICS[:4]], "symmetric:",
                  [round(a[m]["mean"], 3) for m in METRICS[4:8]], flush=True)
    args.out.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print("Saved", args.out)


if __name__ == "__main__":
    main()
