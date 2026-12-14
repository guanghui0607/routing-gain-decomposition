#!/usr/bin/env python3
"""Gold-task sensitivity on the exact matched-budget hull.

For each stratified train/test redraw this experiment trains:

1. the paper's query router head; and
2. a stage-1 native-task classifier on the same cached MiniLM features.

It then constructs two exact randomized policy hulls:

* TPOL: the test query is handed its true task label and uses that task's
  train-selected cost/accuracy trade-off;
* TSTAGE: the task label is predicted out of sample, and every
  (true task, predicted task) cell uses the predicted task's train-selected
  trade-off. Misclassification is therefore charged on the queries it affects.

Both hulls are read at every realized router budget. Head seeds are averaged
within a split; uncertainty is computed from independent split means.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer


REPO = Path(__file__).resolve().parents[3]
SEED_SPLIT_DIR = REPO / "experiments" / "p1_seed_split_hull" / "scripts"
DECOMP = REPO / "routing" / "llmrouterbench" / "decomp"
sys.path.insert(0, str(SEED_SPLIT_DIR))
sys.path.insert(0, str(DECOMP))

import seed_split_hull as SSH  # noqa: E402
import multisplit_headline as MH  # noqa: E402
from exact_hull_decomp import hull_at, macro, sweep_exact, upper_hull  # noqa: E402


SUPPORTED_POOLS = tuple(sorted(SSH.POOLS))


def task_accuracy(true: np.ndarray, pred: np.ndarray) -> dict:
    labels = sorted(set(true.tolist()))
    per_task = {
        label: float(np.mean(pred[true == label] == label)) for label in labels
    }
    return {
        "micro": float(np.mean(pred == true)),
        "macro": float(np.mean(list(per_task.values()))),
        "per_task": per_task,
    }


def build_policy_hulls(
    scores_train: np.ndarray,
    labels_train: np.ndarray,
    scores_test: np.ndarray,
    labels_test: np.ndarray,
    predicted_test: np.ndarray,
    costs: np.ndarray,
):
    """Return BS, true-task, and predicted-task exact hulls."""
    n_test, n_models = scores_test.shape
    tasks = sorted(set(labels_test.tolist()))
    n_by_task = {task: int(np.sum(labels_test == task)) for task in tasks}
    n_tasks = len(tasks)

    train_selector = {
        task: scores_train[labels_train == task].mean(0)
        for task in sorted(set(labels_train.tolist()))
        if np.any(labels_train == task)
    }
    missing_predictions = sorted(set(predicted_test.tolist()) - set(train_selector))
    if missing_predictions:
        raise RuntimeError(
            "Stage-1 predicted labels without a train policy: "
            f"{missing_predictions}"
        )

    true_groups = []
    predicted_groups = []
    for task in tasks:
        true_mask = labels_test == task
        n_task = n_by_task[task]
        weight = n_tasks * n_task / n_test
        task_eval = scores_test[true_mask].mean(0)
        selector = train_selector.get(task)
        if selector is None:
            raise RuntimeError(f"No train examples for test task {task!r}")
        true_groups.append(
            {
                "ds": task,
                "k": n_task,
                "w": weight,
                "ev": task_eval,
                "sel": selector,
            }
        )

        for predicted_task in sorted(set(predicted_test[true_mask].tolist())):
            cell = true_mask & (predicted_test == predicted_task)
            predicted_groups.append(
                {
                    "ds": task,
                    "k": int(cell.sum()),
                    "w": weight,
                    "ev": scores_test[cell].mean(0),
                    "sel": train_selector[predicted_task],
                }
            )

    best_single_points = [
        (float(costs[j]), macro(scores_test[:, j], labels_test, tasks))
        for j in range(n_models)
    ]
    best_single = upper_hull(best_single_points + [(0.0, 0.0)])
    true_task = upper_hull(
        sweep_exact(
            true_groups, costs, n_by_task, tasks, n_test
        )[0]
        + best_single_points
    )
    predicted_task = upper_hull(
        sweep_exact(
            predicted_groups, costs, n_by_task, tasks, n_test
        )[0]
        + best_single_points
    )
    return best_single, true_task, predicted_task


def summarize_rows(rows: list[dict]) -> dict | None:
    if not rows:
        return None
    fields = (
        "router_gain",
        "true_task_gain",
        "predicted_task_gain",
        "predicted_minus_true",
        "router_minus_true",
        "router_minus_predicted",
        "true_task_share",
        "predicted_task_share",
    )
    result = {"n_cells": len(rows)}
    for field in fields:
        values = np.asarray([row[field] for row in rows], dtype=float)
        result[field] = float(np.median(values))
        result[f"{field}_range"] = [
            float(np.min(values)),
            float(np.max(values)),
        ]
    return result


def evaluate_head(
    scores_test: np.ndarray,
    labels_test: np.ndarray,
    predictions: np.ndarray,
    costs: np.ndarray,
    hulls,
) -> dict:
    best_single, true_task, predicted_task = hulls
    n_test = len(scores_test)
    tasks = sorted(set(labels_test.tolist()))
    cost_table = np.tile(costs, (n_test, 1))
    rows = []
    seen = set()
    for lam in MH.LAMS:
        route = (predictions - lam * cost_table).argmax(1)
        realized_cost = float(cost_table[np.arange(n_test), route].mean())
        router_accuracy = macro(
            scores_test[np.arange(n_test), route], labels_test, tasks
        )
        best_single_accuracy = hull_at(best_single, realized_cost)
        true_task_accuracy = hull_at(true_task, realized_cost)
        predicted_task_accuracy = hull_at(predicted_task, realized_cost)
        key = (round(realized_cost, 4), round(router_accuracy, 2))
        if key in seen:
            continue
        seen.add(key)
        router_gain = router_accuracy - best_single_accuracy
        true_gain = true_task_accuracy - best_single_accuracy
        predicted_gain = predicted_task_accuracy - best_single_accuracy
        rows.append(
            {
                "lambda": float(lam),
                "cost": realized_cost,
                "best_single_accuracy": best_single_accuracy,
                "router_accuracy": router_accuracy,
                "true_task_accuracy": true_task_accuracy,
                "predicted_task_accuracy": predicted_task_accuracy,
                "router_gain": router_gain,
                "true_task_gain": true_gain,
                "predicted_task_gain": predicted_gain,
                "predicted_minus_true": (
                    predicted_task_accuracy - true_task_accuracy
                ),
                "router_minus_true": (
                    router_accuracy - true_task_accuracy
                ),
                "router_minus_predicted": (
                    router_accuracy - predicted_task_accuracy
                ),
                "true_task_share": (
                    100.0 * true_gain / router_gain
                    if abs(router_gain) > 1e-12
                    else float("nan")
                ),
                "predicted_task_share": (
                    100.0 * predicted_gain / router_gain
                    if abs(router_gain) > 1e-12
                    else float("nan")
                ),
            }
        )
    gain_rows = [row for row in rows if row["router_gain"] >= 1.0]
    return {
        "all_budget_rows": rows,
        "summary_all": summarize_rows(rows),
        "summary_gain_ge_1pp": summarize_rows(gain_rows),
    }


def percentile_interval(
    values: np.ndarray, seed: int, repetitions: int
) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.RandomState(seed)
    draws = rng.choice(
        values, size=(repetitions, len(values)), replace=True
    ).mean(1)
    return [
        float(np.percentile(draws, 2.5)),
        float(np.percentile(draws, 97.5)),
    ]


def t_interval(values: np.ndarray) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    try:
        from scipy.stats import t

        critical = float(t.ppf(0.975, len(values) - 1))
    except ImportError:
        critical = 2.365 if len(values) >= 8 else 2.571
    mean = float(values.mean())
    half = critical * float(values.std(ddof=1)) / math.sqrt(len(values))
    return [mean - half, mean + half]


def aggregate(cells: list[dict], key: str, bootstrap_seed: int, repetitions: int):
    """Average heads within split, then summarize the split means."""
    by_split: dict[int, list[dict]] = {}
    for cell in cells:
        by_split.setdefault(cell["split_seed"], []).append(cell)

    metric_names = (
        "router_gain",
        "true_task_gain",
        "predicted_task_gain",
        "predicted_minus_true",
        "router_minus_true",
        "router_minus_predicted",
        "true_task_share",
        "predicted_task_share",
    )
    split_rows = []
    for split_seed in sorted(by_split):
        members = by_split[split_seed]
        summaries = [member[key] for member in members if member[key] is not None]
        if not summaries:
            continue
        row = {
            "split_seed": split_seed,
            "n_head_seeds": len(summaries),
        }
        for metric in metric_names:
            row[metric] = float(np.mean([item[metric] for item in summaries]))
        split_rows.append(row)

    output = {
        "unit_of_independence": "train_test_split",
        "head_seeds_averaged_within_split": True,
        "split_summaries": split_rows,
        "n_splits": len(split_rows),
    }
    for metric in metric_names:
        values = np.asarray([row[metric] for row in split_rows], dtype=float)
        finite = values[np.isfinite(values)]
        if not len(finite):
            continue
        output[metric] = {
            "mean": float(finite.mean()),
            "median": float(np.median(finite)),
            "split_sd": float(finite.std(ddof=1)) if len(finite) > 1 else 0.0,
            "range": [float(finite.min()), float(finite.max())],
            "bootstrap_95_ci_for_mean": percentile_interval(
                finite, bootstrap_seed, repetitions
            ),
            "t_95_ci_for_mean": t_interval(finite),
        }
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=SUPPORTED_POOLS, required=True)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--head-seeds", type=int, default=3)
    parser.add_argument("--split-seed-base", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260831)
    parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
    parser.add_argument(
        "--prediction-root",
        type=Path,
        default=None,
        help="Optional directory containing canonical "
        "split_<split>_head_<head>.npz router predictions. When supplied, "
        "the task audit is exactly paired to those fitted routers.",
    )
    parser.add_argument(
        "--task-feature-path",
        type=Path,
        default=None,
        help="Optional repository-relative feature cache for stage 1. "
        "The router predictions remain those in --prediction-root.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(
            REPO / "experiments" / "p1_predicted_task_hull" / "results"
        ),
    )
    args = parser.parse_args()
    if args.draws < 1 or args.head_seeds < 1:
        raise SystemExit("--draws and --head-seeds must be positive")

    config = SSH.POOLS[args.pool]
    feature_label = config["default_features"][0]
    feature_config = config["features"][feature_label]
    pool = SSH.load_pool(args.pool)
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    feature_path = (
        args.task_feature_path
        if args.task_feature_path is not None
        else Path(feature_config["path"])
    )
    if not feature_path.is_absolute():
        feature_path = REPO / feature_path
    features = np.load(feature_path).astype(np.float32)
    if len(features) != n_total:
        raise SystemExit(
            f"{args.pool}: feature rows {len(features)} != data rows {n_total}"
        )
    features = Normalizer("l2").fit_transform(features).astype(np.float32)

    split_seeds = [
        args.split_seed_base + i for i in range(1, args.draws + 1)
    ]
    cells = []
    split_task_metrics = []
    for split_seed in split_seeds:
        train_idx, test_idx = SSH.stratified_split(
            pool["labels"], train_fraction, split_seed
        )
        labels_train = pool["labels"][train_idx]
        labels_test = pool["labels"][test_idx]
        classifier = LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs"
        )
        classifier.fit(features[train_idx], labels_train)
        predicted_task = classifier.predict(features[test_idx])
        task_metrics = task_accuracy(labels_test, predicted_task)
        split_task_metrics.append(
            {
                "split_seed": split_seed,
                "n_train": int(len(train_idx)),
                "n_test": int(len(test_idx)),
                **task_metrics,
            }
        )
        print(
            f"{args.pool} split={split_seed}: task accuracy "
            f"micro={100 * task_metrics['micro']:.1f}% "
            f"macro={100 * task_metrics['macro']:.1f}%",
            flush=True,
        )

        hulls = build_policy_hulls(
            pool["scores"][train_idx],
            labels_train,
            pool["scores"][test_idx],
            labels_test,
            predicted_task,
            pool["costs"],
        )
        for head_seed in range(args.head_seeds):
            if args.prediction_root is not None:
                prediction_file = args.prediction_root / (
                    f"split_{split_seed}_head_{head_seed}.npz"
                )
                saved = np.load(prediction_file, allow_pickle=False)
                if not np.array_equal(
                    np.asarray(saved["test_indices"], dtype=int), test_idx
                ):
                    raise RuntimeError(
                        f"{prediction_file}: test indices do not match "
                        f"split {split_seed}"
                    )
                if [str(x) for x in saved["model_names"]] != pool["models"]:
                    raise RuntimeError(
                        f"{prediction_file}: model order does not match"
                    )
                if not np.allclose(
                    np.asarray(saved["model_costs"], dtype=float),
                    pool["costs"],
                    atol=1e-12,
                ):
                    raise RuntimeError(
                        f"{prediction_file}: model costs do not match"
                    )
                router_predictions = np.asarray(
                    saved["predictions"], dtype=float
                )
            else:
                router_predictions = MH.train_head(
                    features[train_idx],
                    features[test_idx],
                    pool["scores"][train_idx],
                    pool["valid"][train_idx],
                    head_seed,
                )
            evaluation = evaluate_head(
                pool["scores"][test_idx],
                labels_test,
                router_predictions,
                pool["costs"],
                hulls,
            )
            cell = {
                "split_seed": split_seed,
                "head_seed": head_seed,
                "summary_all": evaluation["summary_all"],
                "summary_gain_ge_1pp": evaluation["summary_gain_ge_1pp"],
                "budget_rows": evaluation["all_budget_rows"],
            }
            cells.append(cell)
            headline = (
                evaluation["summary_gain_ge_1pp"]
                or evaluation["summary_all"]
            )
            print(
                f"  head={head_seed}: predicted-true "
                f"{headline['predicted_minus_true']:+.2f}pp; "
                f"router-predicted "
                f"{headline['router_minus_predicted']:+.2f}pp",
                flush=True,
            )

    task_micro = np.asarray(
        [row["micro"] for row in split_task_metrics], dtype=float
    )
    task_macro = np.asarray(
        [row["macro"] for row in split_task_metrics], dtype=float
    )
    output = {
        "protocol": {
            "pool": args.pool,
            "accounting": "exact_randomized_mixing_hull",
            "task_classifier": (
                "LogisticRegression(C=1, lbfgs) on L2-normalized MiniLM"
            ),
            "task_classifier_fit": "train split only",
            "task_policy_selection": "train split only",
            "predicted_policy_groups": "(true task, predicted task) cells",
            "evaluation_budgets": "query-router realized costs",
            "draws": args.draws,
            "head_seeds_per_draw": args.head_seeds,
            "split_seeds": split_seeds,
            "head_seeds": list(range(args.head_seeds)),
            "train_fraction": train_fraction,
            "stratification": "native_dataset",
            "feature_label": feature_label,
            "feature_source": str(
                feature_path.relative_to(REPO)
                if feature_path.is_relative_to(REPO)
                else feature_path
            ),
            "bootstrap_seed": args.bootstrap_seed,
            "bootstrap_repetitions": args.bootstrap_repetitions,
            "router_prediction_source": (
                str(args.prediction_root)
                if args.prediction_root is not None
                else "refit_in_this_run"
            ),
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": MH.torch.__version__,
        },
        "pool": {
            "N": n_total,
            "M": len(pool["models"]),
            "D": len(set(pool["labels"])),
        },
        "task_prediction": {
            "split_rows": split_task_metrics,
            "micro_mean": float(task_micro.mean()),
            "micro_range": [float(task_micro.min()), float(task_micro.max())],
            "micro_bootstrap_95_ci": percentile_interval(
                task_micro, args.bootstrap_seed + 1, args.bootstrap_repetitions
            ),
            "macro_mean": float(task_macro.mean()),
            "macro_range": [float(task_macro.min()), float(task_macro.max())],
            "macro_bootstrap_95_ci": percentile_interval(
                task_macro, args.bootstrap_seed + 2, args.bootstrap_repetitions
            ),
        },
        "cells": cells,
        "aggregate_all_budgets": aggregate(
            cells,
            "summary_all",
            args.bootstrap_seed + 3,
            args.bootstrap_repetitions,
        ),
        "aggregate_router_gain_ge_1pp": aggregate(
            cells,
            "summary_gain_ge_1pp",
            args.bootstrap_seed + 4,
            args.bootstrap_repetitions,
        ),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / f"predicted_task_hull_{args.pool}.json"
    destination.write_text(
        json.dumps(output, indent=2, default=SSH.serializable) + "\n"
    )
    print(f"wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
