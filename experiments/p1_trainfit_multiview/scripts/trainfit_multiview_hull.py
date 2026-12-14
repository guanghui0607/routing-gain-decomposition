#!/usr/bin/env python3
"""Leak-free seven-view PCA-96 × split × seed exact-hull audit.

Unlike the previous leak-free arm, this keeps the rich seven-encoder router
representation.  For every train/test redraw it fits the standardizer and
PCA-96 on training queries only, transforms that split's test queries, trains
three router heads, and evaluates both the true-task and out-of-split
predicted-task comparators on the exact randomized mixing hull.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer, StandardScaler


REPO = Path(__file__).resolve().parents[3]
SEED_SPLIT = REPO / "experiments" / "p1_seed_split_hull" / "scripts"
PREDICTED_TASK = REPO / "experiments" / "p1_predicted_task_hull" / "scripts"
sys.path.insert(0, str(SEED_SPLIT))
sys.path.insert(0, str(PREDICTED_TASK))

import seed_split_hull as SSH  # noqa: E402
import predicted_task_hull as PTH  # noqa: E402


EXPECTED_COMPONENTS = {
    "e5_mistral": 4096,
    "bge_large": 1024,
    "mini_lm": 384,
    "mpnet_base": 768,
    "nomic_v1p5": 768,
    "bge_m3": 1024,
    "ml_e5_large": 1024,
}


def parse_overrides(items: list[str] | None) -> dict[str, Path]:
    overrides = {}
    for item in items or []:
        if "=" not in item:
            raise RuntimeError(
                f"Invalid --component {item!r}; expected NAME=PATH"
            )
        name, raw_path = item.split("=", 1)
        if name not in EXPECTED_COMPONENTS:
            raise RuntimeError(f"Unknown component name {name!r}")
        overrides[name] = Path(raw_path)
    return overrides


def load_components(
    component_dir: Path,
    allow_partial: bool,
    overrides: dict[str, Path],
):
    names = list(EXPECTED_COMPONENTS)
    paths = {
        name: overrides.get(name, component_dir / f"{name}.npy")
        for name in names
    }
    present = [name for name in names if paths[name].exists()]
    if not allow_partial and present != names:
        missing = sorted(set(names) - set(present))
        raise RuntimeError(f"Missing seven-view component(s): {missing}")
    if not present:
        raise RuntimeError(f"No component matrices found under {component_dir}")

    matrices = []
    records = []
    n_rows = None
    for name in present:
        path = paths[name]
        matrix = np.load(path).astype(np.float32)
        expected_dim = EXPECTED_COMPONENTS[name]
        if matrix.ndim != 2 or matrix.shape[1] != expected_dim:
            raise RuntimeError(
                f"{path}: shape {matrix.shape}, expected (*,{expected_dim})"
            )
        if n_rows is None:
            n_rows = len(matrix)
        elif len(matrix) != n_rows:
            raise RuntimeError(f"{path}: row count differs from earlier views")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        matrix = matrix / np.maximum(norms, 1e-12)
        matrices.append(matrix.astype(np.float32))
        records.append({"name": name, "path": str(path), "dim": expected_dim})
    return np.hstack(matrices).astype(np.float32), records


def fit_projection(raw: np.ndarray, train_idx: np.ndarray, test_idx: np.ndarray):
    scaler = StandardScaler(copy=True)
    train_scaled = scaler.fit_transform(raw[train_idx]).astype(np.float32)
    test_scaled = scaler.transform(raw[test_idx]).astype(np.float32)
    pca = PCA(
        n_components=96,
        svd_solver="randomized",
        random_state=0,
        iterated_power=7,
    )
    train_projected = pca.fit_transform(train_scaled).astype(np.float32)
    test_projected = pca.transform(test_scaled).astype(np.float32)
    return train_projected, test_projected, {
        "fit_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "input_dim": int(raw.shape[1]),
        "output_dim": 96,
        "explained_variance_ratio": float(
            pca.explained_variance_ratio_.sum()
        ),
        "scaler_fit": "train_only",
        "pca_fit": "train_only",
        "pca_solver": "randomized",
        "pca_random_state": 0,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--component-dir",
        type=Path,
        default=REPO
        / "experiments/p1_trainfit_multiview/results/components",
    )
    parser.add_argument(
        "--task-feature-path",
        type=Path,
        default=REPO / "routing_artifacts/ec2_minilm_384d.npy",
    )
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--head-seeds", type=int, default=3)
    parser.add_argument("--split-seed-base", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260831)
    parser.add_argument("--bootstrap-repetitions", type=int, default=20000)
    parser.add_argument(
        "--component",
        action="append",
        help="Optional NAME=PATH override; useful for smoke tests.",
    )
    parser.add_argument(
        "--allow-partial-components",
        action="store_true",
        help="Smoke-test only; a paper result must use all seven components.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO / "experiments/p1_trainfit_multiview/results/full",
    )
    args = parser.parse_args()

    pool = SSH.load_pool("LRB")
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    raw, components = load_components(
        args.component_dir,
        args.allow_partial_components,
        parse_overrides(args.component),
    )
    if len(raw) != n_total:
        raise RuntimeError(f"Raw feature rows {len(raw)} != LRB rows {n_total}")
    if not args.allow_partial_components and raw.shape[1] != 9088:
        raise RuntimeError(f"Seven-view dimension {raw.shape[1]} != 9088")

    task_features = np.load(args.task_feature_path).astype(np.float32)
    if len(task_features) != n_total:
        raise RuntimeError("Task-classifier feature row mismatch")
    task_features = Normalizer("l2").fit_transform(task_features).astype(
        np.float32
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    prediction_dir = (
        args.out_dir / "predictions/LRB/trainfit_multiview_pca96"
    )
    exact_cells = []
    predicted_cells = []
    task_rows = []
    projection_rows = []
    split_seeds = [
        args.split_seed_base + i for i in range(1, args.draws + 1)
    ]

    for split_seed in split_seeds:
        train_idx, test_idx = SSH.stratified_split(
            pool["labels"], train_fraction, split_seed
        )
        train_projected, test_projected, projection = fit_projection(
            raw, train_idx, test_idx
        )
        projection["split_seed"] = split_seed
        projection_rows.append(projection)
        print(
            f"split={split_seed}: train-only PCA EV="
            f"{projection['explained_variance_ratio']:.4f}",
            flush=True,
        )

        classifier = LogisticRegression(
            C=1.0, max_iter=2000, solver="lbfgs"
        )
        classifier.fit(task_features[train_idx], pool["labels"][train_idx])
        predicted_task = classifier.predict(task_features[test_idx])
        task_metric = PTH.task_accuracy(
            pool["labels"][test_idx], predicted_task
        )
        task_rows.append({"split_seed": split_seed, **task_metric})
        hulls = PTH.build_policy_hulls(
            pool["scores"][train_idx],
            pool["labels"][train_idx],
            pool["scores"][test_idx],
            pool["labels"][test_idx],
            predicted_task,
            pool["costs"],
        )

        split_features = np.empty((n_total, 96), dtype=np.float32)
        split_features[train_idx] = train_projected
        split_features[test_idx] = test_projected
        for head_seed in range(args.head_seeds):
            exact = SSH.run_cell(
                pool,
                split_features,
                train_idx,
                test_idx,
                split_seed,
                head_seed,
                prediction_dir,
            )
            exact_cells.append(exact)
            saved = np.load(REPO / exact["prediction_file"], allow_pickle=False)
            predictions = np.asarray(saved["predictions"], dtype=float)
            evaluation = PTH.evaluate_head(
                pool["scores"][test_idx],
                pool["labels"][test_idx],
                predictions,
                pool["costs"],
                hulls,
            )
            predicted_cells.append(
                {
                    "split_seed": split_seed,
                    "head_seed": head_seed,
                    "summary_all": evaluation["summary_all"],
                    "summary_gain_ge_1pp": evaluation[
                        "summary_gain_ge_1pp"
                    ],
                    "budget_rows": evaluation["all_budget_rows"],
                }
            )
            headline = evaluation["summary_all"]
            print(
                f"  head={head_seed}: router-true="
                f"{headline['router_minus_true']:+.3f}pp; "
                f"router-predicted="
                f"{headline['router_minus_predicted']:+.3f}pp",
                flush=True,
            )

    output = {
        "protocol": {
            "pool": "LRB",
            "representation": "seven_view_train_standardized_train_pca96",
            "component_count": len(components),
            "input_dim": int(raw.shape[1]),
            "draws": args.draws,
            "head_seeds_per_draw": args.head_seeds,
            "split_seeds": split_seeds,
            "head_seeds": list(range(args.head_seeds)),
            "train_fraction": train_fraction,
            "stratification": "native_dataset",
            "accounting": "exact_randomized_mixing_hull",
            "budget_aggregation": "all retained exact-hull lambda points",
            "task_comparator": "out_of_split_predicted_task",
            "task_classifier_features": str(args.task_feature_path),
        },
        "runtime": {
            "python": platform.python_version(),
            "numpy": np.__version__,
        },
        "components": components,
        "projection_by_split": projection_rows,
        "task_prediction_by_split": task_rows,
        "exact_true_task_cells": exact_cells,
        "predicted_task_cells": predicted_cells,
        "aggregate_true_task": SSH.summarize(
            exact_cells, args.bootstrap_seed
        ),
        "aggregate_predicted_task_all_budgets": PTH.aggregate(
            predicted_cells,
            "summary_all",
            args.bootstrap_seed + 1,
            args.bootstrap_repetitions,
        ),
        "aggregate_predicted_task_gain_ge_1pp": PTH.aggregate(
            predicted_cells,
            "summary_gain_ge_1pp",
            args.bootstrap_seed + 2,
            args.bootstrap_repetitions,
        ),
    }
    destination = args.out_dir / "trainfit_multiview_hull_LRB.json"
    destination.write_text(
        json.dumps(output, indent=2, default=SSH.serializable) + "\n"
    )
    primary = output["aggregate_predicted_task_all_budgets"][
        "router_minus_predicted"
    ]
    print(
        f"PRIMARY router-predicted={primary['mean']:+.3f}pp "
        f"CI={primary['bootstrap_95_ci_for_mean']}",
        flush=True,
    )
    print(f"wrote {destination}", flush=True)


if __name__ == "__main__":
    main()
