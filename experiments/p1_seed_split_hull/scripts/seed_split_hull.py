#!/usr/bin/env python3
"""Nested seed-by-split robustness for the exact-hull headline estimand.

This runner differs from the older redraw experiments in four consequential
ways:

1. split seeds and head-training seeds are independent;
2. the comparator is the exact randomized mixing hull (`hull=True`);
3. predictions and all retained budget rows are saved for every fitted cell;
4. uncertainty is computed over split means, after averaging head seeds within
   each split.  Head fits are not treated as independent datasets.

The shipped LRB PCA-96 cache is retained only as an explicitly transductive
contrast.  It was fit on the committed split and therefore is not leak-free
under redraws.  Raw encoder caches have no split-fitted preprocessing and are
the clean alternatives currently available in the repository.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[3]
DECOMP = REPO / "routing" / "llmrouterbench" / "decomp"
ROUTING = REPO / "routing" / "llmrouterbench"
sys.path.insert(0, str(DECOMP))
sys.path.insert(0, str(ROUTING))

from pareto_macro import _load_jsonl, _score_tables  # noqa: E402
import multisplit_headline as MH  # noqa: E402


POOLS = {
    "SPROUT": {
        "split_dir": None,
        "matrix": "baselines/sprout/sprout_matrix.npz",
        "metadata": None,
        "model_source": "matrix_npz",
        "cost_source": "train_mean_per_query_cost",
        "features": {
            "raw_minilm384": {
                "path": "routing_artifacts/sprout_minilm_384d.npy",
                "leakage": "none",
                "transform": "l2_normalized_cache",
            },
        },
        "default_features": ["raw_minilm384"],
    },
    "FUSION": {
        "split_dir": "baselines/FusionBench/data/seed42_split0.7",
        "metadata": None,
        "model_source": "jsonl_records_excluding_think",
        "cost_source": "train_mean_per_query_cost",
        "features": {
            "raw_minilm384": {
                "path": "routing/llmrouterbench/baselines/FusionBench/emb_minilm_l6.npy",
                "leakage": "none",
                "transform": "l2_normalized_cache",
            },
        },
        "default_features": ["raw_minilm384"],
    },
    "LRB": {
        "split_dir": "baselines/AvengersPro/data/seed42_split0.7",
        "metadata": "router_data/supervised_pca96_seed42.p_te.npz",
        "model_source": "metadata_npz",
        "cost_source": "metadata_model_constant",
        "features": {
            "raw_minilm384": {
                "path": "routing_artifacts/minilm_384d.npy",
                "leakage": "none",
                "transform": "identity",
            },
            "raw_titan1024": {
                "path": "routing_artifacts/titan_v2.npy",
                "leakage": "none",
                "transform": "identity",
            },
            "raw_cohere1536": {
                "path": "routing_artifacts/cohere_v4.npy",
                "leakage": "none",
                "transform": "identity",
            },
            "shipped_pca96": {
                "path": "routing_artifacts/pca_sweep_wide/multiview_pca96.npy",
                "leakage": "transductive_under_redraw",
                "transform": "identity",
            },
        },
        "default_features": ["raw_minilm384", "shipped_pca96"],
    },
    "RB": {
        "split_dir": "baselines/RouterBench/data/seed42_split0.7",
        "metadata": "router_data/routerbench/supervised_seed42.p_te.npz",
        "model_source": "metadata_npz",
        "cost_source": "metadata_model_constant",
        "features": {
            "raw_minilm384": {
                "path": "routing_artifacts/routerbench_minilm_384d.npy",
                "leakage": "none",
                "transform": "identity",
            },
        },
        "default_features": ["raw_minilm384"],
    },
}


def stratified_split(labels: np.ndarray, train_fraction: float, seed: int):
    """Return a deterministic split stratified by native dataset."""
    rng = np.random.RandomState(seed)
    train, test = [], []
    for label in sorted(set(labels)):
        idx = np.where(labels == label)[0]
        idx = idx[rng.permutation(len(idx))]
        n_train = int(round(train_fraction * len(idx)))
        train.append(idx[:n_train])
        test.append(idx[n_train:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(test))


def serializable(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(f"Cannot serialize {type(value)}")


def percentile_interval(values: np.ndarray, seed: int, repetitions: int = 20000):
    """Split-level nonparametric bootstrap interval for the mean."""
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.RandomState(seed)
    draws = rng.choice(values, size=(repetitions, len(values)), replace=True).mean(1)
    return [float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))]


def t_interval(values: np.ndarray):
    """Two-sided 95% t interval, using scipy when available."""
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    try:
        from scipy.stats import t

        critical = float(t.ppf(0.975, len(values) - 1))
    except ImportError:
        # Conservative enough for the intended default n=8 (exact: 2.3646).
        critical = 2.365 if len(values) >= 8 else 2.571
    mean = float(values.mean())
    half = critical * float(values.std(ddof=1)) / math.sqrt(len(values))
    return [mean - half, mean + half]


def summarize(cells: list[dict], bootstrap_seed: int):
    """Average heads within split, then summarize independent split means."""
    by_split: dict[int, list[dict]] = {}
    for cell in cells:
        by_split.setdefault(int(cell["split_seed"]), []).append(cell)

    split_rows = []
    for split_seed in sorted(by_split):
        members = by_split[split_seed]
        split_rows.append(
            {
                "split_seed": split_seed,
                "n_head_seeds": len(members),
                "residual_mean_over_heads": float(
                    np.mean([x["summary"]["resid"] for x in members])
                ),
                "gain_mean_over_heads": float(
                    np.mean([x["summary"]["gain"] for x in members])
                ),
                "room_mean_over_heads": float(
                    np.mean([x["summary"]["room"] for x in members])
                ),
            }
        )

    residuals = np.array(
        [x["residual_mean_over_heads"] for x in split_rows], dtype=float
    )
    return {
        "unit_of_independence": "train_test_split",
        "head_seeds_averaged_within_split": True,
        "split_summaries": split_rows,
        "n_splits": len(split_rows),
        "residual_mean": float(residuals.mean()),
        "residual_median": float(np.median(residuals)),
        "residual_split_sd": (
            float(residuals.std(ddof=1)) if len(residuals) > 1 else 0.0
        ),
        "residual_range": [float(residuals.min()), float(residuals.max())],
        "residual_95_bootstrap_ci": percentile_interval(
            residuals, bootstrap_seed
        ),
        "residual_95_t_ci": t_interval(residuals),
        "n_negative_splits": int((residuals < 0).sum()),
    }


def load_pool(pool: str):
    cfg = POOLS[pool]
    if cfg.get("matrix"):
        z = np.load(ROUTING / cfg["matrix"], allow_pickle=False)
        scores_train = np.asarray(z["tr_score"], dtype=float)
        scores_test = np.asarray(z["te_score"], dtype=float)
        labels_train = np.asarray([str(x) for x in z["tr_ds"]])
        labels_test = np.asarray([str(x) for x in z["te_ds"]])
        models = [str(x) for x in z["models"]]
        costs = np.nanmean(np.asarray(z["tr_cost"], dtype=float), axis=0)
        scores_nan = np.vstack([scores_train, scores_test])
        return {
            "n_train": len(scores_train),
            "n_test": len(scores_test),
            "models": models,
            "costs": costs,
            "scores": np.nan_to_num(scores_nan, nan=0.0),
            "valid": (~np.isnan(scores_nan)).astype(np.float32),
            "labels": np.concatenate([labels_train, labels_test]),
        }
    split_dir = ROUTING / cfg["split_dir"]
    train = _load_jsonl(split_dir / "train.jsonl")
    test = _load_jsonl(split_dir / "test.jsonl")
    n_train, n_test = len(train), len(test)

    if cfg["metadata"] is not None:
        z = np.load(ROUTING / cfg["metadata"], allow_pickle=False)
        models = [str(x) for x in z["models"]]
        costs = np.nan_to_num(z["cost_by_m"], nan=0.0)
        scores_train, _, labels_train = _score_tables(train, models)
        scores_test, _, labels_test = _score_tables(test, models)
    else:
        models = [
            name
            for name in train[0]["records"]
            if not str(name).endswith("_think")
        ]
        scores_train, query_costs_train, labels_train = _score_tables(
            train, models
        )
        scores_test, _, labels_test = _score_tables(test, models)
        costs = np.nanmean(query_costs_train, axis=0)
        if not np.isfinite(costs).all():
            raise RuntimeError(f"{pool}: non-finite train-mean model cost")
    scores_nan = np.vstack([scores_train, scores_test])

    return {
        "n_train": n_train,
        "n_test": n_test,
        "models": models,
        "costs": costs,
        "scores": np.nan_to_num(scores_nan, nan=0.0),
        "valid": (~np.isnan(scores_nan)).astype(np.float32),
        "labels": np.array(list(labels_train) + list(labels_test)),
    }


def run_cell(
    pool_data: dict,
    features: np.ndarray,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    split_seed: int,
    head_seed: int,
    prediction_dir: Path,
):
    predictions = MH.train_head(
        features[train_idx],
        features[test_idx],
        pool_data["scores"][train_idx],
        pool_data["valid"][train_idx],
        head_seed,
    )
    rows = MH.decompose(
        pool_data["scores"][train_idx],
        pool_data["labels"][train_idx],
        pool_data["scores"][test_idx],
        pool_data["labels"][test_idx],
        predictions,
        pool_data["costs"],
        hull=True,
        gain_min=-np.inf,
    )
    summary = MH.stats(rows)
    if summary is None:
        raise RuntimeError(
            f"No exact-hull operating point for split={split_seed}, "
            f"head={head_seed}; this indicates an implementation failure"
        )
    gain_rows = [row for row in rows if row["gain"] >= 1.0]
    gain_summary = MH.stats(gain_rows)

    prediction_dir.mkdir(parents=True, exist_ok=True)
    prediction_file = prediction_dir / (
        f"split_{split_seed}_head_{head_seed}.npz"
    )
    np.savez_compressed(
        prediction_file,
        test_indices=test_idx,
        predictions=predictions.astype(np.float32),
        model_names=np.asarray(pool_data["models"]),
        model_costs=pool_data["costs"],
    )
    try:
        prediction_record = str(prediction_file.relative_to(REPO))
    except ValueError:
        prediction_record = str(prediction_file)

    return {
        "split_seed": int(split_seed),
        "head_seed": int(head_seed),
        "n_train": int(len(train_idx)),
        "n_test": int(len(test_idx)),
        "prediction_file": prediction_record,
        "summary": summary,
        "summary_gain_ge_1pp": gain_summary,
        "n_gain_ge_1pp_cells": len(gain_rows),
        "budget_rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", choices=sorted(POOLS), required=True)
    parser.add_argument(
        "--features",
        nargs="+",
        default=None,
        help="Feature labels. Defaults are pool-specific.",
    )
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--head-seeds", type=int, default=3)
    parser.add_argument("--split-seed-base", type=int, default=1000)
    parser.add_argument("--bootstrap-seed", type=int, default=20260829)
    parser.add_argument(
        "--include-committed",
        action="store_true",
        help="Also run the committed split as an alignment gate; exclude it "
        "from the redraw summary.",
    )
    parser.add_argument(
        "--out-dir",
        default=str(REPO / "experiments" / "p1_seed_split_hull" / "results"),
    )
    args = parser.parse_args()

    cfg = POOLS[args.pool]
    selected = args.features or cfg["default_features"]
    unknown = sorted(set(selected) - set(cfg["features"]))
    if unknown:
        raise SystemExit(
            f"Unknown feature(s) for {args.pool}: {unknown}. "
            f"Available: {sorted(cfg['features'])}"
        )

    pool_data = load_pool(args.pool)
    n_total = pool_data["n_train"] + pool_data["n_test"]
    train_fraction = pool_data["n_train"] / n_total
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    output = {
        "protocol": {
            "pool": args.pool,
            "accounting": "exact_randomized_mixing_hull",
            "hull_flag": True,
            "draws": args.draws,
            "head_seeds_per_draw": args.head_seeds,
            "split_seeds": [
                args.split_seed_base + i for i in range(1, args.draws + 1)
            ],
            "head_seeds": list(range(args.head_seeds)),
            "train_fraction": train_fraction,
            "stratification": "native_dataset",
            "model_source": cfg["model_source"],
            "cost_source": cfg["cost_source"],
            "aggregation_budget_filter": "none",
            "gain_ge_1pp_sensitivity": True,
            "lambda_grid": [float(x) for x in MH.LAMS],
            "bootstrap_seed": args.bootstrap_seed,
            "include_committed_alignment_gate": args.include_committed,
        },
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
            "torch": MH.torch.__version__,
        },
        "pool": {
            "N": n_total,
            "M": len(pool_data["models"]),
            "D": len(set(pool_data["labels"])),
        },
        "features": {},
    }

    for feature_label in selected:
        feature_cfg = cfg["features"][feature_label]
        feature_path = REPO / feature_cfg["path"]
        features = np.load(feature_path).astype(np.float32)
        if features.shape[0] != n_total:
            raise SystemExit(
                f"{feature_label}: {features.shape[0]} rows, expected {n_total}; "
                "refusing to truncate"
            )

        print(
            f"\n===== {args.pool}/{feature_label}: N={n_total} "
            f"D={output['pool']['D']} dim={features.shape[1]} "
            f"leakage={feature_cfg['leakage']} =====",
            flush=True,
        )
        feature_out = {
            "dim": int(features.shape[1]),
            "source": feature_cfg["path"],
            "leakage": feature_cfg["leakage"],
            "transform": feature_cfg["transform"],
            "committed_alignment": [],
            "redraw_cells": [],
        }
        prediction_dir = out_dir / "predictions" / args.pool / feature_label

        if args.include_committed:
            committed_train = np.arange(pool_data["n_train"])
            committed_test = np.arange(pool_data["n_train"], n_total)
            for head_seed in range(args.head_seeds):
                cell = run_cell(
                    pool_data,
                    features,
                    committed_train,
                    committed_test,
                    42,
                    head_seed,
                    prediction_dir / "committed",
                )
                feature_out["committed_alignment"].append(cell)
                print(
                    f"  committed head={head_seed}: "
                    f"resid={cell['summary']['resid']:+.3f}pp "
                    f"gain={cell['summary']['gain']:+.3f}pp "
                    f"(gain>=1pp cells={cell['n_gain_ge_1pp_cells']})",
                    flush=True,
                )

        for draw in range(1, args.draws + 1):
            split_seed = args.split_seed_base + draw
            train_idx, test_idx = stratified_split(
                pool_data["labels"], train_fraction, split_seed
            )
            for head_seed in range(args.head_seeds):
                cell = run_cell(
                    pool_data,
                    features,
                    train_idx,
                    test_idx,
                    split_seed,
                    head_seed,
                    prediction_dir,
                )
                feature_out["redraw_cells"].append(cell)
                print(
                    f"  split={split_seed} head={head_seed}: "
                    f"resid={cell['summary']['resid']:+.3f}pp "
                    f"gain={cell['summary']['gain']:+.3f}pp "
                    f"cells={cell['summary']['n_cells']} "
                    f"(gain>=1pp={cell['n_gain_ge_1pp_cells']})",
                    flush=True,
                )

        feature_out["redraw_summary"] = summarize(
            feature_out["redraw_cells"],
            args.bootstrap_seed,
        )
        summary = feature_out["redraw_summary"]
        print(
            f"  => split-averaged residual {summary['residual_mean']:+.3f}pp; "
            f"95% bootstrap CI "
            f"[{summary['residual_95_bootstrap_ci'][0]:+.3f},"
            f"{summary['residual_95_bootstrap_ci'][1]:+.3f}]; "
            f"negative splits {summary['n_negative_splits']}/"
            f"{summary['n_splits']}",
            flush=True,
        )
        output["features"][feature_label] = feature_out

        # Checkpoint after every representation so a long run is recoverable.
        destination = out_dir / f"{args.pool}_seed_split_exact_hull.json"
        destination.write_text(
            json.dumps(output, indent=1, default=serializable) + "\n"
        )
        print(f"  checkpoint -> {destination}", flush=True)


if __name__ == "__main__":
    main()
