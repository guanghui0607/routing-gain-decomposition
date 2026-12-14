"""Recompute the three LLMRouterBench comparisons in the abstract from predictions."""
from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from budget_thirds_8x3 import ROUTING, EXP, _load_jsonl, _score_tables, budget_rows, upper_hull, hull_at


def main():
    data = ROUTING / "baselines/AvengersPro/data/seed42_split0.7"
    rows = _load_jsonl(data / "train.jsonl") + _load_jsonl(data / "test.jsonl")
    caches = EXP / "p1_trainfit_multiview/results_ec2/FULL/predictions/LRB/trainfit_multiview_pca96"
    with np.load(caches / "split_1001_head_0.npz") as first:
        models = first["model_names"].tolist()
    scores, _, labels = _score_tables(rows, models)
    scores = np.nan_to_num(scores, nan=0.0)
    labels = np.asarray(labels)

    split_means = []
    for split in range(1001, 1009):
        seed_medians = []
        for seed in range(3):
            with np.load(caches / f"split_{split}_head_{seed}.npz") as cache:
                assert models == cache["model_names"].tolist()
                test = cache["test_indices"]
                prices = cache["model_costs"].astype(float)
                predictions = np.nan_to_num(cache["predictions"], nan=0.0)
            tasks = labels[test]
            test_scores = scores[test]
            accuracy = 100 * np.mean([test_scores[tasks == task].mean(axis=0, dtype=np.float64)
                                      for task in np.unique(tasks)], axis=0)
            mixture = upper_hull([*zip(prices, accuracy), (0, 0)])
            gains = []
            for cost, over_mix, over_task, _ in budget_rows("LRB", scores, labels, test, predictions, prices):
                affordable = accuracy[prices <= cost + 1e-9].max()
                over_single = over_mix + hull_at(mixture, cost) - affordable
                gains.append((over_single, over_mix, over_task))
            seed_medians.append(np.median(gains, axis=0))
        split_means.append(np.mean(seed_medians, axis=0))
    overall = np.mean(split_means, axis=0)
    for label, gain in zip(("Single model", "Fixed mixture", "Task policy"), overall):
        print(f"{label}: {gain:+.2f} pp")


if __name__ == "__main__":
    main()
