#!/usr/bin/env python3
"""Holm correction for the train-refit taxonomy sensitivity family."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scipy.stats import t as student_t


POOLS = ("LRB", "RB", "FUSION", "SPROUT")
ARMS = ("head", "ridge")
KS = ("10", "30")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-root",
        type=Path,
        default=Path("experiments/p1_published_routers_8x3/results"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "experiments/p1_published_routers_8x3/results/"
            "granularity_multiplicity.json"
        ),
    )
    args = parser.parse_args()

    rows = []
    for pool in POOLS:
        for arm in ARMS:
            source = args.results_root / f"{pool}_repartition_{arm}" / "repartition.json"
            artifact = json.loads(source.read_text())
            for k in KS:
                summary = artifact["by_k"][k]["nadeau_bengio"]
                mean = float(summary["mean_pp"])
                se = float(summary["corrected_se_pp"])
                statistic = mean / se
                p_value = float(2 * student_t.sf(abs(statistic), df=7))
                rows.append(
                    {
                        "pool": pool,
                        "arm": arm,
                        "k": int(k),
                        "mean_pp": mean,
                        "corrected_se_pp": se,
                        "t7": statistic,
                        "p_two_sided": p_value,
                        "source": str(source),
                    }
                )

    order = sorted(range(len(rows)), key=lambda i: rows[i]["p_two_sided"])
    running = 0.0
    family_size = len(rows)
    for rank, index in enumerate(order):
        adjusted = min(1.0, (family_size - rank) * rows[index]["p_two_sided"])
        running = max(running, adjusted)
        rows[index]["p_holm"] = running
        rows[index]["reject_holm_0p05"] = running <= 0.05

    output = {
        "family": "4 pools x 2 router arms x 2 prespecified K values",
        "family_size": family_size,
        "test": "two-sided t7 using the Nadeau-Bengio corrected standard error",
        "correction": "Holm family-wise error control",
        "alpha": 0.05,
        "rows": sorted(rows, key=lambda r: (r["pool"], r["arm"], r["k"])),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    main()
