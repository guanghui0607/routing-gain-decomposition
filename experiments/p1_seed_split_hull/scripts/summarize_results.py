#!/usr/bin/env python3
"""Build a compact cross-pool summary from completed exact-hull runs."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results_ec2"
SPECS = [
    ("LRB", "shipped_pca96", "LRB/LRB_seed_split_exact_hull.json"),
    ("LRB", "raw_minilm384", "LRB/LRB_seed_split_exact_hull.json"),
    ("RB", "raw_minilm384", "RB/RB_seed_split_exact_hull.json"),
    ("FusionBench", "raw_minilm384", "FUSION/FUSION_seed_split_exact_hull.json"),
    ("SPROUT", "raw_minilm384", "SPROUT/SPROUT_seed_split_exact_hull.json"),
]


def main():
    rows = []
    for display_pool, feature, relative in SPECS:
        data = json.loads((RESULTS / relative).read_text())
        result = data["features"][feature]
        summary = result["redraw_summary"]
        split_rows = summary["split_summaries"]
        rows.append(
            {
                "pool": display_pool,
                "feature": feature,
                "leakage": result["leakage"],
                "n_splits": summary["n_splits"],
                "head_seeds_per_split": data["protocol"]["head_seeds_per_draw"],
                "residual_mean_pp": summary["residual_mean"],
                "residual_median_pp": summary["residual_median"],
                "residual_95_bootstrap_ci_pp": summary[
                    "residual_95_bootstrap_ci"
                ],
                "residual_split_sd_pp": summary["residual_split_sd"],
                "residual_range_pp": summary["residual_range"],
                "negative_splits": summary["n_negative_splits"],
                "gain_mean_pp": float(
                    np.mean([x["gain_mean_over_heads"] for x in split_rows])
                ),
                "room_mean_pp": float(
                    np.mean([x["room_mean_over_heads"] for x in split_rows])
                ),
            }
        )

    output = {
        "estimand": (
            "For each split, mean over three independently trained heads of "
            "the median exact-hull residual across retained router operating "
            "points; then mean and split bootstrap over eight fresh splits."
        ),
        "rows": rows,
    }
    (RESULTS / "summary.json").write_text(json.dumps(output, indent=1) + "\n")

    latex = [
        r"\begin{tabular}{llrrrr}",
        r"\toprule",
        r"pool & features & residual & 95\% split CI & neg.\ splits & room \\",
        r"\midrule",
    ]
    labels = {
        ("LRB", "shipped_pca96"): r"LRB & PCA-$96^\dagger$",
        ("LRB", "raw_minilm384"): r"LRB & MiniLM-$384$",
        ("RB", "raw_minilm384"): r"RB & MiniLM-$384$",
        ("FusionBench", "raw_minilm384"): r"FusionBench & MiniLM-$384$",
        ("SPROUT", "raw_minilm384"): r"SPROUT & MiniLM-$384$",
    }
    for row in rows:
        lo, hi = row["residual_95_bootstrap_ci_pp"]
        prefix = labels[(row["pool"], row["feature"])]
        latex.append(
            f"{prefix} & ${row['residual_mean_pp']:+.2f}$ & "
            f"$[{lo:+.2f},{hi:+.2f}]$ & "
            f"${row['negative_splits']}/{row['n_splits']}$ & "
            f"${row['room_mean_pp']:.1f}$ \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}", ""])
    (RESULTS / "summary_table.tex").write_text("\n".join(latex))
    print(RESULTS / "summary.json")
    print(RESULTS / "summary_table.tex")


if __name__ == "__main__":
    main()
