#!/usr/bin/env python3
"""Derive summary fields from retained per-budget rows without refitting."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import predicted_task_hull as PTH  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    data = json.loads(args.input.read_text())
    for cell in data["cells"]:
        rows = cell["budget_rows"]
        for row in rows:
            row["router_minus_true"] = (
                row["router_accuracy"] - row["true_task_accuracy"]
            )
        cell["summary_all"] = PTH.summarize_rows(rows)
        cell["summary_gain_ge_1pp"] = PTH.summarize_rows(
            [row for row in rows if row["router_gain"] >= 1.0]
        )

    protocol = data["protocol"]
    seed = int(protocol["bootstrap_seed"])
    repetitions = int(protocol["bootstrap_repetitions"])
    data["aggregate_all_budgets"] = PTH.aggregate(
        data["cells"], "summary_all", seed + 3, repetitions
    )
    data["aggregate_router_gain_ge_1pp"] = PTH.aggregate(
        data["cells"], "summary_gain_ge_1pp", seed + 4, repetitions
    )

    destination = args.output or args.input
    destination.write_text(json.dumps(data, indent=2) + "\n")
    print(f"wrote {destination}")


if __name__ == "__main__":
    main()
