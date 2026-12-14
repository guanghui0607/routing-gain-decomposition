#!/usr/bin/env python3
"""Merge one-split exact-hull shard JSONs into a split-level audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from seed_split_hull import summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("shards", nargs="+", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--bootstrap-seed", type=int, default=20260831)
    args = parser.parse_args()

    records = [json.loads(path.read_text()) for path in args.shards]
    first = records[0]
    out = {
        "pool": first["pool"],
        "protocol": first["protocol"],
        "runtime": {
            "merged_from": [str(path) for path in args.shards],
            "sharded": True,
        },
        "features": {},
    }
    feature_names = set.intersection(
        *(set(record["features"]) for record in records)
    )
    for name in sorted(feature_names):
        sources = [record["features"][name] for record in records]
        committed = []
        redraw_cells = []
        for source in sources:
            committed.extend(source.get("committed_alignment", []))
            redraw_cells.extend(source.get("redraw_cells", []))

        # Only the first shard should contain the committed alignment.
        committed_unique = {
            (row["split_seed"], row["head_seed"]): row for row in committed
        }
        redraw_unique = {
            (row["split_seed"], row["head_seed"]): row for row in redraw_cells
        }
        template = sources[0]
        out["features"][name] = {
            "dim": template["dim"],
            "source": template["source"],
            "leakage": template["leakage"],
            "transform": template["transform"],
            "committed_alignment": [
                committed_unique[key] for key in sorted(committed_unique)
            ],
            "redraw_cells": [
                redraw_unique[key] for key in sorted(redraw_unique)
            ],
            "redraw_summary": summarize(
                [redraw_unique[key] for key in sorted(redraw_unique)],
                args.bootstrap_seed,
            ),
        }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {args.output}")
    for name, feature in out["features"].items():
        summary = feature["redraw_summary"]
        lo, hi = summary["residual_95_bootstrap_ci"]
        print(
            f"{name}: {summary['residual_mean']:+.3f}pp "
            f"[{lo:+.3f},{hi:+.3f}], "
            f"negative {summary['n_negative_splits']}/{summary['n_splits']}"
        )


if __name__ == "__main__":
    main()
