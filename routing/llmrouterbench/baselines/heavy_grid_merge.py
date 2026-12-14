#!/usr/bin/env python3
"""Merge sharded heavy-router grid runs and do the validation selection once.

`heavy_router_grid.py --configs` splits a grid over several GPU instances (a
RouterDC cell fine-tunes mdeberta end-to-end, so the 12-cell grid is ~16h
serial). A shard cannot select its own winner -- selection has to see the whole
grid -- so shards write rows only and this script performs the single selection
over their union.

It refuses to select on an incomplete grid: if the union does not cover every
index of the declared grid size, it says which indices are missing and exits
rather than reporting a winner chosen from a subset.

Usage:
  python3 heavy_grid_merge.py --router routerdc --shards <dir> --out <json>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from heavy_router_grid import DEFAULTS, GRAPHROUTER_GRID, ROUTERDC_GRID


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", choices=["routerdc", "graphrouter"], required=True)
    ap.add_argument("--shards", required=True,
                    help="directory holding *_grid_shard*.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    full = ROUTERDC_GRID if a.router == "routerdc" else GRAPHROUTER_GRID
    files = sorted(Path(a.shards).glob(f"{a.router}_grid_shard*.json"))
    if not files:
        raise SystemExit(f"no {a.router} shards in {a.shards}")

    rows, seen = [], {}
    for f in files:
        d = json.loads(f.read_text())
        if d.get("shard_of") != len(full):
            raise SystemExit(
                f"{f.name}: shard declares grid size {d.get('shard_of')}, "
                f"but this grid has {len(full)} cells -- refusing to merge "
                "runs of different grids")
        for i, r in zip(d["config_indices"], d["grid"]):
            if i in seen and seen[i] != r:
                raise SystemExit(
                    f"config index {i} appears in two shards with different "
                    "results -- refusing to merge ambiguous runs")
            seen[i] = r
    missing = [i for i in range(len(full)) if i not in seen]
    if missing:
        raise SystemExit(
            f"grid incomplete: {len(seen)}/{len(full)} cells present, missing "
            f"indices {missing}. Refusing to select a winner from a subset.")
    rows = [seen[i] for i in range(len(full))]

    ok = [r for r in rows
          if r["status"] == "ok" and not np.isnan(r["val_score"])]
    # As in the single-process path: select within each checkpoint rule, since
    # GraphRouter's --select-metric changes the recorded score's unit.
    strata = {}
    for r in ok:
        s = str(r["cfg"].get("select_metric", "default"))
        if s not in strata or r["val_score"] > strata[s]["val_score"]:
            strata[s] = r
    best = max(ok, key=lambda r: r["val_score"]) if ok else None
    wm = [r["within_median"] for r in ok if r["within_median"] is not None]
    out = dict(router=a.router, n_configs=len(full), n_ok=len(ok),
               n_failed=len(full) - len(ok),
               merged_from=[f.name for f in files],
               selection="argmax validation score on a 10% train carve-out, "
                         "selected within each checkpoint rule; test never "
                         "used to select; merged over shards before selecting",
               default_cfg=DEFAULTS[a.router],
               best_by_val_per_rule=strata, best_by_val=best,
               max_within_median_over_grid=(max(wm) if wm else None),
               n_configs_with_positive_within=sum(1 for x in wm if x > 0),
               n_configs_with_defined_within=len(wm), grid=rows)
    Path(a.out).write_text(json.dumps(out, indent=1))
    for s, r in sorted(strata.items()):
        print(f"[=] best by val within rule '{s}': {r['cfg']} "
              f"val {r['val_score']:.2f} test@l0 {r['test_macro_l0']} "
              f"within(med) {r['within_median']}")
    print(f"[=] over {len(wm)} evaluable of {len(full)} cells: max within(med) "
          f"{out['max_within_median_over_grid']}, "
          f"{out['n_configs_with_positive_within']} positive")
    print(f"[+] wrote {a.out}")


if __name__ == "__main__":
    main()
