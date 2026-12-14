#!/usr/bin/env python3
"""Cross the two open accounting sensitivities.

The paper reports separately:

1. convexifying the router over its own operating points; and
2. placing evaluation budgets uniformly in cost rather than on the released
   log-lambda grid.

This script combines them without refitting or generating new outputs.  For
each pool it:

* constructs log- and linear-uniform target budgets over the router's attainable
  cost range, using the same bisection and 2% attainment rule as E2;
* forms one router upper hull from the union of the released, log-uniform, and
  linear-uniform deterministic operating points, thereby giving the router the
  strongest convexification available in either sensitivity arm; and
* reads that router hull and the committed comparator hulls at each arm's own
  attained costs.

The retained-budget rule is unchanged: the deterministic router must beat the
fixed-model mixing hull by at least 1pp.  The result is therefore directly
comparable with App. B(iv-v), but is conservative for the paper's small-residual
claim because adding router points can only raise the convexified router.

Run on EC2; inputs are committed prediction and correctness artifacts only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "experiments" / "p1_hull_accounting" / "scripts"))
import hullcore as hc

N_STRAT = 40
COST_TOL = 0.02


def router_point(lam, d):
    p, cost, corr, ds = d["P"], d["cost"], d["C"], d["ds"]
    choice = (p - lam * cost[None, :]).argmax(1)
    cells = sorted(set(ds))
    macro = float(np.mean([
        corr[ds == cell, :][np.arange((ds == cell).sum()), choice[ds == cell]].mean()
        for cell in cells
    ]) * 100)
    return float(cost[choice].mean()), macro


def router_cost(lam, d):
    choice = (d["P"] - lam * d["cost"][None, :]).argmax(1)
    return float(d["cost"][choice].mean())


def bisect_cost(target, d, lo=1e-8, hi=1e8, iterations=200):
    if router_cost(lo, d) < target:
        return float(lo)
    if router_cost(hi, d) > target:
        return float(hi)
    for _ in range(iterations):
        mid = float(np.sqrt(lo * hi))
        if router_cost(mid, d) > target:
            lo = mid
        else:
            hi = mid
    return float(np.sqrt(lo * hi))


def make_arm(name, targets, d):
    target_rows, lams = [], []
    for target in targets:
        lam = bisect_cost(float(target), d)
        achieved = router_cost(lam, d)
        rel_error = abs(achieved - target) / target if target > 0 else np.inf
        target_rows.append({
            "target": float(target),
            "lambda": lam,
            "achieved": achieved,
            "relative_error": float(rel_error),
            "attained": bool(rel_error <= COST_TOL),
        })
        lams.append(lam)
    return {"name": name, "targets": target_rows, "lambdas": lams}


def summarize_arm(arm, d, router_hull):
    rows = arm.get("baseline_rows")
    if rows is None:
        rows = hc.decompose(
            d["C"], d["Ctr"], d["P"], d["cost"], d["dtr"], d["ds"],
            with_orc=True, lams=np.asarray(arm["lambdas"]),
        )
    combined = []
    for row in rows:
        router_hull_acc = float(hc.hull_at(router_hull, row["cost_per_query"]))
        combined.append({
            **row,
            "RTR_convexified": router_hull_acc,
            "router_lift": router_hull_acc - row["RTR"],
            "residual_convexified": router_hull_acc - row["TASKPOL"],
        })
    residual = np.asarray([r["residual"] for r in combined], dtype=float)
    residual_hull = np.asarray(
        [r["residual_convexified"] for r in combined], dtype=float
    )
    lift = np.asarray([r["router_lift"] for r in combined], dtype=float)
    return {
        "arm": arm["name"],
        "n_targets": len(arm["targets"]),
        "n_targets_attained_within_2pct": int(
            sum(t.get("attained", True) for t in arm["targets"])
        ),
        "n_budgets_kept": len(combined),
        "deterministic_residual_median_pp": float(np.median(residual)),
        "convexified_residual_median_pp": float(np.median(residual_hull)),
        "convexified_residual_range_pp": [
            float(residual_hull.min()), float(residual_hull.max())
        ],
        "router_lift_median_pp": float(np.median(lift)),
        "router_lift_max_pp": float(lift.max()),
        "targets": arm["targets"],
        "rows": combined,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--home", default=str(Path.home() / "hull"))
    parser.add_argument(
        "--out",
        default="experiments/p1_router_mixing/results/router_mixing_cost_uniform.json",
    )
    parser.add_argument(
        "--e2-json",
        default="experiments/p1_iclr_tier2/results/e2_cost_stratified.json",
        help="archived E2 result whose exact budget rows should be crossed",
    )
    args = parser.parse_args()

    artifact_root = Path(args.home)
    e2_path = Path(args.e2_json)
    e2_payload = json.loads(e2_path.read_text()) if e2_path.exists() else None
    output = {
        "_doc": __doc__,
        "n_stratified_targets": N_STRAT,
        "cost_tolerance": COST_TOL,
        "budget_source": str(e2_path) if e2_payload else "regenerated",
        "pools": {},
    }

    for pool, train_file, test_file, prediction_file in hc.POOLS:
        d = hc.load_pool(artifact_root, train_file, test_file, prediction_file)
        cost_lo = router_cost(1e8, d)
        cost_hi = router_cost(1e-8, d)
        if e2_payload:
            archived_arms = {
                arm["arm"]: arm for arm in e2_payload["pools"][pool]["arms"]
            }

            def archived(name, source_name):
                source = archived_arms[source_name]
                targets = source.get("targets", [])
                return {
                    "name": name,
                    "targets": targets,
                    "lambdas": [
                        float(target.get("lam", target.get("lambda")))
                        for target in targets
                    ],
                    "baseline_rows": source["budgets"],
                }

            log_arm = archived("cost_uniform_log", "cost_stratified")
            linear_arm = archived(
                "cost_uniform_linear", "cost_stratified_linear"
            )
        else:
            log_arm = make_arm(
                "cost_uniform_log",
                np.geomspace(max(cost_lo, 1e-9), cost_hi, N_STRAT),
                d,
            )
            linear_arm = make_arm(
                "cost_uniform_linear",
                np.linspace(max(cost_lo, 1e-9), cost_hi, N_STRAT),
                d,
            )

        candidate_lambdas = (
            list(map(float, hc.LAMS))
            + log_arm["lambdas"]
            + linear_arm["lambdas"]
        )
        router_points = [router_point(lam, d) for lam in candidate_lambdas]
        router_hull = hc.upper_hull(router_points)

        summaries = [
            summarize_arm(log_arm, d, router_hull),
            summarize_arm(linear_arm, d, router_hull),
        ]
        output["pools"][pool] = {
            "cost_min": cost_lo,
            "cost_max": cost_hi,
            "router_candidate_points": len(router_points),
            "router_distinct_points": len(set(router_points)),
            "router_hull_vertices": len(router_hull),
            "arms": summaries,
        }

        print(f"\n{pool}: router hull has {len(router_hull)} vertices", flush=True)
        for summary in summaries:
            print(
                f"  {summary['arm']}: deterministic "
                f"{summary['deterministic_residual_median_pp']:+.3f}pp -> "
                f"convexified {summary['convexified_residual_median_pp']:+.3f}pp; "
                f"lift median {summary['router_lift_median_pp']:+.3f}pp, "
                f"max {summary['router_lift_max_pp']:+.3f}pp",
                flush=True,
            )

    destination = Path(args.out)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2))
    print(f"\nwrote {destination}", flush=True)


if __name__ == "__main__":
    main()
