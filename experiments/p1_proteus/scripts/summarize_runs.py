#!/usr/bin/env python3
"""Compact summary of every proteus_aligned.py run (v5 pilots, v6-v9 variants, paper-faithful runs).

Full result.json files (~600 KB each, with per-step histories) stay on S3:
  s3://YOUR_BUCKET/p1_proteus/out_aligned/   (v5-v9, frozen encoder)
  s3://YOUR_BUCKET/p1_proteus/out_pf_pool/   (paper-faithful, joint encoder)
Usage: summarize_runs.py <dir with downloaded result.json files> <out.json>
"""
import json
import sys
from pathlib import Path

KEYS = ("pool", "protocol", "split_seed", "seed", "encoder_mode", "reward_signal", "routing_cost_scale",
        "tau_range", "tau_input", "z_input", "dual_input", "dual_max", "cost_ema_source", "boost_mode",
        "boost_objective", "steps")


def summarize(path):
    d = json.loads(path.read_text())
    args = d.get("arguments", {})
    sel = d["selected_step"]
    v = [x for x in d["validation_history"] if x["step"] == sel][0]
    tp = d["test_per_tau"]
    return {
        "run": str(path.parent.relative_to(path.parents[2])),
        "args": {k: args.get(k) for k in KEYS},
        "tau_range_used": d.get("tau_range_used", d.get("tau_range")),
        "stage1_val_bce": [h.get("val_bce") for h in d.get("stage1", [])],
        "selected_step": sel,
        "learned_gamma": d["learned"]["gamma"],
        "learned_b": d["learned"]["b"],
        "validation_lambda1": v["lambda_1_diagnostics"],
        "test_target_response": d["target_response"],
        "test_per_tau": [{k: r[k] for k in ("tau", "mu_mean", "micro", "macro", "cost", "floor_met_micro")} for r in tp],
        "matched_budget_summary": d.get("matched_budget_summary"),
        "reference": d["reference"],
        "environment": d.get("environment"),
    }


def main():
    root, out = Path(sys.argv[1]), Path(sys.argv[2])
    runs = [summarize(p) for p in sorted(root.rglob("result.json"))]
    out.write_text(json.dumps({"n_runs": len(runs), "runs": runs}, indent=1, default=float))
    print(f"{len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
