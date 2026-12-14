#!/usr/bin/env python3
"""Pre-registered (ALIGNMENT.md, "Learned τ-policy on training rows"): evaluate a saved PROTEUS-aligned run's
LEARNED τ-policy on its TRAINING rows with the pipeline's own evaluate(). Gate: the test rows must reproduce
the saved test_per_tau. Run from the repo root on a CUDA box:
  train_tau_replay.py <run_dir> <stage1_cache.pt> <out.json>"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "experiments/p1_proteus/scripts")
spec = importlib.util.spec_from_file_location("pa", "experiments/p1_proteus/scripts/proteus_aligned.py")
PA = importlib.util.module_from_spec(spec); spec.loader.exec_module(PA)
from proteus_aligned_core import PercentileEMA, Policy, evaluate  # noqa: E402

run, cache, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.loads((run / "result.json").read_text()); a = R["arguments"]
ns = argparse.Namespace(**{k: Path(v) if k in ("out_dir", "sprout_prompts", "stage1_cache") and v else v
                           for k, v in a.items()})
data = PA.load_data(ns, PA.legacy_module())
saved = torch.load(cache, weights_only=False)
ti, vi, te = data["train"], data["val"], data["test"]
assert saved["n"] == len(data["scores"]) and np.array_equal(saved["train"], ti), "stale stage-1 cache"
Z, P = saved["Z"], saved["logits"].sigmoid()
Y = torch.tensor(data["scores"])
tau_range = tuple(R["tau_range_used"])
policy = Policy(len(data["models"]), initial_gamma=3.0).cuda()     # same construction as proteus_aligned.main
policy.scoring_cost_mode = ns.routing_cost_scale
if ns.tau_input == "norm":
    policy.tau_bounds = tau_range
policy.dual_log = ns.dual_input == "log1p"
if ns.z_input == "standardized":
    zt = Z[ti].float(); policy.z_stats = (zt.mean(0).cuda(), zt.std(0).clamp_min(1e-6).cuda())
ck = torch.load(run / "checkpoint.pt", weights_only=False)
policy.load_state_dict(ck["policy"])
norm = PercentileEMA(); norm.load_state_dict(ck["normalizer"])
costs = torch.tensor(data["costs"], device="cuda")
taus = np.linspace(*tau_range, ns.n_tau)
lam = R["config"]["inference_lambda"]
ev = lambda idx: evaluate(policy, Z[idx].cuda(), P[idx].cuda(), Y[idx].cuda(), costs, data["labels"][idx], taus,
                          norm, ns.routing_cost_scale, dual=lam)
with torch.no_grad():
    test_rows = ev(te)
    gap = max(max(abs(x[k] - y[k]) for k in ("micro", "cost", "mu_mean")) for x, y in zip(test_rows, R["test_per_tau"]))
    print(f"GATE test rows vs saved test_per_tau: max abs diff {gap:.2e}", flush=True)
    assert gap < 1e-4, "reproduction gate FAILED - nothing reported"
    train_rows = ev(ti)
res = {}
for name, rows in (("train", train_rows), ("test", test_rows)):
    t = [r["tau"] for r in rows]; m = [r["mu_mean"] for r in rows]
    res[name] = {"corr_tau_mu": float(np.corrcoef(t, m)[0, 1]),
                 "floor_met_frac": float(np.mean([r["floor_met_micro"] for r in rows])), "rows": rows}
    print(f"== {name.upper()} rows (n={len(ti) if name == 'train' else len(te)}): corr(tau, mu) {res[name]['corr_tau_mu']:+.3f}, "
          f"floor met {res[name]['floor_met_frac']:.0%}")
    for r in rows:
        print(f"   tau {r['tau']:.3f}: acc {r['micro']:.2f}% cost ${1000 * r['cost']:.3f}/1K mu {r['mu_mean']:.3f} floor {r['floor_met_micro']}")
res["gate_max_abs_diff"] = gap
out.write_text(json.dumps(res, indent=1))
