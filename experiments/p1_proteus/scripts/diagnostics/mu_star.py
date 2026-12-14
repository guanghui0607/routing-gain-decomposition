#!/usr/bin/env python3
"""Pre-registered (ALIGNMENT.md, "Reward-optimal μ*(τ) under Eq. 4"): the μ that maximizes the mean Eq. 4 reward
at each τ, with no policy, using a saved run's learned b, γ and reward normalizer. Run from the repo root on CUDA:
  mu_star.py <run_dir> <stage1_cache.pt> <out.json>"""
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
from proteus_aligned_core import PercentileEMA, make_scoring_costs, reward  # noqa: E402

run, cache, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
R = json.loads((run / "result.json").read_text()); a = R["arguments"]
ns = argparse.Namespace(**{k: Path(v) if k in ("out_dir", "sprout_prompts", "stage1_cache") and v else v
                           for k, v in a.items()})
data = PA.load_data(ns, PA.legacy_module())
saved = torch.load(cache, weights_only=False)
ti, te = data["train"], data["test"]
assert np.array_equal(saved["train"], ti)
P = saved["logits"].sigmoid().cuda()
Y = torch.nan_to_num(torch.tensor(data["scores"]).float(), nan=0.0).cuda()
ck = torch.load(run / "checkpoint.pt", weights_only=False)
b = ck["policy"]["b"].cuda(); gamma = float(R["learned"]["gamma"])
norm = PercentileEMA(); norm.load_state_dict(ck["normalizer"])
raw = torch.tensor(data["costs"], device="cuda").float()
score_cost = make_scoring_costs(raw, ns.routing_cost_scale, norm)
reward_cost = norm.normalize(raw)
tau_range = tuple(R["tau_range_used"]); taus = np.linspace(*tau_range, ns.n_tau)
final_dual = float(R["history"][-1].get("dual", np.nan)) if R.get("history") else float("nan")
mus = np.linspace(0, 1, 101)
res = {"gamma": gamma, "final_training_dual": final_dual, "variants": {}}
with torch.no_grad():
    for rows_name, idx in (("train", ti), ("test", te)):
        p, y = P[idx], Y[idx]
        picks = []                                    # pick per μ: (n_mu, n_rows)
        for mu in mus:
            s = p + mu * b[None] - max(1 - mu, 1e-7) ** gamma * score_cost[None]
            picks.append(s.argmax(1))
        for sig in ("predicted", "outcome"):
            src = p if sig == "predicted" else y
            for lam_name, lam in (("0", 0.0), ("1", 1.0), ("final", final_dual)):
                if not np.isfinite(lam):
                    continue
                best = []
                for tau in taus:
                    rew = [float(reward(src.gather(1, k[:, None]).squeeze(1), reward_cost[k], float(tau), lam, tau_range).mean())
                           for k in picks]
                    best.append(float(mus[int(np.argmax(rew))]))
                c = float(np.corrcoef(taus, best)[0, 1]) if np.std(best) > 0 else 0.0
                key = f"{rows_name}|{sig}|lambda={lam_name}"
                res["variants"][key] = {"mu_star": best, "corr_tau_mustar": c}
                print(f"{key:32s} corr(tau, mu*) {c:+.3f}  mu* = {[round(m, 2) for m in best]}", flush=True)
        acc = [float(y.gather(1, k[:, None]).mean()) for k in picks]; cost = [float(raw[k].mean()) * 1000 for k in picks]
        res[f"{rows_name}_acc_cost_by_mu"] = {"mu": mus.tolist(), "acc": acc, "cost_per_1k": cost}
out.write_text(json.dumps(res, indent=1))
