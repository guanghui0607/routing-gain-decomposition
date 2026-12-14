#!/usr/bin/env python3
"""Pre-registered analysis (ANALYSIS_PLAN_20261027.md) of the 2026-10-27 post-review runs. Reads cell JSONs only.

Per split: arm residual per retained lambda, averaged over the arm's seeds on lambdas every file
retains; the paired difference is the median over common lambdas. Across splits: mean, Nadeau-Bengio
corrected 95% CI (n_test/n_train = 3734/8714, t_{J-1}). Unpaired = difference of mean summary.resid.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
NEW, OLD15 = Path(sys.argv[1]), Path(sys.argv[2])   # S3 out/ and cells_merged/ downloads
F7 = REPO / "experiments/p1_ft_scale/results/q7b_followup"
S7 = REPO / "paper/aaai/postreview_20261026/ft7b_sources"
FRAC = 3734 / 8714
SPLITS = [0, 1, 2, 3, 4, 42]


def load(p):
    c = json.loads(Path(p).read_text())
    return {"resid": c["summary"]["resid"] if c.get("summary") else None,
            "rows": {round(r["lam"], 6): r["resid"] for r in c.get("budget_rows", [])},
            "fit": c.get("fit", {}), "path": str(p)}


def first(*cands):
    for p in cands:
        if Path(p).exists():
            return Path(p)
    raise FileNotFoundError(cands)


def nb(d):
    d = np.asarray(d, float)
    J = len(d)
    se = d.std(ddof=1) * np.sqrt(1 / J + FRAC)
    t = stats.t.ppf(0.975, J - 1)
    return d.mean(), d.mean() - t * se, d.mean() + t * se, int((d > 0).sum()), J


def compare(name, A, B):
    """A, B: {split: [cells]}."""
    paired, unpaired, ncom = [], [], []
    for s in SPLITS:
        if s not in A or s not in B:
            continue
        cells = A[s] + B[s]
        common = set.intersection(*[set(c["rows"]) for c in cells])
        if common:
            diff = [np.mean([c["rows"][l] for c in A[s]]) - np.mean([c["rows"][l] for c in B[s]])
                    for l in sorted(common)]
            paired.append(np.median(diff))
        ncom.append(len(common))
        unpaired.append(np.mean([c["resid"] for c in A[s]]) - np.mean([c["resid"] for c in B[s]]))
    m, lo, hi, pos, J = nb(paired)
    um, ulo, uhi, upos, _ = nb(unpaired)
    print(f"{name:44s} paired {m:+.2f} [{lo:+.2f},{hi:+.2f}] pos {pos}/{J} | unpaired {um:+.2f} "
          f"[{ulo:+.2f},{uhi:+.2f}] | common lambdas {ncom}")
    return {"paired": [m, lo, hi, pos, J], "unpaired": [um, ulo, uhi, upos, J],
            "per_split_paired": [float(x) for x in paired]}


def arm_mean(name, A):
    v = [np.mean([c["resid"] for c in A[s]]) for s in SPLITS if s in A]
    m, lo, hi, pos, J = nb(v)
    print(f"{name:44s} residual {m:+.2f} [{lo:+.2f},{hi:+.2f}] (J={J}, {pos} positive)")
    return [m, lo, hi, pos, J]


out = {}
# 7B
l7 = {s: [load(first(F7 / f"q7b_lora_split_{s}_seed_0_lr0.0001_r8.json",
                      S7 / f"q7b_lora_split_{s}_seed_0_lr0.0001_r8.json",
                      S7 / f"lora_split_{s}_seed_0_lr0.0001_r8.json"))]
      + [load(first(NEW / f"q7b_lora_split_{s}_seed_{h}_lr0.0001_r8.json",
                    S7 / f"q7b_lora_split_{s}_seed_{h}_lr0.0001_r8.json")) for h in (1, 2)]
      for s in SPLITS}
f7 = {s: [load(first(F7 / f"q7b_frozen_split_{s}_seed_0.json", S7 / f"q7b_frozen_split_{s}_seed_0.json"))]
      + [load(NEW / f"q7b_frozen_split_{s}_seed_{h}.json") for h in (1, 2)] for s in SPLITS}
# 1.5B
ft15 = {s: [load(OLD15 / f"ft_split_{s}_seed_{h}.json") for h in range(3)] for s in SPLITS}
fr15 = {s: [load(first(OLD15 / f"frozen_split_{s}_seed_{h}.json", OLD15 / f"q1.5b_frozen_split_{s}_seed_{h}.json"))
            for h in range(3)] for s in SPLITS}
# 14B
l14 = {s: [load(NEW / f"q14b_lora_split_{s}_seed_0_lr0.0001_r8.json")] for s in SPLITS}
f14 = {s: [load(NEW / f"Qwen2.5-14B_frozen_split_{s}_seed_0.json")] for s in SPLITS}
# C
cft = {s: [load(NEW / f"q1.5b_ft_split_{s}_seed_0_bce_listwise.json")] for s in SPLITS}
cfr = {s: [load(NEW / f"q1.5b_frozen_split_{s}_seed_0_bce_listwise.json")] for s in SPLITS}
ft15_0 = {s: ft15[s][:1] for s in SPLITS}
fr15_0 = {s: fr15[s][:1] for s in SPLITS}

print("== A. 7B LoRA vs frozen, 3 seeds each, 6 splits")
out["A_7b_lora_minus_frozen"] = compare("7B LoRA - 7B frozen", l7, f7)
print("== B. 14B")
out["B_14b_lora_minus_frozen"] = compare("14B LoRA - 14B frozen (seed 0)", l14, f14)
print("   14B lr check on split 42 (validation BCE at the selected epoch):")
grid = {}
for lr in ("5e-05", "0.0001", "0.0002"):
    c = load(NEW / f"q14b_lora_split_42_seed_0_lr{lr}_r8.json")
    h = c["fit"]["history"]; sel = c["fit"]["selected_epoch"]
    grid[lr] = h[sel]["val_masked_bce"]
    print(f"     lr {lr:7s} val BCE {h[sel]['val_masked_bce']:.5f} (epoch {sel}) | test resid {c['resid']:+.3f}")
out["B_14b_grid_val_bce"] = grid
print("   selected lr by validation:", min(grid, key=grid.get))
print("== Scale (residual vs train-selected task policy, mean over seeds per split)")
for name, A in (("1.5B frozen", fr15), ("1.5B full FT", ft15), ("7B frozen", f7), ("7B LoRA", l7),
                ("14B frozen", f14), ("14B LoRA", l14)):
    out[f"scale_{name}"] = arm_mean(name, A)
out["scale_1.5b_ft_minus_frozen_6splits"] = compare("1.5B FT - 1.5B frozen (same 6 splits)", ft15, fr15)
print("== C. listwise objective (seed 0)")
out["C_ft_listwise_minus_ft_bce"] = compare("1.5B FT listwise - FT bce", cft, ft15_0)
out["C_frozen_listwise_minus_frozen_bce"] = compare("1.5B frozen listwise - frozen bce", cfr, fr15_0)
out["C_ft_listwise_minus_frozen_bce"] = compare("1.5B FT listwise - frozen bce", cft, fr15_0)
print("== D. cross-encoder grid on split 42")
dgrid = {}
for lr in ("5e-05", "0.0001", "0.0002"):
    c = load(NEW / f"q1.5b_xenc_split_42_seed_0_lr{lr}_r16.json")
    h = c["fit"]["history"]; sel = c["fit"]["selected_epoch"]
    dgrid[lr] = h[sel]["val_masked_bce"]
    print(f"     lr {lr:7s} val BCE {h[sel]['val_masked_bce']:.5f} (epoch {sel}/{len(h)}) | test resid {c['resid']:+.3f} "
          f"| pooled AUC {c.get('fit',{}).get('history',[{}])[sel].get('test_probe_auc_diag')}")
best = min(dgrid, key=dgrid.get)
print("   selected lr by validation:", best)
out["D_grid_val_bce"] = dgrid
x = load(NEW / f"q1.5b_xenc_split_42_seed_0_lr{best}_r16.json")
print(f"   split 42: xenc resid {x['resid']:+.3f} | 1.5B frozen mean {np.mean([c['resid'] for c in fr15[42]]):+.3f} "
      f"| 1.5B FT mean {np.mean([c['resid'] for c in ft15[42]]):+.3f}")
print("== Trend runs (committed split, all epochs; selection unchanged = min val BCE)")
for f in ("q1.5b_ft_split_42_seed_0_trend6.json", "q7b_lora_split_42_seed_0_lr0.0001_r8_trend5.json"):
    c = load(NEW / f)
    print("  ", f, "selected epoch", c["fit"]["selected_epoch"])
    for h in c["fit"]["history"]:
        print(f"     ep{h['epoch']}: val BCE {h['val_masked_bce']:.4f} | within-task AUC {h.get('test_within_task_auc_diag')} "
              f"({h.get('n_within_cells')} cells) | pooled AUC {h['test_probe_auc_diag']:.4f} | resid {h.get('test_resid_diag')}")
    out[f"trend_{f}"] = c["fit"]["history"]
Path(REPO / "experiments/p1_ft_scale/results/analysis_20261028.json").write_text(json.dumps(out, indent=1, default=float))
