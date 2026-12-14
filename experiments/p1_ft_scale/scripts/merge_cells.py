#!/usr/bin/env python3
"""Aggregate ft_scale.py cells.

B (Qwen2.5-1.5B, 9 splits): per-arm aggregate and the paired ft - frozen residual
    difference, using ft_hull.aggregate / ft_hull.paired_differences. A Nadeau-Bengio
    corrected interval is added (the splits overlap: var = s^2 (1/J + 0.3/0.7)).
A (Qwen2.5-7B, committed split): one row per LoRA cell (val BCE used for selection,
    test macro, probe AUC, hull residual), the val-selected cell, its extra seeds,
    and the frozen baseline.

usage: merge_cells.py <cells_dir> <out.json>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location(
    "ft_hull", REPO / "experiments/p1_ft_hull/scripts/ft_hull.py")
FH = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FH)

cells = [json.loads(p.read_text()) for p in sorted(Path(sys.argv[1]).glob("*.json"))]
out = {"n_cells": len(cells)}


def nb(per_split):
    d = np.array(list(per_split.values()), float)
    J = len(d)
    if J < 2:
        return None
    h = stats.t.ppf(0.975, J - 1) * d.std(ddof=1) * np.sqrt(1 / J + 0.3 / 0.7)
    return [float(d.mean() - h), float(d.mean() + h)]


B = [c for c in cells if "1.5B" in c["backbone"]]
if B:
    res = {}
    for arm in ("frozen", "ft"):
        cs = [c for c in B if c["arm"] == arm]
        res[arm] = FH.aggregate(cs, 20260830) if cs else None
        if cs:
            res[arm]["splits"] = sorted(c["split_seed"] for c in cs)
            res[arm]["selected_epochs"] = {c["split_seed"]: c["fit"]["selected_epoch"]
                                           for c in cs}
            res[arm]["auc_by_epoch"] = {c["split_seed"]: [h["test_probe_auc_diag"]
                                                          for h in c["fit"]["history"]]
                                        for c in cs}
    pd = FH.paired_differences(B, "ft", "frozen", 20260830)
    if pd.get("n_paired_splits", 0) > 1:
        pd["ci_95_nadeau_bengio"] = nb(pd["per_split"])
    res["paired_ft_minus_frozen"] = pd
    out["B_qwen1.5b"] = res

A = [c for c in cells if "7B" in c["backbone"]]
if A:
    rows = []
    for c in A:
        h = c["fit"]["history"]
        sel = c["fit"]["selected_epoch"]
        rows.append(dict(
            arm=c["arm"], lr=c["config"]["bb_lr"] if c["arm"] == "lora" else None,
            r=c["config"]["lora_r"] if c["arm"] == "lora" else None, seed=c["head_seed"],
            val_bce=h[sel]["val_masked_bce"], selected_epoch=sel, epochs_run=len(h),
            test_macro_lambda0=c["macro_lambda0"], probe_auc=c["probe_auc"],
            auc_by_epoch=[x["test_probe_auc_diag"] for x in h],
            resid=c["summary"]["resid"] if c["summary"] else None,
            room=c["summary"]["room"] if c["summary"] else None,
            wall_h=c["wall_s"] / 3600))
    lora0 = [r for r in rows if r["arm"] == "lora" and r["seed"] == 0]
    best = min(lora0, key=lambda r: r["val_bce"]) if lora0 else None
    extra = [r for r in rows if r["arm"] == "lora" and best and r["seed"] != 0
             and r["lr"] == best["lr"] and r["r"] == best["r"]]
    sel_rows = ([best] if best else []) + extra
    out["A_qwen7b"] = {
        "cells": rows,
        "val_selected_cell": best,
        "val_selected_seeds": dict(
            n=len(sel_rows),
            macro_mean=float(np.mean([r["test_macro_lambda0"] for r in sel_rows])) if sel_rows else None,
            macro_sd=float(np.std([r["test_macro_lambda0"] for r in sel_rows], ddof=1)) if len(sel_rows) > 1 else None,
            resid_mean=float(np.mean([r["resid"] for r in sel_rows if r["resid"] is not None])) if sel_rows else None,
            auc_mean=float(np.mean([r["probe_auc"] for r in sel_rows])) if sel_rows else None),
        "frozen": [r for r in rows if r["arm"] == "frozen"],
    }

Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
print(json.dumps({k: v for k, v in out.items()}, indent=1, default=float)[:6000])
