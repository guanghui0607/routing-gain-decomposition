#!/usr/bin/env python3
"""Pre-registered analysis of K (ANALYSIS_PLAN_20261027.md, "K. Second pool: RouterBench"): 7B frozen, 7B LoRA
(A protocol) and 7B cross-encoder with the own-task descriptor (E protocol) on RB, splits 0-4 and 42, seed 0.
Same estimand and helpers as analyze_E_20261029.py; Nadeau-Bengio ratio of RB (n_te/n_tr of the 70/30 split).
Usage: analyze_K_20261029.py <dir with downloaded RB_* cells> [out.json]"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
src = (HERE / "analyze_E_20261029.py").read_text()
src = src.replace('pool = FS.SSH.load_pool("LRB")', 'pool = FS.SSH.load_pool("RB")')
src = src[:src.index("ARMS = {")]                       # helpers only
ns = {"__file__": str(HERE / "analyze_E_20261029.py"), "__name__": "akE"}
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else str(HERE.parent / "results/analysis_K_20261029.json")]
exec(compile(src, "analyze_E_helpers", "exec"), ns)
ns["FRAC"] = (ns["pool"]["labels"].shape[0] - ns["pool"]["n_train"]) / ns["pool"]["n_train"]
print("RB NB ratio", round(ns["FRAC"], 4), "n", ns["pool"]["labels"].shape[0])
arm, compare, level = ns["arm"], ns["compare"], ns["level"]
ARMS = {"RB 7B frozen": arm("RB_q7b_frozen_split_{s}_seed_0"),
        "RB 7B LoRA (A)": arm("RB_q7b_lora_split_{s}_seed_0_lr0.0001_r8"),
        "RB 7B xenc own-task (E)": arm("RB_q7b_xencpack_owntask_split_{s}_seed_0_lr0.0001_r8")}
res = {"nb_ratio": ns["FRAC"], "levels": {}, "comparisons": {}}
for k, A in ARMS.items():
    print(k, "splits", sorted(A))
    if A:
        res["levels"][k] = level(k, A)
for name, a, b in (("E_RB - A_RB", "RB 7B xenc own-task (E)", "RB 7B LoRA (A)"),
                   ("A_RB - frozen_RB", "RB 7B LoRA (A)", "RB 7B frozen"),
                   ("E_RB - frozen_RB", "RB 7B xenc own-task (E)", "RB 7B frozen")):
    res["comparisons"][name] = compare(name, ARMS[a], ARMS[b])
Path(sys.argv[2]).write_text(json.dumps(res, indent=1, default=float))
print("->", sys.argv[2])
