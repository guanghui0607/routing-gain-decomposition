#!/usr/bin/env python3
"""Pre-registered analysis of E (ANALYSIS_PLAN_20261027.md, amendments to E) plus B at its selected lr.

Reads cell JSONs (residual per retained lambda) and prediction npz (within-task AUC recomputed for every
arm with ft_scale.within_task_auc, so all arms use one definition). Only selected-lr E cells are read:
7B capability lr 1e-4, 1.5B capability lr 2e-4 (select_E.py, validation only).
  residual comparison : per split, median over common lambdas of (arm A - arm B), seeds averaged first;
                        across splits mean, Nadeau-Bengio 95% CI (3734/8714, t_{J-1})
  within-task AUC     : per split, arm mean over seeds; difference mean and NB CI over splits
Usage: analyze_E_20261029.py <dir with downloaded cells> [out.json]
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("ft_scale", HERE / "ft_scale.py")
FS = importlib.util.module_from_spec(spec)
spec.loader.exec_module(FS)
spec2 = importlib.util.spec_from_file_location("rel_auc", HERE / "rel_auc.py")
RA = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(RA)
D = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE.parent / "results/analysis_E_20261029.json"
FRAC = 3734 / 8714
SPLITS = [0, 1, 2, 3, 4, 42]
pool = FS.SSH.load_pool("LRB")
SC = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
VA = pool["valid"].astype(np.float32)
LB = np.asarray(pool["labels"])


def load(stem):
    j, z = D / f"{stem}.json", D / f"{stem}.npz"
    if not j.exists():
        return None
    c = json.loads(j.read_text())
    wauc = None
    if z.exists():
        p = np.load(z, allow_pickle=True)
        te = np.asarray(p["test_indices"])
        assert [str(m) for m in p["model_names"]] == list(pool["models"])
        wauc, _ = FS.within_task_auc(np.asarray(p["predictions"], float), SC[te], VA[te], LB[te])
        rauc, _ = RA.relative_auc(np.asarray(p["predictions"], float), SC[te], VA[te], LB[te])
    else:
        rauc = None
    return {"rauc": rauc, "resid": c["summary"]["resid"] if c.get("summary") else None,
            "rows": {round(r["lam"], 6): r["resid"] for r in c.get("budget_rows", [])}, "wauc": wauc,
            "stem": stem}


def arm(fmt, seeds=(0,)):
    out = {}
    for s in SPLITS:
        cells = [c for c in (load(fmt.format(s=s, h=h)) for h in seeds) if c is not None]
        if cells:
            out[s] = cells
    return out


def nb(d):
    d = np.asarray(d, float)
    J = len(d)
    if J < 2:
        return None
    se = d.std(ddof=1) * np.sqrt(1 / J + FRAC)
    t = stats.t.ppf(0.975, J - 1)
    return {"mean": float(d.mean()), "nb95": [float(d.mean() - t * se), float(d.mean() + t * se)],
            "n_positive": int((d > 0).sum()), "J": J, "per_split": [float(x) for x in d]}


def compare(name, A, B):
    paired, wd, rd, ncom, sp = [], [], [], [], []
    for s in SPLITS:
        if s not in A or s not in B:
            continue
        cells = A[s] + B[s]
        common = sorted(set.intersection(*[set(c["rows"]) for c in cells]))
        ncom.append(len(common))
        if common:
            paired.append(np.median([np.mean([c["rows"][l] for c in A[s]]) - np.mean([c["rows"][l] for c in B[s]])
                                     for l in common]))
            sp.append(s)
        wa, wb = [c["wauc"] for c in A[s]], [c["wauc"] for c in B[s]]
        if None not in wa + wb:
            wd.append(np.mean(wa) - np.mean(wb))
        ra, rb = [c["rauc"] for c in A[s]], [c["rauc"] for c in B[s]]
        if None not in ra + rb:
            rd.append(np.mean(ra) - np.mean(rb))
    r = {"residual_paired": nb(paired), "splits": sp, "common_lambdas": ncom, "within_auc_diff": nb(wd),
         "relative_auc_diff": nb(rd)}
    f = lambda x: "n/a" if x is None else f"{x['mean']:+.2f} [{x['nb95'][0]:+.2f},{x['nb95'][1]:+.2f}] pos {x['n_positive']}/{x['J']}"
    g = lambda x: "n/a" if x is None else f"{x['mean']:+.3f} [{x['nb95'][0]:+.3f},{x['nb95'][1]:+.3f}] pos {x['n_positive']}/{x['J']}"
    print(f"{name:40s} resid {f(r['residual_paired'])} | within-AUC {g(r['within_auc_diff'])} | "
          f"relative-AUC {g(r['relative_auc_diff'])} | common λ {ncom}")
    return r


def level(name, A):
    w = [np.mean([c["wauc"] for c in A[s]]) for s in SPLITS if s in A and None not in [c["wauc"] for c in A[s]]]
    ra = [np.mean([c["rauc"] for c in A[s]]) for s in SPLITS if s in A and None not in [c["rauc"] for c in A[s]]]
    r = [np.mean([c["resid"] for c in A[s]]) for s in SPLITS if s in A and None not in [c["resid"] for c in A[s]]]
    print(f"{name:40s} within-AUC {np.mean(w):.3f} | relative-AUC {np.mean(ra):.3f} (J={len(w)}) | "
          f"residual vs task policy {np.mean(r):+.2f} (J={len(r)})")
    return {"resid_nb": nb(r), "within_auc_mean": float(np.mean(w)), "within_auc_per_split": [float(x) for x in w],
            "relative_auc_mean": float(np.mean(ra)), "relative_auc_per_split": [float(x) for x in ra],
            "resid_mean": float(np.mean(r)), "J": len(r)}


ARMS = {
    "7B frozen": arm("q7b_frozen_split_{s}_seed_{h}", (0, 1, 2)),
    "7B LoRA (A)": arm("q7b_lora_split_{s}_seed_{h}_lr0.0001_r8", (0, 1, 2)),
    "7B xenc capability (E)": arm("q7b_xencpack_capability_split_{s}_seed_0_lr0.0001_r8"),
    "7B xenc capability (E, 3 seeds, H)": arm("q7b_xencpack_capability_split_{s}_seed_{h}_lr0.0001_r8", (0, 1, 2)),
    "7B xenc name-only (E abl.)": arm("q7b_xencpack_name_split_{s}_seed_0_lr0.0001_r8"),
    "7B xenc kNN descriptor (F)": arm("q7b_xencpack_knn_split_{s}_seed_0_lr0.0001_r8"),
    "kNN accuracy matrix as router (F control)": arm("q7b_knnctrl_split_{s}_seed_0"),
    "7B full FT (J, lr 5e-6)": arm("q7b_ft_split_{s}_seed_0_lr5e-6"),
    "7B LoRA r64 (L, lr 5e-5)": arm("q7b_lora_split_{s}_seed_0_lr5e-05_r64"),
    "7B xenc full FT (N, lr 2e-6)": arm("q7b_xencpack_capability_split_{s}_seed_0_lr2e-06_fullft"),
    "14B frozen": arm("Qwen2.5-14B_frozen_split_{s}_seed_0"),
    "14B full FT FSDP (M, lr 5e-6)": arm("q14b_ftfsdp_split_{s}_seed_0_lr5e-06"),
    "14B xenc capability (G, lr 1e-4)": arm("q14b_xencpack_capability_split_{s}_seed_0_lr0.0001_r8"),
    "14B LoRA lr5e-5 (B)": arm("q14b_lora_split_{s}_seed_0_lr5e-05_r8"),
    "14B xenc capability 6-epoch schedule (G6, not primary)": arm("q14b_xencpack_capability_split_{s}_seed_0_lr0.0001_r8_ep6"),
    "1.5B frozen": arm("frozen_split_{s}_seed_{h}", (0, 1, 2)),
    "1.5B xenc capability (E)": arm("q1.5b_xencpack_capability_split_{s}_seed_0_lr0.0002_r8"),
}
res = {"levels": {}, "comparisons": {}}
print("== levels")
for k, A in ARMS.items():
    if A:
        res["levels"][k] = level(k, A)
        res["levels"][k]["cells"] = {s: [c["stem"] for c in A[s]] for s in A}
print("== pre-registered comparisons")
for name, a, b in (("H: E7 capability (3 seeds) - A 7B LoRA (3 seeds)", "7B xenc capability (E, 3 seeds, H)", "7B LoRA (A)"),
                   ("H: E7 capability (3 seeds) - 7B frozen (3 seeds)", "7B xenc capability (E, 3 seeds, H)", "7B frozen"),
                   ("E7 capability - A 7B LoRA", "7B xenc capability (E)", "7B LoRA (A)"),
                   ("E7 capability - 7B frozen", "7B xenc capability (E)", "7B frozen"),
                   ("E7 capability - E7 name-only", "7B xenc capability (E)", "7B xenc name-only (E abl.)"),
                   ("F kNN - E capability", "7B xenc kNN descriptor (F)", "7B xenc capability (E)"),
                   ("F kNN - A 7B LoRA", "7B xenc kNN descriptor (F)", "7B LoRA (A)"),
                   ("F kNN - kNN control", "7B xenc kNN descriptor (F)", "kNN accuracy matrix as router (F control)"),
                   ("J: 7B full FT - A 7B LoRA", "7B full FT (J, lr 5e-6)", "7B LoRA (A)"),
                   ("J: 7B full FT - 7B frozen", "7B full FT (J, lr 5e-6)", "7B frozen"),
                   ("L: 7B LoRA r64 - A 7B LoRA r8", "7B LoRA r64 (L, lr 5e-5)", "7B LoRA (A)"),
                   ("N: 7B xenc full FT - E7 xenc LoRA (3 seeds)", "7B xenc full FT (N, lr 2e-6)", "7B xenc capability (E, 3 seeds, H)"),
                   ("N: 7B xenc full FT - J 7B full FT", "7B xenc full FT (N, lr 2e-6)", "7B full FT (J, lr 5e-6)"),
                   ("M: 14B full FT - B 14B LoRA", "14B full FT FSDP (M, lr 5e-6)", "14B LoRA lr5e-5 (B)"),
                   ("M: 14B full FT - 14B frozen", "14B full FT FSDP (M, lr 5e-6)", "14B frozen"),
                   ("G: 14B xenc - B 14B LoRA", "14B xenc capability (G, lr 1e-4)", "14B LoRA lr5e-5 (B)"),
                   ("G: 14B xenc - 14B frozen", "14B xenc capability (G, lr 1e-4)", "14B frozen"),
                   ("G6: 14B xenc 6-ep - B 14B LoRA", "14B xenc capability 6-epoch schedule (G6, not primary)", "14B LoRA lr5e-5 (B)"),
                   ("G6: 14B xenc 6-ep - 14B frozen", "14B xenc capability 6-epoch schedule (G6, not primary)", "14B frozen"),
                   ("A 7B LoRA - 7B frozen", "7B LoRA (A)", "7B frozen"),
                   ("B 14B LoRA lr5e-5 - 14B frozen", "14B LoRA lr5e-5 (B)", "14B frozen"),
                   ("E1.5 capability - 1.5B frozen", "1.5B xenc capability (E)", "1.5B frozen")):
    if ARMS[a] and ARMS[b]:
        res["comparisons"][name] = compare(name, ARMS[a], ARMS[b])
OUT.write_text(json.dumps(res, indent=1, default=float))
print("->", OUT)
