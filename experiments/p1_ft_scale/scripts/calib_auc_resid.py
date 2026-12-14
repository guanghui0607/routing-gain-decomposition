#!/usr/bin/env python3
"""Experiment I (ANALYSIS_PLAN_20261027.md): how much matched-budget within-task residual does a given
within-task AUC buy on LRB? Synthetic predictors with a controlled amount of planted truth, scored by the
same code as the real arms (MH.decompose(hull=True) -> summary resid; ft_scale.within_task_auc).

  (a) prior + truth : logit = logit(train per-task per-model accuracy) + beta * (y - 0.5) + N(0, 1)
  (b) E + truth     : logit = logit(p_E) + beta * (y - 0.5)          (real E capability predictions)
  (c) prior + difficulty : logit = logit(prior) + beta * (ybar_q - 0.5) + N(0, 1), ybar_q = the query's mean
                     score over valid models (truth common to all models; amendment to I)
Every predictor also gets the model-relative within-task AUC (rel_auc.py).
y is the observed (fractional) score of the test row, i.e. the planted term is oracle information; beta = 0
in (a) is a pure task-prior predictor plus noise, beta = 0 in (b) is E itself. Splits 0-4 and 42 as the
arms; across splits mean and Nadeau-Bengio 95% CI (3734/8714, t_{J-1}). Run on EC2 (CPU).
Usage: calib_auc_resid.py <dir with E npz/json> <out.json> [LRB|RB]  (RB uses the K E own-task cells)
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
SSH, MH = FS.SSH, FS.MH
spec2 = importlib.util.spec_from_file_location("rel_auc", HERE / "rel_auc.py")
RA = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(RA)
EDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2])
POOL = sys.argv[3] if len(sys.argv) > 3 else "LRB"
EPAT = {"LRB": "q7b_xencpack_capability_split_{s}_seed_0_lr0.0001_r8",
        "RB": "RB_q7b_xencpack_owntask_split_{s}_seed_0_lr0.0001_r8"}[POOL]
SPLITS = [0, 1, 2, 3, 4, 42]
BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
pool = SSH.load_pool(POOL)
FRAC = (len(pool["labels"]) - pool["n_train"]) / pool["n_train"]
SC = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
VA = pool["valid"].astype(np.float32)
LB = np.asarray(pool["labels"])
N = len(LB)
logit = lambda p: np.log(p) - np.log1p(-p)
sig = lambda z: 1.0 / (1.0 + np.exp(-z))


def split(s):
    if s == 42:
        return np.arange(pool["n_train"]), np.arange(pool["n_train"], N)
    return SSH.stratified_split(pool["labels"], 0.7, s)


def score(pred, tr, te):
    rows = MH.decompose(SC[tr], LB[tr], SC[te], LB[te], pred, pool["costs"], hull=True)
    st = MH.stats(rows)
    wauc, ncell = FS.within_task_auc(pred, SC[te], VA[te], LB[te])
    rauc, nrel = RA.relative_auc(pred, SC[te], VA[te], LB[te])
    return {"resid": None if st is None else float(st["resid"]), "within_auc": wauc, "n_cells": ncell,
            "relative_auc": rauc, "n_rel_cells": nrel, "n_retained": len(rows)}


def nb(v):
    v = np.asarray([x for x in v if x is not None], float)
    J = len(v)
    if J < 2:
        return None
    se = v.std(ddof=1) * np.sqrt(1 / J + FRAC)
    t = stats.t.ppf(0.975, J - 1)
    return {"mean": float(v.mean()), "nb95": [float(v.mean() - t * se), float(v.mean() + t * se)], "J": J}


res = {"betas": BETAS, "a_prior_plus_truth": {}, "b_E_plus_truth": {}, "c_prior_plus_difficulty": {}}
per = {"a": {b: [] for b in BETAS}, "b": {b: [] for b in BETAS}, "c": {b: [] for b in BETAS}}
for s in SPLITS:
    tr, te = split(s)
    rng = np.random.RandomState(1000 + s)
    prior = np.zeros((len(te), SC.shape[1]))
    for t in sorted(set(LB[te].tolist())):
        r = LB[tr] == t
        v = VA[tr][r].sum(0)
        acc = np.where(v > 0, (SC[tr][r] * VA[tr][r]).sum(0) / np.maximum(v, 1),
                       (SC[tr] * VA[tr]).sum(0) / np.maximum(VA[tr].sum(0), 1))
        prior[LB[te] == t] = acc
    z0 = logit(np.clip(prior, 0.02, 0.98))
    noise = rng.randn(*z0.shape)
    y = SC[te] - 0.5
    vv = VA[te] > 0
    ybar = (SC[te] * vv).sum(1) / np.maximum(vv.sum(1), 1)
    yd = np.repeat((ybar - 0.5)[:, None], SC.shape[1], axis=1)
    ez = EDIR / (EPAT.format(s=s) + ".npz")
    pe = np.load(ez, allow_pickle=True)
    assert np.array_equal(np.asarray(pe["test_indices"]), te), f"split {s}: E test indices differ"
    zE = logit(np.clip(np.asarray(pe["predictions"], float), 1e-4, 1 - 1e-4))
    # gate: construction (b) at beta = 0 is E itself and must reproduce E's own cell (resid, within-task AUC)
    ej = json.loads((EDIR / ez.name.replace(".npz", ".json")).read_text())
    r0 = score(np.asarray(pe["predictions"], float), tr, te)
    w0, _ = FS.within_task_auc(np.asarray(pe["predictions"], float), SC[te], VA[te], LB[te])
    assert abs(r0["resid"] - ej["summary"]["resid"]) < 1e-9, (s, r0["resid"], ej["summary"]["resid"])
    assert abs(w0 - ej["within_task_auc"]) < 1e-9, (s, w0, ej["within_task_auc"])
    print(f"split {s}: gate ok (E resid {r0['resid']:+.3f}, within-AUC {w0:.3f} reproduced)", flush=True)
    for b in BETAS:
        ra = score(sig(z0 + b * y + noise), tr, te)
        rb = score(sig(zE + b * y), tr, te)
        rc = score(sig(z0 + b * yd + noise), tr, te)
        per["a"][b].append(ra); per["b"][b].append(rb); per["c"][b].append(rc)
        f = lambda r: f"AUC {r['within_auc']:.3f} relAUC {r['relative_auc']} resid {r['resid']}"
        print(f"split {s} beta {b:4.2f} | a: {f(ra)} | b: {f(rb)} | c: {f(rc)}", flush=True)
for key, name in (("a", "a_prior_plus_truth"), ("b", "b_E_plus_truth"), ("c", "c_prior_plus_difficulty")):
    for b in BETAS:
        cells = per[key][b]
        res[name][str(b)] = {"within_auc": nb([c["within_auc"] for c in cells]), "resid": nb([c["resid"] for c in cells]),
                             "relative_auc": nb([c["relative_auc"] for c in cells]),
                             "per_split": cells}
OUT.write_text(json.dumps(res, indent=1, default=float))
print("->", OUT)
