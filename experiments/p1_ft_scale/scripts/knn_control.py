#!/usr/bin/env python3
"""Pre-registered F control (ANALYSIS_PLAN_20261027.md, F): the kNN accuracy matrix used directly as the router's
predictions (no network), scored like every arm. Same neighbour construction as xenc_pack's F descriptor
(knn_accuracy: k = 32, same dataset, 5-fold cross-fit inside inner-train, test = mean over the five 4/5 pools;
MiniLM embeddings), same splits and validation carve-out. Missing values (no valid neighbour) fall back to the
model's inner-train accuracy on the query's dataset. Usage (EC2 CPU): knn_control.py <out.json>"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("xenc_pack", HERE / "xenc_pack.py")
XP = importlib.util.module_from_spec(spec)
spec.loader.exec_module(XP)
FS, SSH, MH = XP.FS, XP.SSH, XP.MH
spec2 = importlib.util.spec_from_file_location("rel_auc", HERE / "rel_auc.py")
RA = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(RA)

pool = SSH.load_pool("LRB")
SC = np.nan_to_num(pool["scores"], nan=0.0).astype(np.float32)
VA = pool["valid"].astype(np.float32)
LB = np.asarray(pool["labels"])
N = len(LB)
EMB = np.load(FS.REPO / XP.EMB["LRB"]).astype(np.float32)
out = {}
for s in (0, 1, 2, 3, 4, 42):
    tr, te = (np.arange(pool["n_train"]), np.arange(pool["n_train"], N)) if s == 42 else \
        SSH.stratified_split(pool["labels"], 0.7, s)
    a, b = SSH.stratified_split(LB[tr], 0.85, 0)
    ti, vi = tr[a], tr[b]
    acc = XP.knn_accuracy(EMB, LB, SC, VA, ti, np.concatenate([vi, te]), k=32)
    tacc = XP.task_accuracy(SC[ti], VA[ti], LB[ti])
    P = acc[te].copy()
    for j, t in enumerate(LB[te]):
        bad = ~np.isfinite(P[j])
        P[j, bad] = tacc.get(t, np.full(SC.shape[1], 0.5))[bad]
    P = np.clip(np.nan_to_num(P, nan=0.5), 1e-4, 1 - 1e-4)
    rows = MH.decompose(SC[tr], LB[tr], SC[te], LB[te], P, pool["costs"], hull=True)
    st = MH.stats(rows)
    w, _ = FS.within_task_auc(P, SC[te], VA[te], LB[te])
    r, _ = RA.relative_auc(P, SC[te], VA[te], LB[te])
    out[s] = {"resid": None if st is None else st["resid"], "within_auc": w, "relative_auc": r,
              "n_retained": len(rows), "rows": rows}
    od = Path(sys.argv[1]).parent / "knnctrl_cells"; od.mkdir(exist_ok=True)
    stem = f"q7b_knnctrl_split_{s}_seed_0"          # cell format read by analyze_E_20261029.py
    np.savez_compressed(od / f"{stem}.npz", test_indices=te, predictions=P.astype(np.float32),
                        model_names=np.asarray(pool["models"]), model_costs=np.asarray(pool["costs"], float))
    (od / f"{stem}.json").write_text(json.dumps({"summary": st, "budget_rows": rows, "split_seed": s,
                                                  "arm": "knn_control"}, default=float))
    print(f"split {s}: resid {out[s]['resid']} within-AUC {w:.3f} relative-AUC {r:.3f} retained {len(rows)}", flush=True)
Path(sys.argv[1]).write_text(json.dumps(out, indent=1, default=float))
