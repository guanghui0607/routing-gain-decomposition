#!/usr/bin/env python3
"""Pre-registered duplicate audit (PLAN.md amendment 2). Per split: share of test queries whose normalized text
(lowercased, whitespace-collapsed) appears among the training queries; λ=0 macro gain of variant A over variant B
on duplicate vs non-duplicate test rows (per-task means over the subset, macro over tasks present).
Usage: dup_audit.py <pool> <pred_root> <variantA> <variantB> <out.json>"""
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "experiments" / "p1_seed_split_hull" / "scripts"))
import seed_split_hull as SSH  # noqa: E402

pool_name, root, A, B, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], sys.argv[4], Path(sys.argv[5])
pool = SSH.load_pool(pool_name); cfg = SSH.POOLS[pool_name]
rows = []
for part in ("train", "test"):
    rows += [json.loads(l) for l in open(SSH.ROUTING / cfg["split_dir"] / f"{part}.jsonl") if l.strip()]
assert len(rows) == len(pool["labels"]) and all(str(r["dataset"]) == str(l) for r, l in zip(rows, pool["labels"]))
norm = np.asarray([hashlib.sha1(re.sub(r"\s+", " ", str(r["query"]).lower()).strip().encode()).hexdigest() for r in rows])   # hashed: LRB has a 766k-char query
S = pool["scores"]; L = np.asarray(pool["labels"])


def macro(idx, pick):
    ts = sorted(set(L[idx].tolist()))
    return float(np.mean([S[idx[L[idx] == t], pick[L[idx] == t]].mean() for t in ts])) if len(idx) else float("nan")


res = {"pool": pool_name, "A": A, "B": B, "splits": []}
for f in sorted((root / A).glob("split_*_head_0.npz")):
    s = int(f.name.split("_")[1])
    a = np.load(f); b = np.load(root / B / f.name)
    te = a["test_indices"]; assert np.array_equal(te, b["test_indices"])
    tr = np.setdiff1d(np.arange(len(L)), te)
    dup = np.isin(norm[te], norm[tr])
    pa, pb = a["predictions"].argmax(1), b["predictions"].argmax(1)
    r = {"split": s, "dup_share": float(dup.mean())}
    for name, m in (("all", np.ones_like(dup)), ("dup", dup), ("nondup", ~dup)):
        idx = np.where(m)[0]
        r[f"gain_{name}_pp"] = 100 * (macro(te[idx], pa[idx]) - macro(te[idx], pb[idx])) if len(idx) else None
    res["splits"].append(r)
    print(r, flush=True)
for k in ("dup_share", "gain_all_pp", "gain_dup_pp", "gain_nondup_pp"):
    v = [x[k] for x in res["splits"] if x[k] is not None and np.isfinite(x[k])]
    res[f"mean_{k}"] = float(np.mean(v)) if v else None
print({k: v for k, v in res.items() if k.startswith("mean_")})
out.write_text(json.dumps(res, indent=1))
