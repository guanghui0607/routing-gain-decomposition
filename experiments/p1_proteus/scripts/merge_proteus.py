#!/usr/bin/env python3
"""Aggregate PROTEUS cells and compare, split by split, under one decomposition.

Per pool (RB, SPROUT) and split (1001..1008, the seed_split_hull splits):
  proteus      the full reimplementation (tau-conditioned per-query mu, eq. 2 scoring); its PPO policy
               collapsed (mu nearly constant), so it is reported for the record only
  global_mu    the same stage-1 performance head under eq. 2 with one mu for all queries swept over
               [0, 1] (b = train accuracy per model, gamma = 3, the paper's fixed-gamma variant)
  perf_only    the same run's stage-1 performance head p(x), routed as argmax(p - lam*c) over the
               exact_hull_decomp lambda grid: isolates what the tau-conditioned policy adds
  head         the paper's MLP head on raw MiniLM-384 (p1_seed_split_hull; RB only, 3 heads averaged)
  avengers     Avengers-Pro cluster prior (p1_published_routers_8x3; 3 K-means seeds averaged)
Every method is scored with proteus.decompose_points (exact hull, gain >= 1pp over BS), raw and
router-hulled. Interval = Nadeau-Bengio corrected t over the 8 splits, with each pool's own train fraction.

usage: merge_proteus.py <proteus_cells_dir> <out.json>
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parents[3]
spec = importlib.util.spec_from_file_location("proteus", REPO / "experiments/p1_proteus/scripts/proteus.py")
PR = importlib.util.module_from_spec(spec)
spec.loader.exec_module(PR)
SSH = PR.SSH
from exact_hull_decomp import LAMS, macro  # noqa: E402

cells = Path(sys.argv[1])
SPLITS = list(range(1001, 1009))
COMP = {
    "head": {"RB": REPO / "experiments/p1_seed_split_hull/results_ec2/RB/predictions/RB/raw_minilm384"},
    "avengers": {p: REPO / f"experiments/p1_published_routers_8x3/results/{p}/predictions/avengers"
                 for p in ("RB", "SPROUT")},
}


def points_from_P(P, C, ds, cost):
    uds = sorted(set(ds))
    N = len(C)
    Cq = np.tile(cost, (N, 1))
    out = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        out.append((float(Cq[np.arange(N), rp].mean()), macro(C[np.arange(N), rp], ds, uds)))
    return out


def points_global_mu(P, C, ds, cost, b, gamma=3.0, n=101):
    """PROTEUS eq. 2 with one mu shared by all queries, swept over [0, 1]."""
    uds = sorted(set(ds))
    N = len(C)
    c_hat = (cost - cost.min()) / (cost.max() - cost.min())
    out = []
    for mu in np.linspace(0, 1, n):
        s = P + mu * b[None, :] - (1 - mu) ** gamma * c_hat[None, :]
        rp = s.argmax(1)
        out.append((float(cost[rp].mean()), macro(C[np.arange(N), rp], ds, uds)))
    return out


def nb(vals, tf):
    v = np.asarray(vals, float)
    J = len(v)
    if J < 2:
        return None
    h = stats.t.ppf(0.975, J - 1) * v.std(ddof=1) * np.sqrt(1 / J + (1 - tf) / tf)
    return [float(v.mean() - h), float(v.mean() + h)]


out = {}
for pool in ("RB", "SPROUT"):
    P0 = SSH.load_pool(pool)
    C_all = np.nan_to_num(P0["scores"], nan=0.0)
    labels = P0["labels"]
    cost = np.asarray(P0["costs"], float)
    n = len(labels)
    tf = P0["n_train"] / n
    per = {}
    for s in SPLITS:
        f = cells / f"proteus_{pool}_split_{s}_seed_0.json"
        if not f.exists():
            continue
        cell = json.loads(f.read_text())
        tr, te = SSH.stratified_split(labels, tf, s)
        z = np.load(cells / f"proteus_{pool}_split_{s}_seed_0.npz")
        assert np.array_equal(z["test_indices"], te)
        C, Ctr, ds, dtr = C_all[te], C_all[tr], labels[te], labels[tr]
        H, _ = PR.hulls(C, Ctr, ds, dtr, cost)
        b_prior = Ctr.mean(0)
        row = {"proteus": cell["summary"],
               "perf_only": PR.summarize(PR.decompose_points(points_from_P(z["P_test"], C, ds, cost), H)),
               "global_mu": PR.summarize(PR.decompose_points(points_global_mu(z["P_test"], C, ds, cost, b_prior), H)),
               "proteus_max_macro": cell["reference"]["max_macro"],
               "best_single": cell["reference"]["best_single_macro"],
               "oracle": cell["reference"]["oracle_macro"],
               "tau_range": cell["tau_range"], "gamma": cell["learned"]["gamma"]}
        for name, dirs in COMP.items():
            if pool not in dirs:
                continue
            sums = []
            for h in range(3):
                pf = dirs[pool] / f"split_{s}_head_{h}.npz"
                if not pf.exists():
                    continue
                q = np.load(pf, allow_pickle=True)
                assert np.array_equal(q["test_indices"], te), (name, pool, s)
                sm = PR.summarize(PR.decompose_points(points_from_P(q["predictions"], C, ds, cost), H))
                if sm:
                    sums.append(sm)
            if sums:
                row[name] = {k: float(np.mean([x[k] for x in sums])) for k in ("resid", "resid_rhull", "gain", "room")}
                row[name]["n_heads"] = len(sums)
        per[s] = row
    agg = {"n_splits": len(per), "train_fraction": tf, "per_split": per}
    for m in ("proteus", "perf_only", "global_mu", "head", "avengers"):
        for key in ("resid", "resid_rhull"):
            vals = [r[m][key] for r in per.values() if r.get(m)]
            if vals:
                agg[f"{m}/{key}"] = dict(mean=float(np.mean(vals)), n=len(vals), nb95=nb(vals, tf))
    for a, b in (("global_mu", "perf_only"), ("global_mu", "head"), ("perf_only", "head"), ("global_mu", "avengers"), ("perf_only", "avengers")):
        for key in ("resid", "resid_rhull"):
            d = [r[a][key] - r[b][key] for r in per.values() if r.get(a) and r.get(b)]
            if d:
                agg[f"{a}-{b}/{key}"] = dict(mean=float(np.mean(d)), n=len(d), nb95=nb(d, tf),
                                             n_positive=int(sum(x > 0 for x in d)))
    agg["proteus_max_macro_mean"] = float(np.mean([r["proteus_max_macro"] for r in per.values()])) if per else None
    agg["best_single_mean"] = float(np.mean([r["best_single"] for r in per.values()])) if per else None
    agg["oracle_mean"] = float(np.mean([r["oracle"] for r in per.values()])) if per else None
    out[pool] = agg

Path(sys.argv[2]).write_text(json.dumps(out, indent=1, default=float))
for pool, a in out.items():
    print(f"== {pool}: splits {a['n_splits']}, tf {a['train_fraction']:.3f}, PROTEUS max macro "
          f"{a['proteus_max_macro_mean']}, best-single {a['best_single_mean']}, oracle {a['oracle_mean']}")
    for k, v in a.items():
        if isinstance(v, dict) and "mean" in v:
            ci = v["nb95"]
            print(f"   {k:32s} {v['mean']:+.3f} " + (f"[{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "") +
                  (f" pos {v['n_positive']}/{v['n']}" if "n_positive" in v else f" n={v['n']}"))
