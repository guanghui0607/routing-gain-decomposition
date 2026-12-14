#!/usr/bin/env python3
"""Open-source routers under the paper's 8x3 primary protocol (PLAN.md). Same machinery as
p1_published_routers_8x3/published_routers_8x3.py: eight stratified 70/30 redraws (split seeds 1001..1008),
pool-default MiniLM features (L2-normalized), every fit on the split's TRAINING rows only, predictions written in
the canonical split_<s>_head_<h>.npz layout and read by the unchanged predicted_task_hull.py comparator.

Each router is an adapter module scripts/adapters/<name>.py exposing
    SEEDS: int                      number of fit seeds (head-seed role)
    VARIANTS: list[str]             output names (one adapter may emit several, e.g. an ablation arm)
    fit_predict(ctx) -> dict[str, np.ndarray (n_test, n_models)]   higher = route there
where ctx is a dict: emb_train, emb_test, scores_train (NaN where invalid), valid_train, labels_train,
labels_test_unknown=None (test task labels are NOT given), costs (per model), model_names, seed, pool, workdir.
Usage: open_router_8x3.py --pool LRB --router saverouter [--draws 8] [--skip-predtask]"""
import argparse
import importlib.util
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.preprocessing import Normalizer

REPO = Path(__file__).resolve().parents[3]
for d in (REPO / "experiments" / "p1_seed_split_hull" / "scripts", REPO / "experiments" / "p1_predicted_task_hull" / "scripts",
          REPO / "routing" / "llmrouterbench" / "decomp", REPO / "routing" / "llmrouterbench"):
    sys.path.insert(0, str(d))
import seed_split_hull as SSH  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=sorted(SSH.POOLS))
    ap.add_argument("--router", required=True)
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--split-seed-base", type=int, default=1000)
    ap.add_argument("--out-dir", default=str(REPO / "experiments" / "p1_open_routers" / "results"))
    ap.add_argument("--skip-predtask", action="store_true")
    args = ap.parse_args()
    spec = importlib.util.spec_from_file_location(args.router, Path(__file__).parent / "adapters" / f"{args.router}.py")
    AD = importlib.util.module_from_spec(spec); spec.loader.exec_module(AD)
    import predicted_task_hull as PTH  # noqa: E402

    pool = SSH.load_pool(args.pool)
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    cfg = SSH.POOLS[args.pool]
    feat = np.load(REPO / cfg["features"][cfg["default_features"][0]]["path"]).astype(np.float32)
    if len(feat) != n_total:
        raise SystemExit(f"feature rows {len(feat)} != {n_total}; refusing to truncate")
    feat = Normalizer("l2").fit_transform(feat).astype(np.float32)
    scores_nan = np.where(pool["valid"] > 0, pool["scores"], np.nan)
    out_root = Path(args.out_dir) / args.pool
    split_seeds = [args.split_seed_base + i for i in range(1, args.draws + 1)]
    lam0 = {v: [] for v in AD.VARIANTS}
    t0 = time.time()
    for s in split_seeds:
        tr, te = SSH.stratified_split(pool["labels"], train_fraction, s)
        for h in range(AD.SEEDS):
            ctx = dict(emb_train=feat[tr], emb_test=feat[te], scores_train=scores_nan[tr], valid_train=pool["valid"][tr],
                       labels_train=pool["labels"][tr], costs=np.asarray(pool["costs"], float),
                       model_names=list(pool["models"]), seed=h, split_seed=s, pool=args.pool,
                       workdir=out_root / "work" / args.router / f"split_{s}_seed_{h}")
            ctx["workdir"].mkdir(parents=True, exist_ok=True)
            out = AD.fit_predict(ctx)
            for v in AD.VARIANTS:
                P = np.asarray(out[v], dtype=np.float64)
                if P.shape != (len(te), len(pool["models"])) or not np.isfinite(P).all():
                    raise RuntimeError(f"{v}: bad prediction shape {P.shape} or non-finite values")
                d = out_root / "predictions" / v; d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / f"split_{s}_head_{h}.npz", test_indices=te, predictions=P.astype(np.float32),
                                    model_names=np.asarray(pool["models"]), model_costs=pool["costs"])
                lt = pool["labels"][te]; pick = P.argmax(1)
                m = np.mean([pool["scores"][te][lt == t][np.arange((lt == t).sum()), pick[lt == t]].mean() for t in sorted(set(lt.tolist()))])
                lam0[v].append(100 * float(m))
                print(f"{args.pool} {v} split={s} seed={h}: lambda=0 macro {lam0[v][-1]:.2f}", flush=True)
    res = {"pool": args.pool, "router": args.router, "variants": {}, "split_seeds": split_seeds, "seeds": AD.SEEDS,
           "fit_seconds": time.time() - t0, "runtime": {"python": platform.python_version(), "numpy": np.__version__},
           "adapter_notes": getattr(AD, "NOTES", "")}
    for v in AD.VARIANTS:
        e = {"lambda0_macro_mean": float(np.mean(lam0[v]))}
        if not args.skip_predtask:
            po = out_root / "predicted_task_hull" / v
            sys.argv = ["predicted_task_hull.py", "--pool", args.pool, "--draws", str(args.draws), "--head-seeds",
                        str(AD.SEEDS), "--prediction-root", str(out_root / "predictions" / v), "--out-dir", str(po)]
            PTH.main()
            r = json.loads((po / f"predicted_task_hull_{args.pool}.json").read_text())
            for k in ("aggregate_router_gain_ge_1pp", "aggregate_all_budgets"):
                e[k] = r[k].get("router_minus_predicted")
            e["per_split"] = r.get("per_split")
            e["task_prediction_micro_mean"] = r["task_prediction"]["micro_mean"]
        res["variants"][v] = e
    (out_root / f"open_{args.router}.json").write_text(json.dumps(res, indent=1, default=SSH.serializable) + "\n")
    print("wrote", out_root / f"open_{args.router}.json", flush=True)


if __name__ == "__main__":
    main()
