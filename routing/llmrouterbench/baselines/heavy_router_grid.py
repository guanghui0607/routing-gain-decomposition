#!/usr/bin/env python3
"""Matched-budget hyperparameter grid for the two heavy learned routers.

Why this exists
---------------
App. `apx:heavyrouter` trains RouterDC and GraphRouter under the paper's
protocol, but each at a single configuration. A router that is merely
under-tuned mechanically shrinks `rtr - taskpol`, which is the very quantity
the within-task claim rests on -- so a single config cannot distinguish "heavy
routers do not recover within-task signal" from "we did not tune them". This
sweeps both routers over a grid and reports the decomposition for the
VALIDATION-SELECTED best config of each, alongside the full grid so the spread
is visible.

Selection discipline
--------------------
Every config is scored on a validation slice carved out of the TRAIN half
(`--val-frac 0.1`, the same slice the paper's own protocol uses). The winner is
the argmax of that validation score -- val macro AvgAcc for RouterDC, their own
macro-F1 checkpoint rule for GraphRouter, since that is what each trainer
already writes. Selection is always WITHIN a router, so the two routers' scales
never have to be compared. Test scores are computed for every config but are
NEVER used to select -- the grid's test column exists to show what
selection-on-val cost us, which is itself the honest quantity. Selecting on test
would manufacture exactly the advantage this experiment is meant to grant the
baselines fairly.

One subtlety inside GraphRouter's grid: `--select-metric` changes *which*
quantity the checkpoint rule maximises, so the recorded validation score is
macro-F1 for half the grid (order 0.01-0.05) and val macro AvgAcc for the other
half (order 60-70). A single argmax over all 18 would therefore pick from the
macro half by unit, not by merit. So GraphRouter is selected WITHIN each
checkpoint rule and both winners are reported; RouterDC has one rule and one
winner.

Grids
-----
RouterDC (their dual-contrastive + cluster losses, mdeberta-v3-base):
  lr in {2e-5, 5e-5, 1e-4}         x steps in {1000, 3000}
  cluster-loss-weight in {0.0, 1.0} (0 = ablate their cluster term)
  = 12 configs; the published-default cell is lr 5e-5 / 1000 / 1.0.
GraphRouter (their heterogeneous GNN edge predictor):
  lr in {1e-3, 3e-4, 1e-4}         x hidden in {8, 32, 128}
  x select-metric in {f1, macro}
  = 18 configs; the published-default cell is lr 3e-4 / hidden 8 / f1.

Both grids widen the published setting in both directions rather than only
upward, so the default is interior, not a floor.

Usage:
  python3 heavy_router_grid.py --router routerdc   --out-dir <scratch>/grid
  python3 heavy_router_grid.py --router graphrouter --out-dir <scratch>/grid
Writes: <out-dir>/<router>_grid.json  (+ per-config npz/json from the trainers)
"""
import argparse
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent          # .../baselines
H = HERE.parent                                  # .../llmrouterbench
REPO = H.parents[1]

SPLIT = H / "baselines/AvengersPro/data/seed42_split0.7"
REF = H / "router_data/supervised_pca96_seed42.p_te.npz"
EMB = REPO / "routing_artifacts/ec2_minilm_384d.npy"
EVAL = HERE / "routerdc/eval_protocol.py"

ROUTERDC_GRID = [
    dict(lr=lr, steps=st, cluster_loss_weight=cw)
    for lr, st, cw in itertools.product([2e-5, 5e-5, 1e-4], [1000, 3000], [0.0, 1.0])
]
GRAPHROUTER_GRID = [
    dict(lr=lr, hidden=hd, select_metric=sm)
    for lr, hd, sm in itertools.product([1e-3, 3e-4, 1e-4], [8, 32, 128], ["f1", "macro"])
]
DEFAULTS = {
    "routerdc": dict(lr=5e-5, steps=1000, cluster_loss_weight=1.0),
    "graphrouter": dict(lr=3e-4, hidden=8, select_metric="f1"),
}


def tag(cfg):
    return "_".join(f"{k}{v}" for k, v in sorted(cfg.items())).replace(".", "p")


def train(router, cfg, out_npz, log):
    """Run the committed trainer verbatim; only CLI flags differ per config."""
    if router == "routerdc":
        cmd = [sys.executable, "-u", str(HERE / "routerdc/train_routerdc_lrb.py"),
               "--train-jsonl", str(SPLIT / "train.jsonl"),
               "--test-jsonl", str(SPLIT / "test.jsonl"),
               "--ref-npz", str(REF), "--out-npz", str(out_npz),
               "--lr", str(cfg["lr"]), "--steps", str(cfg["steps"]),
               "--cluster-loss-weight", str(cfg["cluster_loss_weight"]),
               "--val-frac", "0.1", "--seed", "42"]
    else:
        cmd = [sys.executable, "-u", str(HERE / "graphrouter/train_graphrouter_lrb.py"),
               "--train-jsonl", str(SPLIT / "train.jsonl"),
               "--test-jsonl", str(SPLIT / "test.jsonl"),
               "--ref-npz", str(REF), "--query-emb", str(EMB),
               "--out-npz", str(out_npz),
               "--lr", str(cfg["lr"]), "--hidden", str(cfg["hidden"]),
               "--select-metric", cfg["select_metric"],
               "--val-frac", "0.1", "--seed", "42"]
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def evaluate(name, p_npz, out_json, log):
    cmd = [sys.executable, "-u", str(EVAL), "--p-npz", str(p_npz),
           "--ref-npz", str(REF), "--train-jsonl", str(SPLIT / "train.jsonl"),
           "--test-jsonl", str(SPLIT / "test.jsonl"),
           "--name", name, "--out-json", str(out_json)]
    with open(log, "w") as f:
        r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    return r.returncode


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--router", choices=["routerdc", "graphrouter"], required=True)
    ap.add_argument("--out-dir", required=True)
    # RouterDC fine-tunes mdeberta end-to-end (~25 steps/min on an A10G), so the
    # 12-cell grid is ~16h serial. --configs runs a subset so the grid can be
    # spread over several GPU instances; the shards' JSONs are then merged by
    # index. The grid definition itself is unchanged, so a shard is a strict
    # subset of the same 12 cells, never a reduced grid.
    ap.add_argument("--configs", default=None,
                    help="comma-separated 0-based indices into the grid "
                         "(default: all)")
    ap.add_argument("--tag", default="", help="suffix for the output JSON name")
    a = ap.parse_args()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    full = ROUTERDC_GRID if a.router == "routerdc" else GRAPHROUTER_GRID
    if a.configs:
        keep = [int(x) for x in a.configs.split(",")]
        bad = [i for i in keep if not 0 <= i < len(full)]
        if bad:
            raise SystemExit(f"--configs out of range for a {len(full)}-cell "
                             f"grid: {bad}")
        grid = [full[i] for i in keep]
        print(f"[shard] {len(grid)}/{len(full)} cells: indices {keep}", flush=True)
    else:
        grid = full
    dflt = DEFAULTS[a.router]

    results = []
    for i, cfg in enumerate(grid):
        t = tag(cfg)
        npz = od / f"{a.router}_{t}.npz"
        ev = od / f"{a.router}_{t}_eval.json"
        print(f"[{i+1}/{len(grid)}] {a.router} {cfg}", flush=True)
        rc = train(a.router, cfg, npz, od / f"{a.router}_{t}_train.log")
        if rc != 0 or not npz.exists():
            print(f"    TRAIN FAILED rc={rc} -- recorded as failed, not skipped",
                  flush=True)
            results.append(dict(cfg=cfg, is_default=(cfg == dflt),
                                status="train_failed", rc=rc))
            continue
        # The two trainers name their validation score differently: RouterDC
        # writes `val_macro` (val macro AvgAcc), GraphRouter writes
        # `best_val_f1` (their macro-F1 checkpoint rule, or val macro when run
        # with --select-metric macro). Both are val-only quantities; we select
        # within a router, never across, so the scales need not be comparable.
        z = np.load(npz, allow_pickle=True)
        key = next((k for k in ("val_macro", "best_val_f1") if k in z), None)
        if key is None:
            raise SystemExit(
                f"{npz.name}: no validation score in npz (keys {list(z)}); "
                "refusing to select a config without one")
        val = float(z[key])
        rc2 = evaluate(f"{a.router}_{t}", npz, ev, od / f"{a.router}_{t}_eval.log")
        if rc2 != 0 or not ev.exists():
            print(f"    EVAL FAILED rc={rc2}", flush=True)
            results.append(dict(cfg=cfg, is_default=(cfg == dflt), val_score=val,
                                val_key=key, status="eval_failed", rc=rc2))
            continue
        e = json.loads(ev.read_text())
        s = e.get("decomp_summary")
        rec = dict(cfg=cfg, is_default=(cfg == dflt), status="ok",
                   val_score=val, val_key=key,
                   test_macro_l0=(e.get("lambda0") or {}).get("macro"),
                   n_points=(s or {}).get("n_points", 0),
                   gain_median=(s or {}).get("gain_median"),
                   within_median=(s or {}).get("within_median"),
                   within_range=(s or {}).get("within_range"),
                   between_median=(s or {}).get("between_median"),
                   share_median=(s or {}).get("share_median"),
                   orc_room_median=(s or {}).get("orc_room_median"))
        results.append(rec)
        print(f"    val[{key}] {val:.2f}  test@l0 {rec['test_macro_l0']}  "
              f"within(med) {rec['within_median']}  pts {rec['n_points']}",
              flush=True)

    # On a shard, per-shard "best by val" is meaningless -- selection must see
    # the whole grid. Write the shard's rows and let the merge step select.
    if a.configs:
        dest = od / f"{a.router}_grid_shard{a.tag or ''}.json"
        dest.write_text(json.dumps(
            dict(router=a.router, shard_of=len(full),
                 config_indices=[int(x) for x in a.configs.split(",")],
                 grid=results), indent=1))
        print(f"[+] wrote shard {dest} ({len(results)} cells); selection "
              "deferred to the merge over all shards", flush=True)
        return

    ok = [r for r in results if r["status"] == "ok" and not np.isnan(r["val_score"])]
    # GraphRouter's --select-metric changes the UNIT of the recorded validation
    # score (macro-F1 vs val macro AvgAcc), so select within each checkpoint
    # rule and report every winner rather than argmax-ing across units.
    strata = {}
    for r in ok:
        s = str(r["cfg"].get("select_metric", "default"))
        if s not in strata or r["val_score"] > strata[s]["val_score"]:
            strata[s] = r
    best = max(ok, key=lambda r: r["val_score"]) if ok else None
    out = dict(router=a.router, n_configs=len(grid),
               n_ok=len(ok), n_failed=len(grid) - len(ok),
               selection="argmax validation score on a 10% train carve-out "
                         "(RouterDC: val macro AvgAcc; GraphRouter: their "
                         "macro-F1 checkpoint rule); selected within each "
                         "checkpoint rule, since --select-metric changes the "
                         "score's unit; test never used to select",
               default_cfg=dflt, best_by_val_per_rule=strata,
               best_by_val=best, grid=results)
    if best:
        # Does ANY config in the grid clear a positive within-task residual?
        wm = [r["within_median"] for r in ok if r["within_median"] is not None]
        out["max_within_median_over_grid"] = max(wm) if wm else None
        out["n_configs_with_positive_within"] = sum(1 for x in wm if x > 0)
        for s, r in sorted(strata.items()):
            print(f"\n[=] best by val within rule '{s}': {r['cfg']} "
                  f"val {r['val_score']:.2f} test@l0 {r['test_macro_l0']} "
                  f"within(med) {r['within_median']}")
        print(f"[=] over {len(wm)} evaluable configs: max within(med) "
              f"{out['max_within_median_over_grid']}, "
              f"{out['n_configs_with_positive_within']} positive")
    dest = od / f"{a.router}_grid.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"[+] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
