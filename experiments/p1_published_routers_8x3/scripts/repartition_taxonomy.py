#!/usr/bin/env python3
"""Any pool under an embedding-derived (K-means) taxonomy, primary protocol.

Generalises orbf_refit_taxonomy.py to LRB, RB, FUSION and SPROUT: for each of
the eight stratified 70/30 redraws (stratified by the pool's SHIPPED task label,
so the redraw does not depend on the taxonomy), K-means(K, n_init=10,
random_state=split seed) is fitted on the L2-normalised MiniLM-384 embeddings of
the TRAINING rows; training rows take their cluster label, test rows the nearest
centroid; the stage-1 classifier and the per-cluster policy are fitted on the
training rows; the exact randomized hull and predicted_task_hull.evaluate_head are
unchanged. Arms: the supervised head (3 seeds) or the per-cluster ridge applied
through the predicted cluster (1 seed). Nadeau-Bengio corrected intervals.

The question it answers: is the ORBF ridge result (a per-cluster linear model
beating the per-cluster lookup under an embedding-derived taxonomy) specific to
that pool, or does it appear wherever the taxonomy is a quantisation of the
embedding the router reads?
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer

REPO = Path(__file__).resolve().parents[3]
for d in ("experiments/p1_seed_split_hull/scripts", "experiments/p1_predicted_task_hull/scripts",
          "experiments/p1_matched_budget_certificate/scripts", "routing/llmrouterbench/decomp", "routing/llmrouterbench"):
    sys.path.insert(0, str(REPO / d))
import seed_split_hull as SSH  # noqa: E402
import multisplit_headline as MH  # noqa: E402
from certificate import corrected_summary  # noqa: E402
import predicted_task_hull as PTH  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from published_routers_8x3 import ridge_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, choices=sorted(SSH.POOLS))
    ap.add_argument("--k", type=int, nargs="+", default=[30])
    ap.add_argument("--arm", choices=["head", "ridge"], default="ridge")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--split-seed-base", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=20260904)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    pool = SSH.load_pool(args.pool)
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    cfg = SSH.POOLS[args.pool]
    emb = np.load(REPO / cfg["features"][cfg["default_features"][0]]["path"]).astype(np.float32)
    assert len(emb) == n_total, (len(emb), n_total)
    emb = Normalizer("l2").fit_transform(emb).astype(np.float32)
    scores_nan = np.where(pool["valid"] > 0, pool["scores"], np.nan)
    out_root = Path(args.out_dir) if args.out_dir else REPO / "experiments/p1_published_routers_8x3/results" / f"{args.pool}_repartition_{args.arm}"
    out_root.mkdir(parents=True, exist_ok=True)
    split_seeds = [args.split_seed_base + i for i in range(1, args.draws + 1)]
    summary = {"protocol": {"pool": args.pool, "arm": args.arm, "stratification": "shipped task label",
                            "taxonomy": "KMeans(K, n_init=10, random_state=split_seed) on training-row MiniLM-384 (L2); test -> nearest centroid",
                            "stage1": "LogisticRegression(C=1) train rows -> training-fitted cluster", "draws": args.draws,
                            "split_seeds": split_seeds, "train_fraction": train_fraction},
               "runtime": {"python": platform.python_version(), "numpy": np.__version__}, "by_k": {}}
    from scipy.stats import t as st
    for K in args.k:
        t0 = time.time(); cells = []; task_rows = []
        for split_seed in split_seeds:
            train_idx, test_idx = SSH.stratified_split(pool["labels"], train_fraction, split_seed)
            km = KMeans(n_clusters=K, n_init=10, random_state=split_seed).fit(emb[train_idx])
            lab_train = np.array([f"c{K}_{c:02d}" for c in km.labels_])
            lab_test = np.array([f"c{K}_{c:02d}" for c in km.predict(emb[test_idx])])
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(emb[train_idx], lab_train)
            pred_test = clf.predict(emb[test_idx])
            tm = PTH.task_accuracy(lab_test, pred_test)
            task_rows.append({"split_seed": split_seed, "K": K, "micro": tm["micro"], "macro": tm["macro"]})
            hulls = PTH.build_policy_hulls(pool["scores"][train_idx], lab_train, pool["scores"][test_idx], lab_test, pred_test, pool["costs"])
            n_seeds = args.head_seeds if args.arm == "head" else 1
            for h in range(n_seeds):
                if args.arm == "head":
                    P = MH.train_head(emb[train_idx], emb[test_idx], pool["scores"][train_idx], pool["valid"][train_idx], h)
                else:
                    P = ridge_scores(emb[train_idx], emb[test_idx], scores_nan[train_idx], lab_train, pred_test, h)
                ev = PTH.evaluate_head(pool["scores"][test_idx], lab_test, P, pool["costs"], hulls)
                cells.append({"split_seed": split_seed, "head_seed": h, "summary_all": ev["summary_all"],
                              "summary_gain_ge_1pp": ev["summary_gain_ge_1pp"], "budget_rows": ev["all_budget_rows"]})
                print(f"{args.pool} {args.arm} K={K} split={split_seed} seed={h}: router-predicted {ev['summary_all']['router_minus_predicted']:+.3f}pp (task micro {100*tm['micro']:.1f}%)", flush=True)
        agg = PTH.aggregate(cells, "summary_all", args.bootstrap_seed, 20000)
        vals = np.asarray([r["router_minus_predicted"] for r in agg["split_summaries"]], float)
        ratio = (1 - train_fraction) / train_fraction
        one = corrected_summary(vals, ratio, 0.05); two = corrected_summary(vals, ratio, 0.025); crit = st.ppf(0.975, len(vals) - 1)
        nb = {"mean_pp": one["mean_pp"], "corrected_se_pp": one["corrected_se_pp"], "one_sided_upper_95_pp": one["one_sided_upper_95_pp"],
              "two_sided_95_pp": [two["mean_pp"] - crit * two["corrected_se_pp"], two["mean_pp"] + crit * two["corrected_se_pp"]],
              "n_negative_splits": int((vals < 0).sum()), "split_values_pp": vals.tolist()}
        summary["by_k"][str(K)] = {"task_prediction": task_rows, "aggregate_all_budgets": agg, "nadeau_bengio": nb, "seconds": time.time() - t0}
        print(f"==> {args.pool} {args.arm} K={K}: {nb['mean_pp']:+.3f}pp NB95 [{nb['two_sided_95_pp'][0]:+.3f},{nb['two_sided_95_pp'][1]:+.3f}] upper {nb['one_sided_upper_95_pp']:+.3f} neg {nb['n_negative_splits']}/8", flush=True)
        (out_root / "repartition.json").write_text(json.dumps(summary, indent=1, default=SSH.serializable) + "\n")


if __name__ == "__main__":
    main()
