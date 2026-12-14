#!/usr/bin/env python3
"""ORBF with the K-means taxonomy refitted inside every training split.

The shipped ORBF matrix carries cluster labels from one K-means fit on all
12,818 embeddings, test rows included (App. R of the manuscript). Two reviewers
asked what happens when the taxonomy is fitted on training rows only. This
script answers that under the primary protocol:

* eight stratified 70/30 redraws (split seeds 1001..1008), stratified by the
  NATIVE cell (aime, arenahard, ...) rather than by the constructed cluster, so
  the redraw does not depend on the taxonomy it is about to fit;
* per redraw: K-means(K, n_init=10, random_state=split seed) on the L2-normalised
  MiniLM-384 embeddings of the TRAINING rows; training rows take their cluster
  label, test rows the nearest centroid;
* stage-1 task classifier (LogisticRegression on the same embeddings) fitted on
  training rows to predict the training-fitted cluster label; per-cluster policy
  selected on training rows; exact randomized mixing hull; the supervised head
  (multisplit_headline.train_head) on raw MiniLM with three seeds, exactly as
  the shipped-taxonomy ORBF run;
* Nadeau-Bengio corrected intervals via certificate.corrected_summary.

Because the macro ruler (equal weight per cluster) is itself defined by the
per-split taxonomy, accuracies are not comparable across splits; only the
router-minus-lookup difference, read on the same split, is aggregated.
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

# predicted_task_hull imports SSH and computes SUPPORTED_POOLS at import; ORBF need not be registered
import predicted_task_hull as PTH  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
from published_routers_8x3 import ridge_scores  # noqa: E402

MATRIX = REPO / "routing/llmrouterbench/baselines/ORBF/ORBF_k30_matrix.npz"  # scores/costs/native labels only
EMB = REPO / "routing_artifacts/ORBF_minilm_384d.npy"


def load_orbf():
    z = np.load(MATRIX, allow_pickle=True)
    scores = np.vstack([np.asarray(z["tr_score"], float), np.asarray(z["te_score"], float)])
    native = np.concatenate([[str(x) for x in z["tr_native"]], [str(x) for x in z["te_native"]]])
    costs = np.nanmean(np.asarray(z["tr_cost"], float), axis=0)
    models = [str(x) for x in z["models"]]
    n_train = len(z["tr_score"])
    return {
        "scores": np.nan_to_num(scores, nan=0.0),
        "valid": (~np.isnan(scores)).astype(np.float32),
        "native": native,
        "costs": costs,
        "models": models,
        "n_train": n_train,
        "n_test": len(scores) - n_train,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, nargs="+", default=[30, 25, 40])
    ap.add_argument("--arm", choices=["head", "ridge"], default="head",
                    help="head: the supervised MLP (3 seeds); ridge: per-cluster ridge applied by predicted cluster (1 seed)")
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--head-seeds", type=int, default=3)
    ap.add_argument("--split-seed-base", type=int, default=1000)
    ap.add_argument("--bootstrap-seed", type=int, default=20260903)
    ap.add_argument("--out-dir", default=str(REPO / "experiments/p1_published_routers_8x3/results/ORBF_refit"))
    args = ap.parse_args()

    pool = load_orbf()
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    emb = Normalizer("l2").fit_transform(np.load(EMB).astype(np.float32)).astype(np.float32)
    assert len(emb) == n_total, (len(emb), n_total)
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    split_seeds = [args.split_seed_base + i for i in range(1, args.draws + 1)]
    summary = {"protocol": {
        "pool": "ORBF (re-cut LRB), taxonomy refitted per training split",
        "stratification": "native cell",
        "taxonomy": "KMeans(K, n_init=10, random_state=split_seed) on training-row MiniLM-384 (L2); test rows -> nearest centroid",
        "stage1": "LogisticRegression(C=1, lbfgs) train rows -> training-fitted cluster label",
        "arm": args.arm,
        "head": "multisplit_headline.train_head on raw MiniLM-384, seeds 0..H-1 (arm=head); per-cluster ridge by predicted cluster (arm=ridge)",
        "accounting": "exact randomized mixing hull, predicted_task_hull.evaluate_head unchanged",
        "draws": args.draws, "split_seeds": split_seeds, "head_seeds": list(range(args.head_seeds)),
        "train_fraction": train_fraction,
    }, "runtime": {"python": platform.python_version(), "numpy": np.__version__}, "by_k": {}}

    for K in args.k:
        t0 = time.time()
        cells = []
        task_rows = []
        for split_seed in split_seeds:
            train_idx, test_idx = SSH.stratified_split(pool["native"], train_fraction, split_seed)
            km = KMeans(n_clusters=K, n_init=10, random_state=split_seed).fit(emb[train_idx])
            lab_train = np.array([f"c{K}_{c:02d}" for c in km.labels_])
            lab_test = np.array([f"c{K}_{c:02d}" for c in km.predict(emb[test_idx])])
            # clusters with no test rows simply do not enter the macro; clusters with
            # no train rows cannot occur (labels come from the fitted train rows)
            clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(emb[train_idx], lab_train)
            pred_test = clf.predict(emb[test_idx])
            tm = PTH.task_accuracy(lab_test, pred_test)
            task_rows.append({"split_seed": split_seed, "K": K, "micro": tm["micro"], "macro": tm["macro"],
                              "n_test_clusters": int(len(set(lab_test.tolist())))})
            hulls = PTH.build_policy_hulls(pool["scores"][train_idx], lab_train, pool["scores"][test_idx], lab_test,
                                           pred_test, pool["costs"])
            n_seeds = args.head_seeds if args.arm == "head" else 1
            scores_nan = np.where(pool["valid"] > 0, pool["scores"], np.nan)
            for h in range(n_seeds):
                if args.arm == "head":
                    P = MH.train_head(emb[train_idx], emb[test_idx], pool["scores"][train_idx], pool["valid"][train_idx], h)
                else:
                    P = ridge_scores(emb[train_idx], emb[test_idx], scores_nan[train_idx], lab_train, pred_test, h)
                ev = PTH.evaluate_head(pool["scores"][test_idx], lab_test, P, pool["costs"], hulls)
                cells.append({"split_seed": split_seed, "head_seed": h, "summary_all": ev["summary_all"],
                              "summary_gain_ge_1pp": ev["summary_gain_ge_1pp"], "budget_rows": ev["all_budget_rows"]})
                hd = ev["summary_all"]
                print(f"K={K} split={split_seed} head={h}: router-predicted {hd['router_minus_predicted']:+.3f}pp "
                      f"(predicted-true {hd['predicted_minus_true']:+.3f}; task micro {100*tm['micro']:.1f}%)", flush=True)
        agg_all = PTH.aggregate(cells, "summary_all", args.bootstrap_seed, 20000)
        agg_g1 = PTH.aggregate(cells, "summary_gain_ge_1pp", args.bootstrap_seed + 1, 20000)
        vals = np.asarray([r["router_minus_predicted"] for r in agg_all["split_summaries"]], float)
        ratio = (1 - train_fraction) / train_fraction
        one = corrected_summary(vals, ratio, 0.05)
        two = corrected_summary(vals, ratio, 0.025)
        from scipy.stats import t as st
        crit = st.ppf(0.975, len(vals) - 1)
        nb = {"mean_pp": one["mean_pp"], "corrected_se_pp": one["corrected_se_pp"],
              "one_sided_upper_95_pp": one["one_sided_upper_95_pp"],
              "two_sided_95_pp": [two["mean_pp"] - crit * two["corrected_se_pp"], two["mean_pp"] + crit * two["corrected_se_pp"]],
              "n_negative_splits": int((vals < 0).sum()), "split_values_pp": vals.tolist()}
        summary["by_k"][str(K)] = {"task_prediction": task_rows, "aggregate_all_budgets": agg_all,
                                   "aggregate_router_gain_ge_1pp": agg_g1, "nadeau_bengio": nb,
                                   "seconds": time.time() - t0}
        print(f"==> K={K}: router-lookup {nb['mean_pp']:+.3f}pp, NB two-sided 95% "
              f"[{nb['two_sided_95_pp'][0]:+.3f},{nb['two_sided_95_pp'][1]:+.3f}], one-sided upper {nb['one_sided_upper_95_pp']:+.3f}, "
              f"negative splits {nb['n_negative_splits']}/8", flush=True)
        (out_root / "orbf_refit_taxonomy.json").write_text(json.dumps(summary, indent=1, default=SSH.serializable) + "\n")
        json.dump(cells, open(out_root / f"cells_K{K}.json", "w"), default=SSH.serializable)
        print(f"checkpoint -> {out_root / 'orbf_refit_taxonomy.json'}", flush=True)


if __name__ == "__main__":
    main()
