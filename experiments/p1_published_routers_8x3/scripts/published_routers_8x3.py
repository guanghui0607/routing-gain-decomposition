#!/usr/bin/env python3
"""Published routers under the paper's 8x3 primary protocol.

The primary protocol of the ICLR manuscript (eight stratified 70/30 redraws,
split seeds 1001..1008, every transform fitted on training rows only, exact
randomized mixing hull, out-of-split predicted-task comparator) was run for the
paper's own supervised head only. This script runs three published routers
through the identical protocol so that "no tested router beats the lookup" can
be stated for them too, or falsified.

For every pool and split it fits each router on the training rows, from the
same cached MiniLM-384 vector the paper's reimplementations read
(L2-normalised), and writes per-model test scores in the canonical
``split_<split>_head_<head>.npz`` layout of ``seed_split_hull.py``. It then
calls ``predicted_task_hull.py`` with ``--prediction-root`` pointing at those
files, so the comparator, hull construction, budget sweep and aggregation are
byte-for-byte the code path used for the head.

Routers (``routing/llmrouterbench/routers/baseline_faithful.py``):

* ``avengers``  Avengers-Pro cluster prior. K-means (K=60, validation-selected
  on the committed LRB split) on the training embeddings; a test query's score
  for model m is the nearest cluster's train-mean correctness of m. At
  lambda=0 this selects the same model as ``ap_faithful(alpha=1, top_k=1)``;
  under the lambda sweep the cluster mean plays the role the head's sigmoid
  output plays. The K-means seed takes the head-seed role (three seeds).
* ``prox``      ProxRouter, k=200, 1/tau=2.0 (the committed configuration).
  Deterministic given the split; one seed.
* ``shnitzer``  Per-model kNN correctness, k=5, cosine. Deterministic; one seed.

* ``ridge``     the lambda=0 cross-fit arm of App. Q made deployable: one ridge
  regression per task from the query embedding to the per-model correctness
  vector, fitted on the training rows of that task (alpha chosen by an inner
  3-fold split on realised argmax score, grid 1/10/100/1000 as in
  gphi_crossfit.py), applied to a test query through its OUT-OF-SPLIT predicted
  task (the same stage-1 classifier the lookup uses). Deterministic; one seed.
  ``--router-feature raw_titan1024`` runs it on the Titan embedding for LRB.

Per-query router scores are in [0,1] for all routers (ridge outputs are clipped),
so the shared lambda grid of ``multisplit_headline.LAMS`` prices them exactly as
it prices the head.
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
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import Normalizer

REPO = Path(__file__).resolve().parents[3]
SSH_DIR = REPO / "experiments" / "p1_seed_split_hull" / "scripts"
PTH_DIR = REPO / "experiments" / "p1_predicted_task_hull" / "scripts"
ROUTING = REPO / "routing" / "llmrouterbench"
for d in (SSH_DIR, PTH_DIR, ROUTING / "decomp", ROUTING, ROUTING / "routers"):
    sys.path.insert(0, str(d))

import seed_split_hull as SSH  # noqa: E402

ORBF_POOLS = {
    # name: (matrix relative to routing/llmrouterbench, embedding relative to repo)
    "ORBF": ("baselines/ORBF/ORBF_k30_matrix.npz", "routing_artifacts/ORBF_minilm_384d.npy"),
    # same rows, scores and costs; T = the 12 native cells instead of the K-means clusters
    "ORBF_native": ("baselines/ORBF/ORBF_native_matrix.npz", "routing_artifacts/ORBF_minilm_384d.npy"),
}


def register_orbf(pool: str) -> None:
    """Register the re-cut-LRB pool exactly as p1_realtraffic_pool/run_pipeline.py does."""
    matrix_rel, emb_rel = ORBF_POOLS[pool]
    SSH.POOLS[pool] = {
        "split_dir": None,
        "matrix": matrix_rel,
        "metadata": None,
        "model_source": "matrix_npz",
        "cost_source": "train_mean_per_query_cost",
        "features": {
            "raw_minilm384": {
                "path": emb_rel,
                "leakage": "none",
                "transform": "l2_normalized_cache",
            }
        },
        "default_features": ["raw_minilm384"],
    }


def avengers_scores(
    emb_train: np.ndarray,
    emb_test: np.ndarray,
    scores_train_nan: np.ndarray,
    k_clusters: int,
    seed: int,
) -> np.ndarray:
    """Nearest-cluster per-model train-mean correctness (Avengers-Pro prior)."""
    n_models = scores_train_nan.shape[1]
    k = min(k_clusters, max(2, len(emb_train) // 20))
    km = KMeans(k, n_init=10, random_state=seed).fit(emb_train)
    labels = km.labels_
    centres = km.cluster_centers_
    valid = ~np.isnan(scores_train_nan)
    filled = np.where(valid, scores_train_nan, 0.0)
    acc = np.zeros((k, n_models), dtype=float)
    for c in range(k):
        member = labels == c
        if not member.any():
            continue
        num = filled[member].sum(0)
        den = valid[member].sum(0)
        acc[c] = np.where(den > 0, num / np.maximum(den, 1), 0.0)
    # cosine distance on L2-normalised vectors, as in ap_faithful
    nearest = np.argmax(emb_test @ centres.T, axis=1)
    return acc[nearest]


RIDGE_ALPHAS = (1.0, 10.0, 100.0, 1000.0)


def _pick_alpha(X: np.ndarray, Y: np.ndarray, rng: np.random.RandomState) -> float:
    n = len(X)
    if n < 6:
        return RIDGE_ALPHAS[-1]
    folds = np.array_split(rng.permutation(n), 3)
    best, best_a = -np.inf, RIDGE_ALPHAS[-1]
    for al in RIDGE_ALPHAS:
        tot = 0.0
        for f in folds:
            m = np.ones(n, bool); m[f] = False
            if m.sum() < 2:
                continue
            r = Ridge(alpha=al).fit(X[m], Y[m])
            tot += float(Y[f, r.predict(X[f]).argmax(1)].sum())
        if tot > best:
            best, best_a = tot, al
    return best_a


def ridge_scores(
    emb_train: np.ndarray,
    emb_test: np.ndarray,
    scores_train_nan: np.ndarray,
    labels_train: np.ndarray,
    predicted_test: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Per-task ridge (query embedding -> per-model correctness), applied by predicted task."""
    rng = np.random.RandomState(seed)
    filled = np.where(np.isnan(scores_train_nan), 0.0, scores_train_nan)
    P = np.zeros((len(emb_test), scores_train_nan.shape[1]), dtype=float)
    for task in sorted(set(predicted_test.tolist())):
        te = np.where(predicted_test == task)[0]
        tr = np.where(labels_train == task)[0]
        if len(tr) < 6:
            P[te] = filled[tr].mean(0) if len(tr) else filled.mean(0)
            continue
        al = _pick_alpha(emb_train[tr], filled[tr], rng)
        P[te] = Ridge(alpha=al).fit(emb_train[tr], filled[tr]).predict(emb_test[te])
    return np.clip(P, 0.0, 1.0)


def router_scores(
    name: str,
    emb_train: np.ndarray,
    emb_test: np.ndarray,
    scores_train_nan: np.ndarray,
    seed: int,
    k_clusters: int,
    labels_train=None,
    predicted_test=None,
) -> np.ndarray:
    if name == "ridge":
        return ridge_scores(emb_train, emb_test, scores_train_nan, labels_train, predicted_test, seed)
    if name == "avengers":
        return avengers_scores(emb_train, emb_test, scores_train_nan, k_clusters, seed)
    import baseline_faithful as BF  # noqa: E402  (imports torch; keep lazy)

    if name == "prox":
        return BF.proxrouter(emb_train, emb_test, scores_train_nan, k=200, inv_tau=2.0)
    if name == "shnitzer":
        return BF.shnitzer(emb_train, emb_test, scores_train_nan, k=5)
    raise ValueError(name)


SEEDS_PER_ROUTER = {"avengers": 3, "prox": 1, "shnitzer": 1, "ridge": 1, "head": 3,
                    "head_task": 3, "shnitzer_cv": 1}
SHNITZER_KS = (5, 10, 20, 50, 100, 200)


def shnitzer_cv_scores(emb_train, emb_test, scores_train_nan, labels_train, seed=0):
    """Shnitzer kNN with k chosen by an inner 3-fold split on realised macro accuracy (train rows only)."""
    import baseline_faithful as BF
    rng = np.random.RandomState(seed)
    n = len(emb_train); perm = rng.permutation(n); folds = np.array_split(perm, 3)
    filled = np.where(np.isnan(scores_train_nan), 0.0, scores_train_nan)
    best, best_k = -np.inf, SHNITZER_KS[0]
    for k in SHNITZER_KS:
        tot = 0.0
        for f in folds:
            m = np.ones(n, bool); m[f] = False
            if m.sum() <= k: continue
            P = BF.shnitzer(emb_train[m], emb_train[f], scores_train_nan[m], k=k)
            pick = P.argmax(1); lab = labels_train[f]
            tot += float(np.mean([filled[f][lab == t][np.arange((lab == t).sum()), pick[lab == t]].mean() for t in sorted(set(lab.tolist()))]))
        if tot > best: best, best_k = tot, k
    P = BF.shnitzer(emb_train, emb_test, scores_train_nan, k=best_k)
    return P, best_k


def head_task_scores(emb_train, emb_test, pool, train_idx, test_idx, labels_train, predicted_test, seed):
    """The paper's MLP head on [embedding, one-hot task]: true task on train rows, predicted task on test rows."""
    import multisplit_headline as MH
    tasks = sorted(set(labels_train.tolist()))
    idx = {t: i for i, t in enumerate(tasks)}
    def onehot(labels):
        Z = np.zeros((len(labels), len(tasks)), dtype=np.float32)
        for r, t in enumerate(labels):
            if t in idx: Z[r, idx[t]] = 1.0
        return Z
    Xtr = np.hstack([emb_train, onehot(labels_train)]).astype(np.float32)
    Xte = np.hstack([emb_test, onehot(predicted_test)]).astype(np.float32)
    return MH.train_head(Xtr, Xte, pool["scores"][train_idx], pool["valid"][train_idx], seed)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pool", required=True, choices=sorted(set(SSH.POOLS) | set(ORBF_POOLS)))
    parser.add_argument("--routers", nargs="+", default=["avengers", "prox", "shnitzer"],
                        choices=sorted(SEEDS_PER_ROUTER))
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--split-seed-base", type=int, default=1000)
    parser.add_argument("--ap-clusters", type=int, default=60)
    parser.add_argument("--router-feature", default=None,
                        help="Feature label from seed_split_hull.POOLS[pool]['features'] for the ROUTER "
                             "(stage 1 always uses the pool default). Default: pool default.")
    parser.add_argument("--tag", default="", help="Suffix for the router output directory.")
    parser.add_argument("--out-dir", default=str(REPO / "experiments" / "p1_published_routers_8x3" / "results"))
    parser.add_argument("--skip-predtask", action="store_true",
                        help="Only write the prediction files; do not run predicted_task_hull.py.")
    args = parser.parse_args()

    if args.pool in ORBF_POOLS:
        register_orbf(args.pool)
    import predicted_task_hull as PTH  # noqa: E402  (after registration)

    pool = SSH.load_pool(args.pool)
    n_total = pool["n_train"] + pool["n_test"]
    train_fraction = pool["n_train"] / n_total
    cfg = SSH.POOLS[args.pool]
    feature_cfg = cfg["features"][cfg["default_features"][0]]
    stage1 = np.load(REPO / feature_cfg["path"]).astype(np.float32)
    if len(stage1) != n_total:
        raise SystemExit(f"{args.pool}: feature rows {len(stage1)} != data rows {n_total}; refusing to truncate")
    stage1 = Normalizer("l2").fit_transform(stage1).astype(np.float32)
    if args.router_feature and args.router_feature != cfg["default_features"][0]:
        rf_cfg = cfg["features"][args.router_feature]
        features = np.load(REPO / rf_cfg["path"]).astype(np.float32)
        if len(features) != n_total:
            raise SystemExit(f"{args.pool}: router feature rows {len(features)} != {n_total}")
        features = Normalizer("l2").fit_transform(features).astype(np.float32)
        router_feature_label = args.router_feature
    else:
        features = stage1
        router_feature_label = cfg["default_features"][0]
    scores_nan = np.where(pool["valid"] > 0, pool["scores"], np.nan)

    out_root = Path(args.out_dir) / args.pool
    out_root.mkdir(parents=True, exist_ok=True)
    split_seeds = [args.split_seed_base + i for i in range(1, args.draws + 1)]
    manifest = {
        "protocol": {
            "pool": args.pool,
            "draws": args.draws,
            "split_seeds": split_seeds,
            "train_fraction": train_fraction,
            "stratification": "native_dataset",
            "features": feature_cfg["path"],
            "router_feature": router_feature_label,
            "feature_transform": "l2_normalized",
            "routers": {
                "avengers": {"kmeans_clusters": args.ap_clusters, "seeds": list(range(SEEDS_PER_ROUTER["avengers"])),
                             "score": "nearest-cluster train-mean correctness"},
                "prox": {"k": 200, "inv_tau": 2.0, "seeds": [0]},
                "shnitzer": {"k": 5, "metric": "cosine", "seeds": [0]},
                "ridge": {"alphas": list(RIDGE_ALPHAS), "per": "out-of-split predicted task", "seeds": [0]},
                "head_task": {"input": "[embedding, one-hot task]; true task on train, predicted task on test", "seeds": [0, 1, 2]},
                "shnitzer_cv": {"k_grid": list(SHNITZER_KS), "selection": "inner 3-fold on train macro at lambda=0", "seeds": [0]},
            },
            "fit": "training rows only, per redraw",
            "comparator": "predicted_task_hull.py with --prediction-root (unchanged code path)",
        },
        "runtime": {"python": platform.python_version(), "platform": platform.platform(), "numpy": np.__version__},
        "pool": {"N": n_total, "M": len(pool["models"]), "D": len(set(pool["labels"].tolist()))},
        "routers": {},
    }

    for router in args.routers:
        t0 = time.time()
        rname = router + args.tag
        if router == "head":
            pth_out = out_root / "predicted_task_hull" / rname
            sys.argv = ["predicted_task_hull.py", "--pool", args.pool, "--draws", str(args.draws),
                        "--head-seeds", str(SEEDS_PER_ROUTER["head"]), "--out-dir", str(pth_out)]
            PTH.main()
            result = json.loads((pth_out / f"predicted_task_hull_{args.pool}.json").read_text())
            entry = {"n_seeds": SEEDS_PER_ROUTER["head"], "note": "predicted_task_hull.py head refit on raw pool-default features"}
            for key in ("aggregate_router_gain_ge_1pp", "aggregate_all_budgets"):
                entry[key] = result[key].get("router_minus_predicted")
            manifest["routers"][rname] = entry
            (out_root / "manifest.json").write_text(json.dumps(manifest, indent=1, default=SSH.serializable) + "\n")
            continue
        pred_dir = out_root / "predictions" / rname
        pred_dir.mkdir(parents=True, exist_ok=True)
        n_seeds = SEEDS_PER_ROUTER[router]
        lam0_macro = []
        for split_seed in split_seeds:
            train_idx, test_idx = SSH.stratified_split(pool["labels"], train_fraction, split_seed)
            labels_train = pool["labels"][train_idx]
            predicted_test = None
            if router in ("ridge", "head_task"):
                clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(stage1[train_idx], labels_train)
                predicted_test = clf.predict(stage1[test_idx])
            if router in ("head_task",) and predicted_test is None:
                clf = LogisticRegression(C=1.0, max_iter=2000, solver="lbfgs").fit(stage1[train_idx], labels_train)
                predicted_test = clf.predict(stage1[test_idx])
            chosen_k = None
            for head_seed in range(n_seeds):
                if router == "head_task":
                    P = head_task_scores(features[train_idx], features[test_idx], pool, train_idx, test_idx,
                                         labels_train, predicted_test, head_seed)
                elif router == "shnitzer_cv":
                    P, chosen_k = shnitzer_cv_scores(features[train_idx], features[test_idx], scores_nan[train_idx], labels_train, head_seed)
                    print(f"{args.pool} shnitzer_cv split={split_seed}: chosen k={chosen_k}", flush=True)
                else:
                    P = router_scores(router, features[train_idx], features[test_idx],
                                      scores_nan[train_idx], head_seed, args.ap_clusters,
                                      labels_train=labels_train, predicted_test=predicted_test)
                if P.shape != (len(test_idx), len(pool["models"])):
                    raise RuntimeError(f"{router}: prediction shape {P.shape}")
                if not np.isfinite(P).all():
                    raise RuntimeError(f"{router}: non-finite scores")
                np.savez_compressed(
                    pred_dir / f"split_{split_seed}_head_{head_seed}.npz",
                    test_indices=test_idx,
                    predictions=P.astype(np.float32),
                    model_names=np.asarray(pool["models"]),
                    model_costs=pool["costs"],
                )
                # lambda=0 sanity read: macro accuracy of the argmax pick over test tasks
                pick = P.argmax(1)
                labels_test = pool["labels"][test_idx]
                per_task = [pool["scores"][test_idx][labels_test == t, :][np.arange((labels_test == t).sum()), pick[labels_test == t]].mean()
                            for t in sorted(set(labels_test.tolist()))]
                lam0_macro.append(100.0 * float(np.mean(per_task)))
                print(f"{args.pool} {router} split={split_seed} seed={head_seed}: lambda=0 macro {lam0_macro[-1]:.2f}", flush=True)
        entry = {
            "n_seeds": n_seeds,
            "prediction_dir": str(pred_dir.relative_to(REPO)) if pred_dir.is_relative_to(REPO) else str(pred_dir),
            "lambda0_macro_mean": float(np.mean(lam0_macro)),
            "fit_seconds": time.time() - t0,
        }
        if not args.skip_predtask:
            pth_out = out_root / "predicted_task_hull" / rname
            sys.argv = [
                "predicted_task_hull.py", "--pool", args.pool, "--draws", str(args.draws),
                "--head-seeds", str(n_seeds), "--prediction-root", str(pred_dir), "--out-dir", str(pth_out),
            ]
            PTH.main()
            result = json.loads((pth_out / f"predicted_task_hull_{args.pool}.json").read_text())
            for key in ("aggregate_router_gain_ge_1pp", "aggregate_all_budgets"):
                agg = result[key].get("router_minus_predicted")
                entry[key] = agg
                if agg:
                    print(f"{args.pool} {router} {key}: router-predicted {agg['mean']:+.3f}pp "
                          f"boot95 [{agg['bootstrap_95_ci_for_mean'][0]:+.3f},{agg['bootstrap_95_ci_for_mean'][1]:+.3f}] "
                          f"t95 [{agg['t_95_ci_for_mean'][0]:+.3f},{agg['t_95_ci_for_mean'][1]:+.3f}]", flush=True)
            entry["task_prediction_micro_mean"] = result["task_prediction"]["micro_mean"]
        entry["router_feature"] = router_feature_label
        manifest["routers"][rname] = entry
        # merge with an existing manifest so concurrent runs on one pool do not clobber each other
        mpath = out_root / "manifest.json"
        if mpath.exists():
            try:
                old = json.loads(mpath.read_text())
                for k, v in old.get("routers", {}).items():
                    manifest["routers"].setdefault(k, v)
            except Exception:
                pass
        mpath.write_text(json.dumps(manifest, indent=1, default=SSH.serializable) + "\n")
        print(f"checkpoint -> {out_root / 'manifest.json'}", flush=True)


if __name__ == "__main__":
    main()
