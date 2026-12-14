"""PRE-REGISTERED ABLATION (PLAN.md amendment 2): SaveRouter with the query residual fitted on the dense MiniLM-384
features (L2-normalized, from the driver) INSTEAD of TF-IDF text features; everything else identical to saverouter.py.

SaveRouter (Lai et al., arXiv 2609.37402, "Routing Should Pay for Itself") under the 8x3 protocol.

Uses the OFFICIAL package (github.com/LAMDA-Model-Reuse/SaveRouter, installed from a pinned clone into its own venv;
import name `saverouter`). Everything below mirrors `saverouter/pipeline.py::run_benchmark` with the paper profile
`llmrouterbench` (identical to `routerbench`), except the two documented protocol changes (split, K = M).

Variants
  saverouter           y_m(x) = mu_{g(x),m} + gamma * h_m(psi_res(x))   (FixedKSparseRouter.predict_scores)
  saverouter_taskonly  y_m(x) = mu_{g(x),m}                             ("w/o Query Residual", paper Table 2a),
                       read from the SAME fitted router (router.group_scores_[g(x)]), i.e. gamma = 0.
"""
import json
from pathlib import Path

import numpy as np

SEEDS = 1
VARIANTS = ["saverouter_dense"]

PROFILE = dict(prior_strength=40.0, prior_ridge_alpha=10.0, residual_ridge_alpha=200.0, residual_gamma=2.0,
               min_model_observations=8, seed=42, acquisition_beta=0.35, acquisition_prior_strength=10.0,
               prior_alpha=1.0, prior_beta=1.0, seed_stride=1009, group_strategy="auto", n_groups=None,
               include_dense_context=False)

NOTES = (
    "Official SaveRouter package (pinned git clone, see runtime file saverouter_meta.json in each workdir), paper "
    "profile 'llmrouterbench' (= 'routerbench'): prior_strength 40, prior_ridge_alpha 10, residual_ridge_alpha 200, "
    "residual_gamma 2.0, min_model_observations 8, seed 42, acquisition beta 0.35 / prior_strength 10 / Beta(1,1), "
    "seed_stride 1009, reset_each_pass. "
    "FULL SUPERVISION: simulate_fixed_k_supervision(..., k = n_models), so every training row reveals every model's "
    "outcome (density 1.0; acquisition order is then irrelevant because fit() lexsorts observations). Rewards are the "
    "pool's (fractional where applicable) training scores; no cost passed to the collector (costs only enter "
    "SaveRouter's own cost-aware routing, which we do not use - the hull lambda-grid prices cost). "
    "GROUPS: SaveRouter's own GroupAssigner(strategy='auto', seed=42) fitted on the training rows with labels = "
    "ctx['labels_train']; it fits LogisticRegression(C=10, class_weight='balanced', max_iter=1000) on the grouping "
    "representation and keeps label groups if training accuracy >= 0.8 and <= 128 classes (else latent KMeans; the "
    "chosen strategy and training accuracy are logged per split). Test rows get the classifier's predicted group - "
    "this is SaveRouter's own unseen-query assignment, no test labels used. Grouping representation = the pool-default "
    "MiniLM-384 (all-MiniLM-L6-v2) features, L2-normalized by the driver, matching SaveRouter's MiniLMEncoder("
    "normalize_embeddings=True). "
    "RESIDUAL FEATURES: SaveRouter's TextFeatureEncoder (word 1-2gram TF-IDF max 30k, min_df 2 + char_wb 3-5 TF-IDF "
    "max 30k, min_df 3, sublinear tf), fitted on the TRAINING rows' full query text (no truncation), "
    "include_dense_context=False as in the LLMRouterBench/RouterBench profiles. Query text is read from the pool's "
    "committed train/test JSONL ('query' field) in committed row order; split indices are recomputed with the same "
    "seed_split_hull.stratified_split and checked against ctx labels and embeddings. "
    "SCORES: saverouter = router.predict_scores (unclipped, as the paper's final equation); saverouter_taskonly = "
    "router.group_scores_[predicted group] (the 'w/o Query Residual' arm: residual term dropped, same fit). "
    "Protocol differences from the paper: 70/30 stratified redraws instead of 20/80 seed-42 split; K = M instead of "
    "K = 4 (full supervision, as pre-registered). "
    "SPROUT (no committed JSONL): text from experiments/p1_proteus/data/sprout_prompts.jsonl (key, prompt), asserted "
    "to list exactly the matrix tr_key + te_key in pool row order; labels from the matrix tr_ds + te_ds."
)

_TEXT_CACHE = {}


def _pool_texts(pool):
    if pool not in _TEXT_CACHE:
        import seed_split_hull as SSH  # on sys.path via the driver
        cfg = SSH.POOLS[pool]
        if pool == "SPROUT" and not cfg.get("split_dir"):
            _TEXT_CACHE[pool] = _sprout_texts(SSH, cfg)
            return _TEXT_CACHE[pool]
        if not cfg.get("split_dir"):
            raise RuntimeError(f"{pool}: no committed JSONL with query text")
        d = SSH.ROUTING / cfg["split_dir"]
        rows = []
        for part in ("train", "test"):
            with open(d / f"{part}.jsonl") as f:
                rows += [json.loads(l) for l in f if l.strip()]
        texts = [str(r["query"]) for r in rows]
        labels = np.asarray([str(r["dataset"]) for r in rows])
        if any(not t.strip() for t in texts):
            raise RuntimeError(f"{pool}: empty query text")
        _TEXT_CACHE[pool] = (texts, labels)
    return _TEXT_CACHE[pool]


SPROUT_PROMPTS = "experiments/p1_proteus/data/sprout_prompts.jsonl"   # fields: key, prompt


def _sprout_texts(SSH, cfg):
    """SPROUT has no committed train/test JSONL. Pool rows = matrix tr rows then te rows (load_pool; va excluded).
    Text comes from sprout_prompts.jsonl, which must list exactly tr_key + te_key in that order (asserted, no
    re-ordering, no dropping). Labels = matrix tr_ds + te_ds, checked against load_pool by _split_indices."""
    z = np.load(SSH.ROUTING / cfg["matrix"], allow_pickle=True)
    keys = [str(k) for k in z["tr_key"]] + [str(k) for k in z["te_key"]]
    with open(SSH.REPO / SPROUT_PROMPTS) as f:
        rows = [json.loads(l) for l in f if l.strip()]
    pkeys = [str(r["key"]) for r in rows]
    if len(set(keys)) != len(keys):
        raise RuntimeError("SPROUT: matrix keys not unique")
    if pkeys != keys:
        raise RuntimeError(f"SPROUT: prompt-file key order ({len(pkeys)} rows) differs from matrix tr_key+te_key ({len(keys)})")
    texts = [str(r["prompt"]) for r in rows]
    if any(not t.strip() for t in texts):
        raise RuntimeError("SPROUT: empty query text")
    labels = np.asarray([str(x) for x in z["tr_ds"]] + [str(x) for x in z["te_ds"]])
    return texts, labels


_POOL_CACHE = {}


def _split_indices(ctx, labels_all):
    import seed_split_hull as SSH
    if ctx["pool"] not in _POOL_CACHE:
        _POOL_CACHE[ctx["pool"]] = SSH.load_pool(ctx["pool"])
    pool = _POOL_CACHE[ctx["pool"]]
    n_tr, n_te = len(ctx["labels_train"]), len(ctx["emb_test"])
    frac = pool["n_train"] / (pool["n_train"] + pool["n_test"])
    tr, te = SSH.stratified_split(pool["labels"], frac, ctx["split_seed"])
    if len(tr) != n_tr or len(te) != n_te:
        raise RuntimeError("recomputed split sizes differ from ctx")
    if not np.array_equal(np.asarray(pool["labels"])[tr], np.asarray(ctx["labels_train"])):
        raise RuntimeError("recomputed train labels differ from ctx")
    if not np.array_equal(np.asarray(pool["labels"]), labels_all):
        raise RuntimeError("JSONL row order differs from pool row order")
    return tr, te


def fit_predict(ctx):
    import saverouter
    from saverouter import FixedKSparseRouter, GroupAssigner, TextFeatureEncoder, simulate_fixed_k_supervision

    texts, labels_all = _pool_texts(ctx["pool"])
    tr, te = _split_indices(ctx, labels_all)
    # embedding cross-check: the driver's emb rows must be the pool features at tr/te
    import seed_split_hull as SSH
    from sklearn.preprocessing import Normalizer
    cfg = SSH.POOLS[ctx["pool"]]
    feat = np.load(SSH.REPO / cfg["features"][cfg["default_features"][0]]["path"]).astype(np.float32)
    feat = Normalizer("l2").fit_transform(feat).astype(np.float32)
    if not (np.allclose(feat[tr], ctx["emb_train"]) and np.allclose(feat[te], ctx["emb_test"])):
        raise RuntimeError("recomputed split rows do not match ctx embeddings")
    texts_tr = [texts[i] for i in tr]
    texts_te = [texts[i] for i in te]

    S = np.asarray(ctx["scores_train"], dtype=np.float64)  # NaN where invalid
    n_models = S.shape[1]
    if not np.isfinite(S).all():
        raise RuntimeError("full supervision with k = n_models needs every training pair observed")
    X_grp_tr = np.asarray(ctx["emb_train"], dtype=np.float32)
    X_grp_te = np.asarray(ctx["emb_test"], dtype=np.float32)

    p = PROFILE
    assigner = GroupAssigner(strategy=p["group_strategy"], n_groups=p["n_groups"], seed=p["seed"])
    g_tr = assigner.fit_predict(X_grp_tr, np.asarray(ctx["labels_train"]).astype(str))
    g_te = assigner.predict(X_grp_te)

    C_tr = np.asarray(ctx["emb_train"], dtype=np.float64)   # ablation: dense residual features
    C_te = np.asarray(ctx["emb_test"], dtype=np.float64)

    sup = simulate_fixed_k_supervision(
        S, g_tr, costs=None, k=n_models, seed=p["seed"], beta=p["acquisition_beta"],
        prior_strength=p["acquisition_prior_strength"], prior_alpha=p["prior_alpha"], prior_beta=p["prior_beta"],
        seed_stride=p["seed_stride"], reset_each_pass=True,
        query_ids=[str(i) for i in tr], model_ids=list(ctx["model_names"]))
    if sup.n_observations != S.size or sup.density != 1.0:
        raise RuntimeError(f"not full supervision: {sup.n_observations} obs, density {sup.density}")
    router = FixedKSparseRouter(
        prior_strength=p["prior_strength"], prior_ridge_alpha=p["prior_ridge_alpha"],
        residual_ridge_alpha=p["residual_ridge_alpha"], residual_gamma=p["residual_gamma"],
        min_model_observations=p["min_model_observations"]).fit(C_tr, sup)

    full = router.predict_scores(C_te, group_ids=g_te)
    task_only = router.group_scores_[g_te].copy()

    meta = {"saverouter_version": getattr(saverouter, "__version__", None),
            "saverouter_file": saverouter.__file__, "group_strategy": assigner.strategy_,
            "group_training_accuracy": assigner.training_accuracy_, "n_groups": int(router.n_groups_),
            "n_train_labels": int(len(set(np.asarray(ctx["labels_train"]).tolist()))),
            "residual_models": len(router.residual_models_), "context_dim": int(C_tr.shape[1]),
            "training_summary": router.training_summary_, "profile": p,
            "test_group_hist": np.bincount(g_te, minlength=router.n_groups_).tolist()}
    Path(ctx["workdir"], "saverouter_dense_meta.json").write_text(json.dumps(meta, indent=1, default=str) + "\n")
    print(f"[saverouter_dense] split {ctx['split_seed']}: groups={assigner.strategy_} acc={assigner.training_accuracy_:.4f} "
          f"G={router.n_groups_} ctx_dim={C_tr.shape[1]} residual_models={len(router.residual_models_)}", flush=True)
    return {"saverouter_dense": full}
