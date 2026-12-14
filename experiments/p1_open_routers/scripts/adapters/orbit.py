"""ORBIT toolbox (github.com/LAMDA-Model-Reuse/ORBIT, MIT, commit 7f3e770) routers under the 8x3 protocol.

Re-implementations (ORBIT is a third-party toolbox; official EquiRouter / OmniRouter repos return 404).
ORBIT's method classes are called directly; ORBIT's data loaders, splits, embedder and evaluation are bypassed.
Paths (no code is copied from ORBIT):
    ORBIT_SRC        ORBIT checkout                 (default /opt/or_orbit/src)
    ORBIT_BGE_DIR    BAAI/bge-base-en-v1.5 snapshot  (default /opt/or_orbit/models/bge-base-en-v1.5)
    ORBIT_CACHE      bge embedding + HF cache dir    (default /opt/or_orbit/cache)
See NOTES for exactly what each variant emits."""
import json
import logging
import os
import sys
import time
import types
from pathlib import Path

import numpy as np

SEEDS = int(os.environ.get("ORBIT_SEEDS", "1"))  # 1, not 3: measured ~16 min/split-seed on LRB (RM-Softmax 300 epochs), ~3x on RB -> 8x3 far exceeds 6 h
VARIANTS = ["equirouter", "omnirouter", "uniroute", "routefm", "causal_rmsoftmax"]

ORBIT_SRC = Path(os.environ.get("ORBIT_SRC", "/opt/or_orbit/src"))
BGE_DIR = Path(os.environ.get("ORBIT_BGE_DIR", "/opt/or_orbit/models/bge-base-en-v1.5"))
CACHE = Path(os.environ.get("ORBIT_CACHE", "/opt/or_orbit/cache"))

NOTES = (
    "ORBIT re-implementations (commit 7f3e770df945), method classes called directly on our per-split data; ORBIT "
    "defaults from configs/benchmarks/llmrouterbench.json merged with configs/routers/<M>.json, device=cpu, "
    "ORBIT seed = 10*split_seed + head_seed. Training matrices: X = pool MiniLM-384 (L2), y_perf = our fractional "
    "scores, y_cost = our per-model constant cost broadcast over rows and divided by its max (ORBIT's LLMRouterBench "
    "convention: cost / global max). Invalid cells: NaN kept for methods that mask natively (UniRoute, RouteFM); "
    "filled with 0.0 for EquiRouter, OmniRouter, RM-Softmax, matching ORBIT's own LLMRouterBench loader (None score "
    "-> 0.0). No internal validation/selection in any of these methods (fixed epochs), so none carved out. "
    "Emitted scores: equirouter = BaseNet performance head output (MSE + rank_weight 50 pairwise loss; its separate "
    "cost MLP is trained as in ORBIT but not emitted); omnirouter = gamma*sigmoid(linear perf head) + (1-gamma)*top-50 "
    "kNN mean performance (gamma=0.6; cost blend not emitted); uniroute = 1 - cluster-prob @ per-cluster error "
    "features (K=10 kmeans on train, LearnedMap); routefm = frozen released RouteFM-BGE checkpoint "
    "(AIGNLAI/RouteFM, pinned HF revision, routefm-router 3e23c7d) score_mean, context = the ENTIRE training split "
    "(ORBIT default context_size=all), target_batch_size=128; RouteFM's checkpoint requires its own encoder, so "
    "routefm uses BAAI/bge-base-en-v1.5 normalized CLS embeddings of the query text (ORBIT CreateBGEBaseEnV15, "
    "max_length 512 -- the encoder's positional limit; truncation counts recorded below), NOT MiniLM; frozen, "
    "deterministic, so identical across head seeds; note the released checkpoint config has context_scale_max=1024 while ORBIT's default full-split context is far larger (LRB 8.7k, RB 25k rows), i.e. the released model is run beyond its training context scale, as ORBIT itself does; causal_rmsoftmax = RM-Softmax policy probabilities "
    "softmax(f(x, lambda=0)) -- the method folds cost into a lambda-conditioned choice trained over 30 lambdas in "
    "[0, 1000] (ORBIT default, on max-normalized costs); lambda=0 is its pure-quality component (U = y_perf), and the "
    "hull's lambda grid prices cost on top. Probabilities are a policy, not calibrated accuracies. SEEDS=1 (one ORBIT "
    "seed per split) because 8 splits x 3 seeds exceeded the 6 h budget (RM-Softmax ~15 min/fit on LRB, ~3x on RB)."
)


def _orbit():
    """Import ORBIT method modules without executing methods/__init__.py (it imports every router incl. ones
    needing unrelated deps). Nothing in ORBIT is modified; download_dataset and Embedder are replaced in
    methods.base's namespace so that BaseRouter.__init__ neither loads ORBIT data nor builds an encoder."""
    if "methods.base" in sys.modules:
        return sys.modules["methods.base"]
    sys.path.insert(0, str(ORBIT_SRC))
    pkg = types.ModuleType("methods"); pkg.__path__ = [str(ORBIT_SRC / "methods")]
    sys.modules["methods"] = pkg
    import importlib
    base = importlib.import_module("methods.base")

    class _NoEmbedder:
        def __init__(self, args):
            pass

        def run_embed(self, *a, **k):
            raise RuntimeError("ORBIT embedder must not be used: features are supplied by the 8x3 driver")

    base.Embedder = _NoEmbedder
    base.download_dataset = lambda args: (None, None, list(args["_model_list"]))
    for m in ("EquiRouter", "OmniRouter", "UniRoute", "RouteFM", "CausalRouter"):
        importlib.import_module(f"methods.{m}")
    logging.getLogger().setLevel(logging.WARNING)
    return base


def _cfg(router_json, model_names, seed, extra=None):
    bench = json.loads((ORBIT_SRC / "configs/benchmarks/llmrouterbench.json").read_text())
    router = json.loads((ORBIT_SRC / "configs/routers" / router_json).read_text())
    cfg = dict(bench); cfg.update(router)  # ORBIT main.load_config: router overrides benchmark (shallow)
    cfg.update(extra or {})
    cfg["device"] = "cpu"; cfg["seed"] = int(seed); cfg["_model_list"] = list(model_names)
    mult = int(os.environ.get("ORBIT_EPOCH_MULT", "1"))      # convergence check (PLAN.md 2026-10-31); default unchanged
    if mult != 1 and isinstance(cfg.get("training"), dict) and "epochs" in cfg["training"]:
        cfg["training"] = dict(cfg["training"], epochs=int(cfg["training"]["epochs"]) * mult)
    return cfg


def _wrap(cls):
    class Wrapped(cls):
        def _prepare_training_data(self):
            X, yp, yc = self._p1_data
            self._training_cost_bounds = (np.nanmin(yc, 0).astype(np.float32), np.nanmax(yc, 0).astype(np.float32))
            return X, yp, yc
    Wrapped.__name__ = cls.__name__
    return Wrapped


def _fit(cls, cfg, X, yp, yc):
    r = _wrap(cls)(cfg)
    r._p1_data = (np.ascontiguousarray(X, np.float32), np.asarray(yp, np.float32), np.asarray(yc, np.float32))
    r.train()
    return r


# ---------------- BGE features for RouteFM (frozen encoder over all rows; no labels used) ----------------
_BGE = {}


def _bge_features(pool):
    global NOTES
    if pool in _BGE:
        return _BGE[pool]
    CACHE.mkdir(parents=True, exist_ok=True)
    f, meta_f = CACHE / f"{pool}_bge768.npy", CACHE / f"{pool}_bge768.json"
    if not f.exists():
        import torch
        import seed_split_hull as SSH
        from utils.embedding import CreateBGEBaseEnV15
        from transformers import AutoTokenizer
        sd = SSH.ROUTING / SSH.POOLS[pool]["split_dir"]
        recs = [json.loads(l) for p in ("train.jsonl", "test.jsonl") for l in open(sd / p) if l.strip()]
        texts = [str(r["query"]) for r in recs]
        tok = AutoTokenizer.from_pretrained(str(BGE_DIR))
        lens = np.array([len(tok(t, add_special_tokens=True, truncation=False)["input_ids"]) for t in texts])
        embed_fn, dim = CreateBGEBaseEnV15(model_dir=str(BGE_DIR), device="cpu")
        order = np.argsort(lens, kind="stable"); out = np.zeros((len(texts), dim), np.float32); t0 = time.time()
        with torch.inference_mode():
            for i in range(0, len(texts), 32):  # ORBIT RouteFM.json embeddings.batch_size = 32; sorted to cut padding
                idx = order[i:i + 32]
                out[idx] = embed_fn([texts[j] for j in idx]).cpu().numpy()
                if i % 3200 == 0:
                    print(f"[orbit] bge {pool} {i}/{len(texts)} {time.time()-t0:.0f}s", flush=True)
        np.save(f, out)
        meta = {"n_rows": len(texts), "n_tokens_gt_512": int((lens > 512).sum()), "frac_gt_512": float((lens > 512).mean()),
                "max_tokens": int(lens.max()), "labels": [r["dataset"] for r in recs], "seconds": time.time() - t0}
        meta_f.write_text(json.dumps(meta))
    meta = json.loads(meta_f.read_text())
    E = np.load(f)
    _BGE[pool] = (E, meta)
    NOTES += (f" [routefm {pool}: bge-base input truncated at its 512-token limit on {meta['n_tokens_gt_512']}/"
              f"{meta['n_rows']} rows ({100*meta['frac_gt_512']:.2f}%), max {meta['max_tokens']} tokens.]")
    return _BGE[pool]


def _split_indices(ctx):
    """Recover the split's row indices (ctx carries features, not indices) and assert they match ctx."""
    import seed_split_hull as SSH
    from sklearn.preprocessing import Normalizer
    pool = SSH.load_pool(ctx["pool"])
    tr, te = SSH.stratified_split(pool["labels"], pool["n_train"] / (pool["n_train"] + pool["n_test"]), ctx["split_seed"])
    cfg = SSH.POOLS[ctx["pool"]]
    feat = Normalizer("l2").fit_transform(np.load(SSH.REPO / cfg["features"][cfg["default_features"][0]]["path"]).astype(np.float32))
    assert np.allclose(feat[tr], ctx["emb_train"], atol=1e-6) and np.allclose(feat[te], ctx["emb_test"], atol=1e-6)
    assert (pool["labels"][tr] == ctx["labels_train"]).all()
    return tr, te, pool["labels"]


_ROUTEFM = {}


def fit_predict(ctx, skip_routefm=False):
    base = _orbit()
    import methods.EquiRouter as EQ, methods.OmniRouter as OM, methods.UniRoute as UR, methods.RouteFM as RF, methods.CausalRouter as CR
    names = ctx["model_names"]; Xtr, Xte = ctx["emb_train"], ctx["emb_test"]
    S_nan = np.asarray(ctx["scores_train"], np.float32); S0 = np.nan_to_num(S_nan, nan=0.0)
    if np.nanmin(S_nan) < 0 or np.nanmax(S_nan) > 1:
        raise ValueError("scores outside [0,1]")
    c = np.asarray(ctx["costs"], np.float64); c = (c / c.max()).astype(np.float32)
    C = np.broadcast_to(c, S0.shape).copy()
    seed = 10 * int(ctx["split_seed"]) + int(ctx["seed"])
    out, tim = {}, {}

    t = time.time(); r = _fit(EQ.EquiRouter, _cfg("EquiRouter.json", names, seed), Xtr, S0, C)
    out["equirouter"] = r.predict(Xte)[0]; tim["equirouter"] = time.time() - t

    t = time.time(); r = _fit(OM.OmniRouter, _cfg("OmniRouter.json", names, seed), Xtr, S0, C)
    out["omnirouter"] = r.predict(Xte)[0]; tim["omnirouter"] = time.time() - t

    t = time.time(); r = _fit(UR.UniRoute, _cfg("UniRoute.json", names, seed), Xtr, S_nan, C)
    out["uniroute"] = r.predict(Xte)[0]; tim["uniroute"] = time.time() - t

    t = time.time()
    if skip_routefm:
        pass
    elif ctx["split_seed"] not in _ROUTEFM:  # frozen + deterministic: identical for every head seed
        E, meta = _bge_features(ctx["pool"])
        tr, te, labels = _split_indices(ctx)
        assert list(labels) == meta["labels"], "bge rows not aligned with pool rows"
        rcfg = _cfg("RouteFM.json", names, seed)
        rcfg["embeddings"] = dict(rcfg["embeddings"], text_model_dir=str(BGE_DIR))
        rcfg["routefm"] = dict(rcfg["routefm"], cache_dir=str(CACHE / "hf"))
        r = _fit(RF.RouteFMRouter, rcfg, E[tr], S_nan, C)
        assert r.context_query.shape[1] == len(tr), "RouteFM context is not the full training split"
        _ROUTEFM.clear(); _ROUTEFM[ctx["split_seed"]] = r.predict(E[te])[0]
    if not skip_routefm:
        out["routefm"] = _ROUTEFM[ctx["split_seed"]]
    tim["routefm"] = time.time() - t

    t = time.time(); r = _fit(CR.RMSoftmax, _cfg("RMSoftmax.json", names, seed), Xtr, S0, C)
    _, probs = r.predict(Xte, lambda_val=0.0, return_probs=True)
    out["causal_rmsoftmax"] = probs; tim["causal_rmsoftmax"] = time.time() - t

    print("[orbit] split", ctx["split_seed"], "seed", ctx["seed"], "fit+predict seconds",
          {k: round(v, 1) for k, v in tim.items()}, flush=True)
    return {k: np.asarray(v, np.float64) for k, v in out.items()}
