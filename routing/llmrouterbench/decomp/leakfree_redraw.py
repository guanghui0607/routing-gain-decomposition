#!/usr/bin/env python3
"""Strictly leak-free repeated re-draws of the LRB/RB train/test partition.

Why this exists
---------------
App. AN (`multisplit_headline.py`) re-draws the split and refits PCA-96 inside
each draw's train half. That closes the *second* projection only: its source,
the 1024-d multiview cache, was itself standardised and PCA-fit on the
committed train half, and ~70% of each re-draw's test rows ARE committed-train
rows. So the re-draw features still passed through a projection that saw them.

The obvious fix -- refit the whole chain per split -- needs the 9088-d 7-view
parent, which was not preserved (only its PCA projections survive).

This script closes the leak a different and stricter way: run the re-draws on
representations that have **no fitted preprocessing at all**. A sentence
encoder is a per-query map: cache row i depends only on query i, never on the
split. Standardisation and PCA are the only split-dependent steps in the
headline pipeline, so dropping them removes the leak *by construction* rather
than by refitting. Nothing here is fit outside a train half:

    LRB  raw MiniLM-384      (per-query encoder, no PCA, no scaler)
    LRB  raw Titan-1024      (ditto, non-truncating, different provider)
    LRB  raw Cohere-1536     (ditto)
    LRB  multiview PCA-96    (the shipped basis -- LEAKY, kept as the contrast)
    RB   raw MiniLM-384      (already leak-free in App. AN: RB has no PCA cache)

The head itself is refit inside every draw (its 15% validation carve-out comes
off that draw's train half only), and the comparators are the committed
estimator verbatim. So on the raw-encoder rows, split -> features -> head ->
comparator is clean end to end.

Two questions this answers
--------------------------
Q1 (leak):   does the re-draw conclusion survive with the leak removed?
Q2 (#6):     the published bootstrap resamples datasets but conditions on one
             fitted pipeline. Refitting the head in every draw gives an
             interval that integrates over training noise too. We report the
             spread across draws for both, so the conditional interval can be
             labelled as such.

Design notes
------------
* Split seed and head seed are DECOUPLED here. App. AN used one integer for
  both, confounding split variance with training variance (see
  experiments/p1_head_seed_noise). Each draw d is run with head seeds
  {0,1,2} so the two sources are separable: between-draw variance at fixed
  head seed vs. between-seed variance at fixed draw.
* No [:N] truncation anywhere: every cache is asserted to match the pool's row
  count exactly, and every query in the pool is used.
* The estimator is imported from the committed module, not reimplemented, so a
  drift between this and the published number is impossible.

Usage:  python3 leakfree_redraw.py [--draws 8] [--seeds 3] [--pool LRB]
Writes: ../results/leakfree_redraw.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pareto_macro import _score_tables, _load_jsonl       # noqa: E402
import multisplit_headline as MH                          # noqa: E402

REPO = H.parents[1]

# (pool, split dir, committed p_te npz (models + cost_by_m only),
#  [(feature label, path, leaky?)])
POOLS = {
    "LRB": (
        "baselines/AvengersPro/data/seed42_split0.7",
        "router_data/supervised_pca96_seed42.p_te.npz",
        [("raw_minilm384", "routing_artifacts/minilm_384d.npy", False),
         ("raw_titan1024", "routing_artifacts/titan_v2.npy", False),
         ("raw_cohere1536", "routing_artifacts/cohere_v4.npy", False),
         ("shipped_pca96", "routing_artifacts/pca_sweep_wide/multiview_pca96.npy", True)],
    ),
    "RB": (
        "baselines/RouterBench/data/seed42_split0.7",
        "router_data/routerbench/supervised_seed42.p_te.npz",
        [("raw_minilm384", "routing_artifacts/routerbench_minilm_384d.npy", False)],
    ),
}


def stratified_split(datasets, frac, rng):
    """70/30 stratified by dataset -- App. AN's own split rule."""
    tr, te = [], []
    for d in sorted(set(datasets)):
        idx = np.where(datasets == d)[0]
        idx = idx[rng.permutation(len(idx))]
        k = int(round(frac * len(idx)))
        tr.append(idx[:k])
        te.append(idx[k:])
    return np.concatenate(tr), np.concatenate(te)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--pool", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = {}
    pools = [a.pool] if a.pool else list(POOLS)

    for pool in pools:
        base, npzf, feats = POOLS[pool]
        tr0 = _load_jsonl(H / base / "train.jsonl")
        te0 = _load_jsonl(H / base / "test.jsonl")
        ntr, nte = len(tr0), len(te0)
        N = ntr + nte

        # correctness / cost tables exactly as multisplit_headline.main() builds
        # them: model list and per-model cost come off the committed npz, the
        # score tables from the shared loader. NB _score_tables returns
        # (scores, costs, datasets); the validity mask is ~isnan(scores).
        z = np.load(H / npzf, allow_pickle=True)
        models = [str(m) for m in z["models"]]
        cost = np.nan_to_num(z["cost_by_m"], nan=0.0)
        s_tr, _, dtr0 = _score_tables(tr0, models)
        s_te, _, dte0 = _score_tables(te0, models)
        S = np.vstack([s_tr, s_te])
        C_all = np.nan_to_num(S, nan=0.0)
        V_all = (~np.isnan(S)).astype(np.float32)
        ds_all = np.array(list(dtr0) + list(dte0))

        print(f"\n===== {pool}: N={N} M={len(models)} D={len(set(ds_all))} =====",
              flush=True)
        out[pool] = {"N": N, "M": len(models), "D": len(set(ds_all)),
                     "draws": a.draws, "head_seeds": a.seeds, "features": {}}

        for label, relpath, leaky in feats:
            F = np.load(REPO / relpath).astype(np.float32)
            # HARD assert, never truncate: the cache must cover the pool exactly.
            assert F.shape[0] >= N, f"{label}: cache {F.shape[0]} rows < pool {N}"
            if F.shape[0] != N:
                # Caches were built over the concatenated split in order; extra
                # trailing rows would mean a different build. Refuse silently
                # slicing a mismatched cache.
                raise SystemExit(
                    f"{label}: cache has {F.shape[0]} rows, pool has {N}; "
                    "refusing to slice (see MEMORY: no silent truncation)")
            print(f"  --- {label}: {F.shape[1]}d "
                  f"({'LEAKY contrast' if leaky else 'leak-free'}) ---", flush=True)

            cells = []
            # draw 0 == the committed split, as the alignment gate
            for d in range(a.draws + 1):
                if d == 0:
                    tr_i = np.arange(ntr)
                    te_i = np.arange(ntr, N)
                else:
                    rng = np.random.RandomState(1000 + d)
                    tr_i, te_i = stratified_split(ds_all, ntr / N, rng)
                # overlap diagnostic: how much of this draw's test set was in
                # the committed train half (the quantity App. AN discloses)
                ov = float(np.mean(te_i < ntr))
                for hs in range(a.seeds):
                    P = MH.train_head(F[tr_i], F[te_i], C_all[tr_i],
                                      V_all[tr_i], hs)
                    st = MH.stats(MH.decompose(
                        C_all[tr_i], ds_all[tr_i],
                        C_all[te_i], ds_all[te_i], P, cost))
                    st = {k: (float(v) if isinstance(v, (int, float, np.floating))
                              else v) for k, v in st.items()}
                    st.update(draw=d, head_seed=hs, test_in_committed_train=ov)
                    cells.append(st)
                    tag = "committed" if d == 0 else f"draw{d}"
                    print(f"    {tag} hs={hs}: resid={st['resid']:+.3f} "
                          f"gain={st['gain']:+.2f} share={st['share']:.1f}% "
                          f"ovl={ov:.3f}", flush=True)

            red = [c for c in cells if c["draw"] > 0]
            r = np.array([c["resid"] for c in red])
            # variance decomposition: draw-to-draw at fixed seed vs seed-to-seed
            by_draw = {}
            for c in red:
                by_draw.setdefault(c["draw"], []).append(c["resid"])
            draw_means = np.array([np.mean(v) for v in by_draw.values()])
            within_draw_sd = float(np.mean([np.std(v, ddof=1)
                                            for v in by_draw.values()
                                            if len(v) > 1])) if a.seeds > 1 else None
            out[pool]["features"][label] = {
                "dim": int(F.shape[1]), "leaky": leaky,
                "committed": [c for c in cells if c["draw"] == 0],
                "redraws": red,
                "resid_mean": float(r.mean()),
                "resid_sd": float(r.std(ddof=1)),
                "resid_min": float(r.min()), "resid_max": float(r.max()),
                "n_negative": int((r < 0).sum()), "n_cells": int(len(r)),
                "between_draw_sd": float(draw_means.std(ddof=1)),
                "within_draw_seed_sd": within_draw_sd,
                "mean_test_in_committed_train":
                    float(np.mean([c["test_in_committed_train"] for c in red])),
            }
            s = out[pool]["features"][label]
            print(f"  => {label}: mean {s['resid_mean']:+.3f} sd {s['resid_sd']:.3f} "
                  f"range [{s['resid_min']:+.3f},{s['resid_max']:+.3f}] "
                  f"neg {s['n_negative']}/{s['n_cells']} | "
                  f"between-draw sd {s['between_draw_sd']:.3f} "
                  f"within-draw seed sd {s['within_draw_seed_sd']}", flush=True)

    dest = Path(a.out) if a.out else H / "results" / "leakfree_redraw.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\n[+] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
