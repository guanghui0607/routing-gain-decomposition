#!/usr/bin/env python3
"""ProxRouter (proximity-weighted kNN) baseline for EMNLP Table 1.

Reference: Patel et al. 2025 "ProxRouter: Proximity-Weighted LLM Query Routing
for Improved Robustness to Outliers" (arXiv:2510.09852).

For each test query q:
    neighbors = top-k nearest train queries by cosine distance d = 1 - cos_sim
    w_i      = exp(-d_i / sigma)                  (then normalized per model
                                                    over neighbors with a label)
    score(q, m) = sum_i w_i * tr_score[i, m]   (NaN-aware, renormalized)
    route(q)    = argmax_m  score(q, m) - lambda * cost_norm[m]

5-seed protocol: variability via 90% subsample of training rows per seed
(ProxRouter itself is data-deterministic given (k, sigma)).

Per budget B: select (k*, sigma*) on seed=42, then evaluate (k*, sigma*) on
all 5 seeds with per-seed best lambda such that cost <= B.

Outputs:
  - Printed per-budget table for each benchmark.
  - JSON file router_data/proxrouter_baseline_5seed.json.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import Normalizer

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import _load_jsonl, _score, _score_tables  # noqa: E402

EPS = 1e-9
SEEDS = [0, 1, 2, 3, 42]
LAMBDAS = [0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75,
           1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 50.0]
KS = [10, 25, 50, 100, 200]
SIGMAS = [0.05, 0.1, 0.2, 0.5]
SUBSAMPLE_FRAC = 0.9

BENCHES = {
    "LLMRouterBench": {
        "train": "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
        "emb":   "../../routing_artifacts/ec2_minilm_384d.npy",
        "cache_tmpl": "router_data/supervised_pca96_seed{s}.p_te.npz",
        "budgets": [10, 20, 50, 100, 1e9],
    },
    "RouterBench": {
        "train": "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
        "emb":   "../../routing_artifacts/routerbench_minilm_384d.npy",
        "cache_tmpl": "router_data/routerbench/supervised_seed{s}.p_te.npz",
        "budgets": [1, 2, 3, 5, 10, 1e9],
    },
}


def proxrouter_score(emb_tr_norm: np.ndarray,
                     emb_te_norm: np.ndarray,
                     tr_score: np.ndarray,
                     k: int,
                     sigma: float) -> np.ndarray:
    """Return (N_te, M) proximity-weighted estimate of per-model success.

    NaN-aware: a neighbor that doesn't measure model m contributes 0 weight to
    column m, and the per-(query, model) weight is renormalized.
    """
    N_te = emb_te_norm.shape[0]
    N_tr, M = tr_score.shape

    sim = emb_te_norm @ emb_tr_norm.T  # (N_te, N_tr) cosine sim
    k_eff = min(k, N_tr)
    if k_eff >= N_tr:
        idx = np.argsort(-sim, axis=1)[:, :k_eff]
    else:
        part = np.argpartition(-sim, k_eff, axis=1)[:, :k_eff]
        rows = np.arange(N_te)[:, None]
        sort_idx = np.argsort(-sim[rows, part], axis=1)
        idx = part[rows, sort_idx]
    nbr_sim = sim[np.arange(N_te)[:, None], idx]            # (N_te, k)
    nbr_dist = 1.0 - nbr_sim                                # cosine distance
    w = np.exp(-nbr_dist / max(sigma, EPS))                 # (N_te, k)
    nbr_y = tr_score[idx]                                   # (N_te, k, M)
    valid = ~np.isnan(nbr_y)
    y_safe = np.where(valid, nbr_y, 0.0)
    w_per_m = np.where(valid, w[:, :, None], 0.0)           # (N_te, k, M)
    denom = w_per_m.sum(axis=1).clip(min=EPS)
    score = (y_safe * w_per_m).sum(axis=1) / denom          # (N_te, M)
    return score.astype(np.float32)


def sweep_lambdas(p_te: np.ndarray,
                  cost_norm: np.ndarray,
                  te_score: np.ndarray,
                  te_cost_perq: np.ndarray,
                  te_ds) -> list[dict]:
    valid = ~np.isnan(te_score)
    rows = []
    for lam in LAMBDAS:
        score = p_te - lam * cost_norm[None, :]
        score = np.where(valid, score, -np.inf)
        flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_ds)
        rows.append({
            "lam": float(lam),
            "macro": float(macro),
            "flat": float(flat),
            "cost": float(cost_tot),
        })
    return rows


def best_at(rows: list[dict], B: float):
    cand = [r for r in rows if r["cost"] <= B + 1e-9]
    return max(cand, key=lambda r: r["macro"]) if cand else None


def run(name: str, cfg: dict) -> dict:
    print(f"\n{'='*78}\n{name}\n{'='*78}", flush=True)
    train = _load_jsonl(_HERE / cfg["train"])
    test = _load_jsonl(_HERE / cfg["test"])
    emb = np.load(_HERE / cfg["emb"]).astype(np.float32)
    z42 = np.load(_HERE / cfg["cache_tmpl"].format(s=42), allow_pickle=True)
    models = list(z42["models"])
    te_score = z42["te_score"]
    cost_by_m = z42["cost_by_m"].astype(np.float32)
    M = len(models)
    cost_norm = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
    _, te_cost_perq, te_ds = _score_tables(test, models)

    tr_score_full, _, _ = _score_tables(train, models)
    N_tr_full = tr_score_full.shape[0]

    # L2-normalize embeddings (cosine via dot product)
    norm = Normalizer(norm="l2")
    emb_tr_full = norm.fit_transform(emb[:N_tr_full]).astype(np.float32)
    emb_te = norm.transform(emb[N_tr_full:]).astype(np.float32)
    print(f"  N_tr={N_tr_full}, N_te={emb_te.shape[0]}, M={M}, "
          f"emb_dim={emb_tr_full.shape[1]}", flush=True)

    # Per-seed subsample indices (data variability)
    sub_size = int(round(SUBSAMPLE_FRAC * N_tr_full))
    seed_idx = {
        s: np.random.RandomState(s).choice(N_tr_full, sub_size, replace=False)
        for s in SEEDS
    }

    # ---------- Step 1: select (k*, sigma*) per budget on seed=42 ----------
    print(f"  selecting (k, sigma) on seed=42 over k={KS}, sigma={SIGMAS}",
          flush=True)
    idx42 = seed_idx[42]
    emb_tr_42 = emb_tr_full[idx42]
    tr_score_42 = tr_score_full[idx42]

    # rows42[(k, sigma)] -> list of {lam, macro, cost, flat}
    rows42: dict[tuple[int, float], list[dict]] = {}
    for k in KS:
        for sigma in SIGMAS:
            p_te = proxrouter_score(emb_tr_42, emb_te, tr_score_42, k, sigma)
            rows42[(k, sigma)] = sweep_lambdas(
                p_te, cost_norm, te_score, te_cost_perq, te_ds
            )
            best_unc = max(rows42[(k, sigma)], key=lambda r: r["macro"])
            print(f"    k={k:>4d}  sigma={sigma:.2f}  "
                  f"unc-best macro={best_unc['macro']*100:5.2f}  "
                  f"cost=${best_unc['cost']:.2f}",
                  flush=True)

    selected: dict[float, tuple[int, float]] = {}
    sel42_lambda: dict[float, float] = {}
    for B in cfg["budgets"]:
        best_pair = None
        best_macro = -1.0
        best_lam = None
        for (k, sigma), rows in rows42.items():
            r = best_at(rows, B)
            if r is None:
                continue
            if r["macro"] > best_macro:
                best_macro = r["macro"]
                best_pair = (k, sigma)
                best_lam = r["lam"]
        if best_pair is None:
            continue
        selected[B] = best_pair
        sel42_lambda[B] = best_lam

    # ---------- Step 2: 5-seed evaluation ----------
    print(f"\n  {'budget':>8}  {'k':>4}  {'sigma':>5}  {'lam(s42)':>8}  "
          f"{'Macro 5s':>14}  {'Cost($)':>9}", flush=True)

    out_rows: dict[str, dict] = {}
    for B in cfg["budgets"]:
        if B not in selected:
            continue
        k_sel, sig_sel = selected[B]
        macros = []
        costs = []
        chosen_lams = []
        for s in SEEDS:
            idx_s = seed_idx[s]
            emb_tr_s = emb_tr_full[idx_s]
            tr_score_s = tr_score_full[idx_s]
            p_te = proxrouter_score(emb_tr_s, emb_te, tr_score_s, k_sel, sig_sel)
            rows = sweep_lambdas(p_te, cost_norm, te_score, te_cost_perq, te_ds)
            r = best_at(rows, B)
            if r is None:
                continue
            macros.append(r["macro"])
            costs.append(r["cost"])
            chosen_lams.append(r["lam"])
        a_macro = np.array(macros, dtype=np.float64)
        a_cost = np.array(costs, dtype=np.float64)
        m_mean = a_macro.mean() * 100
        m_sd = a_macro.std() * 100
        c_mean = float(a_cost.mean())
        lbl = "<=$" + str(int(B)) if B < 1e8 else "unc"
        print(f"  {lbl:>8}  {k_sel:>4d}  {sig_sel:>5.2f}  "
              f"{sel42_lambda[B]:>8.3f}  {m_mean:5.2f} ± {m_sd:>4.2f}  "
              f"{c_mean:>9.2f}", flush=True)
        out_rows[str(int(B)) if B < 1e8 else "unc"] = {
            "k": int(k_sel),
            "sigma": float(sig_sel),
            "lambda_seed42": float(sel42_lambda[B]),
            "lambdas_per_seed": [float(x) for x in chosen_lams],
            "macro_mean": float(m_mean),
            "macro_std": float(m_sd),
            "cost": float(c_mean),
            "n_seeds": int(len(macros)),
        }
    return out_rows


def main():
    summary: dict[str, dict] = {}
    for name, cfg in BENCHES.items():
        summary[name] = run(name, cfg)

    out_path = _HERE / "router_data" / "proxrouter_baseline_5seed.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[+] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
