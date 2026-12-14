#!/usr/bin/env python3
"""Compute Method D macro at the 9 published baselines' reported costs on
LLMRouterBench. Reuses the same simplex grid + lambda sweep as
Method D in openrouterbench_mixed_runall.py.

Output: a row for each baseline with its (cost, macro) and Method D's
budget-matched macro at that cost.
"""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import _score, _score_tables, _load_jsonl, _row_norm, _cluster_prior, _cluster_cost_prior

EPS = 1e-9
SEEDS = [0, 1, 2, 3, 42]
LAMBDAS = [0.0, 0.025, 0.05, 0.075, 0.1, 0.12, 0.15, 0.17, 0.2, 0.3,
           0.5, 0.6, 0.7, 0.85, 1.0, 1.5, 2.0, 3.0, 5.0, 7.0, 10.0, 50.0]
WEIGHTS_D = []
for a in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
    for b in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        c = 1.0 - a - b
        if c < -1e-6 or c > 1.0 + 1e-6:
            continue
        WEIGHTS_D.append((a, b, max(0.0, c)))
K_AP = 60

# LLMRouterBench paths
TRAIN = "baselines/AvengersPro/data/seed42_split0.7/train.jsonl"
TEST = "baselines/AvengersPro/data/seed42_split0.7/test.jsonl"
EMB = "../../routing_artifacts/ec2_minilm_384d.npy"
BCE_TMPL = "router_data/supervised_pca96_seed{s}.p_te.npz"

# Published baselines on LLMRouterBench (Macro, Cost) — from LLMRouterBench paper Tables 12-13
PUBLISHED = [
    ("Random Router",                53.45, 52.17),
    ("Commercial Meta-Router",       49.67, 82.31),
    ("HybridLLM",                    57.56, 18.65),
    ("FrugalGPT",                    59.71, 59.15),
    ("GraphRouter cost-first",       56.98, 6.94),
    ("GraphRouter balanced",         59.70, 43.29),
    ("GraphRouter performance-first", 67.79, 150.32),
    ("RouteLLM",                     67.67, 111.26),
    ("Avengers-Pro alpha=1.0",       68.45, 125.10),
]


def main():
    train = _load_jsonl(_HERE / TRAIN)
    test = _load_jsonl(_HERE / TEST)
    emb = np.load(_HERE / EMB).astype(np.float32)

    z42 = np.load(_HERE / BCE_TMPL.format(s=42), allow_pickle=True)
    models = list(z42['models'])
    M = len(models)
    te_score = z42['te_score']
    cost_by_m = z42['cost_by_m'].astype(np.float32)
    cost_norm = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
    _, te_cost_perq, te_ds = _score_tables(test, models)

    norm = Normalizer(norm='l2')
    emb_tr = norm.fit_transform(emb[:len(train)]).astype(np.float32)
    emb_te = norm.transform(emb[len(train):]).astype(np.float32)

    tr_score, tr_cost, _ = _score_tables(train, models)
    model_prior = np.nanmean(tr_score, axis=0).astype(np.float32)
    model_prior = np.where(np.isnan(model_prior), 0.5, model_prior)

    # Per-seed BCE and cluster prior (K=60)
    bce_by_seed = {}
    p_K60_by_seed = {}
    for s in SEEDS:
        zs = np.load(_HERE / BCE_TMPL.format(s=s), allow_pickle=True)
        bce_by_seed[s] = zs['p_te'].astype(np.float32)
        km = KMeans(n_clusters=K_AP, n_init=10, random_state=s).fit(emb_tr)
        p_K = _cluster_prior(tr_score, km.labels_, K_AP, M)
        p_K60_by_seed[s] = p_K[km.predict(emb_te)]

    valid = ~np.isnan(te_score)

    # Method D Pareto: enumerate all (a,b,g,lambda) and compute (cost, macro) per seed
    # Then for each baseline cost B, take per-seed best macro at cost <= B
    print(f"Sweeping Method D Pareto for budget-matched comparison...", flush=True)
    print(f"\n{'Baseline':<35} {'Bcost($)':>10} {'Bmacro':>8} {'D macro 5s':>16} {'Δ vs D':>10}")

    # Per seed: full Pareto
    pareto_per_seed = {}
    for s in SEEDS:
        rows = []
        p_bce = bce_by_seed[s]
        p_clu = p_K60_by_seed[s]
        for (a, b, g) in WEIGHTS_D:
            base = a * p_bce + b * model_prior[None, :] + g * p_clu
            for lam in LAMBDAS:
                score = base - lam * cost_norm[None, :]
                score = np.where(valid, score, -np.inf)
                flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_ds)
                rows.append((cost_tot, macro))
        pareto_per_seed[s] = rows

    for name, baseline_macro, baseline_cost in PUBLISHED:
        per_seed_macro = []
        for s in SEEDS:
            rows = pareto_per_seed[s]
            cands = [m for c, m in rows if c <= baseline_cost]
            if cands:
                per_seed_macro.append(max(cands))
        if not per_seed_macro:
            print(f"  {name:<35} {baseline_cost:>10.2f} {baseline_macro:>8.2f} {'(none under budget)':>16}")
            continue
        a = np.array(per_seed_macro) * 100
        d_mean, d_sd = a.mean(), a.std()
        delta = d_mean - baseline_macro
        print(f"  {name:<35} {baseline_cost:>10.2f} {baseline_macro:>8.2f}   {d_mean:5.2f}±{d_sd:.2f}     {delta:+6.2f}pp")


if __name__ == "__main__":
    main()
