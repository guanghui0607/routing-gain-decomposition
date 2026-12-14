#!/usr/bin/env python3
"""Multi-K Avengers-Pro: fit K-means at several K values, average the
per-query correctness priors and per-query cluster-cost priors, then run
AP's standard α-sweep on the ensembled priors.

Rationale: AP's single-K choice is a hyperparameter reviewers question;
averaging across K reduces variance of cluster assignment at query
boundaries and combines the strengths of fine (small-cluster specialists)
and coarse (robust mean) clusterings.

5-seed protocol; report per-budget best-macro mean ± std.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import (_score, _score_tables, _load_jsonl,
                           _cluster_prior, _cluster_cost_prior, _row_norm)
from sklearn.cluster import KMeans
from sklearn.preprocessing import Normalizer

EPS = 1e-9
SEEDS = [0, 1, 2, 3, 42]
ALPHAS = list(np.round(np.arange(0.0, 1.01, 0.05), 3))

BENCHES = {
    "LLMRouterBench": {
        "train": "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
        "emb":   "../../routing_artifacts/ec2_minilm_384d.npy",
        "bce_tmpl": "router_data/supervised_pca96_seed{s}.p_te.npz",
        "budgets": [10, 20, 50, 100, 1e9],
        "bce_ref": {10:(55.60,0.79),20:(59.91,0.47),50:(61.23,0.62),
                    100:(66.45,0.73),1e9:(68.02,0.54)},
        "ap_ref":  {10:(56.42,1.09),20:(56.74,0.84),50:(61.01,1.57),
                    100:(67.00,0.26),1e9:(68.45,0.29)},
    },
    "RouterBench": {
        "train": "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
        "emb":   "../../routing_artifacts/routerbench_minilm_384d.npy",
        "bce_tmpl": "router_data/routerbench/supervised_seed{s}.p_te.npz",
        "budgets": [1, 2, 3, 5, 10, 1e9],
        "bce_ref": {1:(26.12,0.06),2:(63.03,0.15),3:(65.55,0.25),
                    5:(70.13,0.51),10:(71.87,0.47),1e9:(79.55,0.06)},
        "ap_ref":  {1:(25.98,0.00),2:(53.84,1.06),3:(66.46,0.23),
                    5:(67.12,0.27),10:(70.58,0.71),1e9:(79.62,0.05)},
    },
}

KS_LIST = {
    "K30": [30],
    "K60": [60],
    "K120": [120],
    "K240": [240],
    "K30_60": [30, 60],
    "K60_120": [60, 120],
    "K30_60_120": [30, 60, 120],
    "K60_120_240": [60, 120, 240],
    "K30_60_120_240": [30, 60, 120, 240],
}


def build_ap_priors(train, test, emb, models, seed, K):
    """Return (p_prior_te, te_cost_prior) for a given K, matching AP's protocol."""
    tr_score, tr_cost, _ = _score_tables(train, models)
    norm = Normalizer(norm='l2')
    emb_tr = norm.fit_transform(emb[:len(train)])
    emb_te = norm.transform(emb[len(train):])
    km = KMeans(n_clusters=K, n_init=10, random_state=seed).fit(emb_tr)
    M = len(models)
    p_prior = _cluster_prior(tr_score, km.labels_, K, M)
    cost_global = np.nanmean(tr_cost, axis=0)
    cost_global = np.where(np.isnan(cost_global),
                            np.nanmean(cost_global), cost_global).astype(np.float32)
    c_prior = _cluster_cost_prior(tr_cost, km.labels_, K, cost_global)
    labels_te = km.predict(emb_te)
    return p_prior[labels_te], c_prior[labels_te]


def sweep_ap(p_prior_te, te_cost_prior_te, te_score, te_cost_perq, te_ds):
    te_c_rn = _row_norm(te_cost_prior_te)
    valid = ~np.isnan(te_score)
    rows = []
    for a in ALPHAS:
        score = a * p_prior_te + (1 - a) * (1 - te_c_rn)
        score = np.where(valid, score, -np.inf)
        pick = score.argmax(axis=1)
        N = pick.shape[0]
        # Compute macro per pick via _score: we need a p_te-like score matrix,
        # so reconstruct it as AP's score (already done). Use _score wrapper.
        flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_ds)
        rows.append({'alpha': float(a), 'macro': float(macro),
                     'flat': float(flat), 'cost': float(cost_tot)})
    return rows


def best_at(rows, B):
    c = [r for r in rows if r['cost'] <= B]
    return max(c, key=lambda r: r['macro']) if c else None


def run(name, cfg):
    print(f"\n{'='*64}\n{name}\n{'='*64}", flush=True)
    z0 = np.load(_HERE / cfg['bce_tmpl'].format(s=42), allow_pickle=True)
    models = list(z0['models']); te_score = z0['te_score']
    test = _load_jsonl(_HERE / cfg['test'])
    _, te_cost_perq, te_ds = _score_tables(test, models)
    train = _load_jsonl(_HERE / cfg['train'])
    emb = np.load(_HERE / cfg['emb']).astype(np.float32)

    # Pre-compute all (K, seed) priors once
    all_Ks = sorted(set(k for lst in KS_LIST.values() for k in lst))
    cache = {}
    for K in all_Ks:
        for s in SEEDS:
            cache[(K, s)] = build_ap_priors(train, test, emb, models, s, K)
        print(f"  K={K}: all seeds ready", flush=True)

    # For each KS configuration, average priors across Ks, run α-sweep
    results = {}
    print(f"\n{'config':<18}  " + ' '.join(f"{'≤$'+(str(int(B)) if B<1e8 else 'unc'):>12}" for B in cfg['budgets']) + "  mσAP")
    for tag, Ks in KS_LIST.items():
        per_seed = []
        for s in SEEDS:
            # Average priors across K
            p_priors = [cache[(K, s)][0] for K in Ks]
            c_priors = [cache[(K, s)][1] for K in Ks]
            p_mean = np.mean(np.stack(p_priors, 0), 0)
            c_mean = np.mean(np.stack(c_priors, 0), 0)
            rows = sweep_ap(p_mean, c_mean, te_score, te_cost_perq, te_ds)
            per_seed.append({B: best_at(rows, B) for B in cfg['budgets']})
        agg = {}
        for B in cfg['budgets']:
            ms = [per_seed[i][B]['macro'] for i in range(len(SEEDS)) if per_seed[i][B]]
            a = np.array(ms)
            agg[B] = (a.mean() * 100, a.std() * 100)
        sigs_ap = []
        for B in cfg['budgets']:
            m, sd = agg[B]
            am, as_ = cfg['ap_ref'][B]
            sc = np.sqrt(sd**2 + as_**2) if as_ > 0 else sd
            sigs_ap.append((m - am) / sc if sc > 0 else 0)
        row = f"{tag:<18}  "
        for B in cfg['budgets']:
            m, sd = agg[B]
            row += f"  {m:5.2f}±{sd:.2f}"
        row += f"  {min(sigs_ap):+.2f}"
        print(row, flush=True)
        results[tag] = (agg, sigs_ap)

    # Best vs single-K AP baseline
    print(f"\n>>> Best multi-K configs vs single-K AP baseline:")
    for tag, (agg, sigs) in results.items():
        print(f"\n  {tag}:")
        for i, B in enumerate(cfg['budgets']):
            m, sd = agg[B]; am, as_ = cfg['ap_ref'][B]
            d = m - am
            lbl = 'unc' if B > 1e8 else f'<=${int(B)}'
            print(f"    {lbl:<6} {m:5.2f}±{sd:.2f}  vsAP({am:.2f}±{as_:.2f}): {d:+.2f}pp / {sigs[i]:+.1f}σ")


def main():
    for n, c in BENCHES.items():
        run(n, c)


if __name__ == "__main__":
    main()
