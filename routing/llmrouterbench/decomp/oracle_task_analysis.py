#!/usr/bin/env python3
"""Oracle pick vs task / length diagnostic.

Goal: understand whether routing signal is mostly task-identity-driven
(in which case cluster-prior should work and our methods are near ceiling)
or fine-grained (in which case better routing needs query-level features).

A: per-(model, task) cheapest-correct oracle pick count matrix.
   Reveals which models are "task specialists" vs "generalists".
B: per-task entropy of oracle pick distribution.
   Low entropy (concentrated) = same-task queries pick same model.
   High entropy (spread) = same-task queries pick different models.
C: per-query length bucketed pick distribution (LLMRB & RouterBench only).
   If length matters, longer queries should systematically pick different
   models than shorter ones in the same task.
"""
from __future__ import annotations
import sys, json
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np

_HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_HERE))
from pareto_macro import _score_tables, _load_jsonl

EPS = 1e-9

BENCHES = {
    "LLMRouterBench": {
        "train": "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
        "bce_tmpl": "router_data/supervised_pca96_seed42.p_te.npz",
        "has_query_text": True,
    },
    "RouterBench": {
        "train": "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
        "bce_tmpl": "router_data/routerbench/supervised_seed42.p_te.npz",
        "has_query_text": True,
    },
    "Shnitzer": {
        "train": "baselines/Shnitzer/data/seed42_split0.7/train.jsonl",
        "test":  "baselines/Shnitzer/data/seed42_split0.7/test.jsonl",
        "bce_tmpl": None,
        "has_query_text": False,
    },
}


def cheapest_correct(score, cost):
    N, M = score.shape
    valid = ~np.isnan(score)
    correct = (score > 0.5) & valid
    cost_inf = np.where(valid, cost, np.inf)
    has_correct = correct.any(axis=1)
    c_only = np.where(correct, cost_inf, np.inf)
    out_correct = c_only.argmin(axis=1)
    out_fallback = cost_inf.argmin(axis=1)
    return np.where(has_correct, out_correct, out_fallback), has_correct


def entropy(p, base=2):
    p = np.asarray(p, dtype=np.float64)
    p = p[p > 0]
    return -float(np.sum(p * np.log(p) / np.log(base)))


def get_models(cfg, train):
    if cfg.get('bce_tmpl'):
        z = np.load(_HERE / cfg['bce_tmpl'], allow_pickle=True)
        return list(z['models'])
    return list(train[0]['records'].keys())


def short_model(m):
    """Strip provider prefix for display."""
    if '/' in m:
        return m.split('/')[-1]
    return m


def run(name, cfg):
    print(f"\n{'='*76}\n{name}\n{'='*76}", flush=True)
    train = _load_jsonl(_HERE / cfg['train'])
    models = get_models(cfg, train)
    M = len(models)
    tr_score, tr_cost, _ = _score_tables(train, models)
    oracle, has_correct = cheapest_correct(tr_score, tr_cost)
    datasets = [r['dataset'] for r in train]
    ds_arr = np.asarray(datasets)
    print(f"  N_tr={len(train)}, M={M}, datasets={len(set(datasets))}", flush=True)
    print(f"  fraction with at least one correct model: {has_correct.mean():.3f}", flush=True)
    print(f"  oracle picks: {len(np.unique(oracle))} unique models used", flush=True)

    # ============= A: model x task occurrence matrix =============
    print(f"\n--- (A) Per-model breakdown across tasks ---")
    print(f"  How concentrated is each model's oracle picks (normalized entropy of task distribution)?")
    overall_counts = Counter([int(o) for o in oracle])
    total = sum(overall_counts.values())
    # Sort models by total picks
    models_sorted = sorted(range(M), key=lambda j: -overall_counts.get(j, 0))
    print(f"  {'model':<35} {'total':>6} {'pct':>6}  {'top tasks (count)':<60}")
    for j in models_sorted:
        c = overall_counts.get(j, 0)
        if c == 0:
            continue
        # Per-task counts for this model
        mask = oracle == j
        tcounts = Counter(ds_arr[mask].tolist())
        tlist = ', '.join(f"{t[:18]}({n})" for t, n in tcounts.most_common(3))
        # entropy of dataset distribution given this oracle pick
        n_total = sum(tcounts.values())
        probs = [n / n_total for n in tcounts.values()]
        H = entropy(probs)
        H_norm = H / np.log2(len(set(datasets)))
        print(f"  {short_model(models[j]):<35} {c:>6} {100*c/total:>5.1f}%  H={H:.2f} ({H_norm:.2f}) {tlist}")

    # ============= B: per-task pick distribution =============
    print(f"\n--- (B) Per-task oracle pick distribution ---")
    print(f"  How many models does each task get spread across? (entropy in bits, max log2(M)={np.log2(M):.2f})")
    print(f"  {'task':<48} {'N':>6} {'unique models':>13} {'entropy':>8} {'top model':<30} {'top%':>6}")
    task_diversity = []
    for d in sorted(set(datasets)):
        m_d = ds_arr == d
        n_d = m_d.sum()
        picks_d = oracle[m_d]
        c = Counter([int(p) for p in picks_d])
        unique_models = len(c)
        probs = [v / n_d for v in c.values()]
        H = entropy(probs)
        top_m, top_n = c.most_common(1)[0]
        task_diversity.append((d, n_d, unique_models, H, top_n / n_d))
        print(f"  {d[:46]:<48} {n_d:>6d} {unique_models:>13d} {H:>8.2f} {short_model(models[top_m])[:28]:<30} {100*top_n/n_d:>5.1f}%")

    # Aggregate
    Hs = np.array([t[3] for t in task_diversity])
    top_pcts = np.array([t[4] for t in task_diversity])
    print(f"\n  Aggregated across tasks: mean entropy={Hs.mean():.2f} (max={np.log2(M):.2f}); mean top-model share={100*top_pcts.mean():.1f}%")
    print(f"  Tasks where top model wins ≥80% of queries: {(top_pcts >= 0.8).sum()}/{len(task_diversity)}")
    print(f"  Tasks where top model wins ≤30% of queries: {(top_pcts <= 0.3).sum()}/{len(task_diversity)}")

    # ============= C: query length bucketed pick distribution =============
    if cfg['has_query_text']:
        print(f"\n--- (C) Pick vs query length (LLMRB/RouterBench only) ---")
        lengths = np.array([len(r.get('query', '')) for r in train])
        print(f"  query length distribution: mean={lengths.mean():.0f} median={int(np.median(lengths))} 90p={int(np.percentile(lengths, 90))}")
        # Bucket into deciles by length, see how oracle pick distribution shifts
        deciles = np.percentile(lengths, np.arange(0, 101, 20))
        print(f"  quintile cutoffs (chars): {[int(d) for d in deciles]}")
        bucket_idx = np.digitize(lengths, deciles[1:-1])
        print(f"  {'len-bucket':<14} {'N':>6} {'top-model':<30} {'top%':>6} {'top-3 models':<60}")
        # Per-bucket overall (within bucket, most frequent oracle picks)
        for b in range(5):
            m_b = bucket_idx == b
            n_b = m_b.sum()
            if n_b == 0:
                continue
            picks_b = oracle[m_b]
            c = Counter([int(p) for p in picks_b])
            top_m, top_n = c.most_common(1)[0]
            top3 = ', '.join(f"{short_model(models[m])[:14]}({n})" for m, n in c.most_common(3))
            print(f"  q{b}: <={int(deciles[b+1]):>5}  {n_b:>6d} {short_model(models[top_m])[:28]:<30} {100*top_n/n_b:>5.1f}% {top3}")

        # Per-task per-length-bucket: does the top oracle model shift with length within a task?
        print(f"\n  Within-task: does length predict oracle pick?")
        print(f"  (Showing tasks with size > 200 where top model shifts across length quintiles)")
        for d in sorted(set(datasets)):
            m_d = ds_arr == d
            n_d = m_d.sum()
            if n_d <= 200:
                continue
            d_picks = oracle[m_d]
            d_lens = lengths[m_d]
            d_bucket = np.digitize(d_lens, np.percentile(d_lens, [20, 40, 60, 80]))
            top_per_bucket = []
            for b in range(5):
                m_b = d_bucket == b
                if m_b.sum() < 5:
                    top_per_bucket.append(None)
                    continue
                p_b = d_picks[m_b]
                c = Counter([int(p) for p in p_b])
                top_m, top_n = c.most_common(1)[0]
                top_per_bucket.append((top_m, top_n / m_b.sum()))
            top_models = [t[0] if t else None for t in top_per_bucket]
            shifts = sum(1 for i in range(1, len(top_models))
                         if top_models[i] is not None and top_models[i-1] is not None
                         and top_models[i] != top_models[i-1])
            if shifts >= 1:
                seq = ' -> '.join(short_model(models[t[0]])[:8] if t else '-' for t in top_per_bucket)
                print(f"  {d[:38]:<40} N={n_d:>5d}  shifts={shifts}: {seq}")


def main():
    for n, c in BENCHES.items():
        run(n, c)


if __name__ == "__main__":
    main()
