#!/usr/bin/env python3
"""Compute Macro-Acc Pareto curves for:
  - supervised head  (lambda sweep on p_te cache)
  - AP cluster-solo  (alpha sweep on cluster prior, fit fresh here)
  - ensemble         (w × lambda sweep)

All three scored with the same paper ruler:
  Macro Acc = unweighted mean of per-dataset accuracy (10 datasets).

Output: unified pareto JSON, plus dominance table showing best-macro at
fixed cost budgets.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

EPS = 1e-9


def _load_jsonl(p: Path) -> list[dict]:
    out = []
    with p.open() as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _score_tables(records: list[dict], models: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    N, M = len(records), len(models)
    m2i = {m: i for i, m in enumerate(models)}
    s = np.full((N, M), np.nan, dtype=np.float32)
    c = np.full((N, M), np.nan, dtype=np.float32)
    datasets = []
    for i, r in enumerate(records):
        datasets.append(r["dataset"])
        for m, sc in r["records"].items():
            if m in m2i:
                s[i, m2i[m]] = sc
                c[i, m2i[m]] = r["usages"].get(m, {}).get("cost", 0.0)
    return s, c, datasets


def _cluster_prior(Y_tr: np.ndarray, labels: np.ndarray, K: int, M: int) -> np.ndarray:
    p = np.zeros((K, M), dtype=np.float32)
    for k in range(K):
        mask = labels == k
        if mask.sum() == 0:
            continue
        sub = Y_tr[mask]
        meas = ~np.isnan(sub)
        denom = meas.sum(axis=0).clip(min=1)
        sc = np.where(np.isnan(sub), 0.0, sub)
        p[k] = (sc * meas).sum(axis=0) / denom
    return p


def _cluster_cost_prior(cost_tr: np.ndarray, labels: np.ndarray, K: int,
                        fallback: np.ndarray) -> np.ndarray:
    M = cost_tr.shape[1]
    c = np.empty((K, M), dtype=np.float32)
    for k in range(K):
        mask = labels == k
        if mask.sum() == 0:
            c[k] = fallback
            continue
        sub = cost_tr[mask]
        with np.errstate(invalid="ignore"):
            mean_k = np.nanmean(sub, axis=0)
        c[k] = np.where(np.isnan(mean_k), fallback, mean_k)
    return c


def _row_norm(X: np.ndarray) -> np.ndarray:
    mn = np.nanmin(X, axis=1, keepdims=True)
    rng = np.nanmax(X, axis=1, keepdims=True) - mn + EPS
    return (X - mn) / rng


def _score(score: np.ndarray, te_score: np.ndarray, te_cost: np.ndarray,
           datasets: list[str]) -> tuple[float, float, float]:
    """Return (flat_acc, macro_acc, total_cost) using per-query cost from te_cost."""
    valid = ~np.isnan(te_score)
    s = np.where(valid, score, -np.inf)
    pick = s.argmax(axis=1)
    N = te_score.shape[0]
    per_ds_correct: dict[str, float] = {}
    per_ds_n: dict[str, int] = {}
    per_ds_cost: dict[str, float] = {}
    acc_sum = 0.0
    cost_sum = 0.0
    for i in range(N):
        j = int(pick[i])
        sc = float(te_score[i, j]) if valid[i, j] else 0.0
        # Use per-(query, model) cost when measured, else 0 (matches avengers v2
        # which uses cost_global fallback; for pick-evaluation at same (i,j) we
        # prefer the observed per-query cost when it exists).
        co = float(te_cost[i, j]) if not np.isnan(te_cost[i, j]) else 0.0
        d = datasets[i]
        per_ds_correct[d] = per_ds_correct.get(d, 0.0) + sc
        per_ds_n[d] = per_ds_n.get(d, 0) + 1
        per_ds_cost[d] = per_ds_cost.get(d, 0.0) + co
        acc_sum += sc
        cost_sum += co
    flat = acc_sum / N
    macro = sum(per_ds_correct[d] / per_ds_n[d] for d in per_ds_n) / len(per_ds_n)
    return flat, macro, cost_sum


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--sup-p-cache", required=True)
    ap.add_argument("--cluster-embedding", required=True)
    ap.add_argument("--k-clusters", type=int, default=60)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lambdas", type=float, nargs="+",
                    default=[0.0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0])
    ap.add_argument("--alphas", type=float, nargs="+",
                    default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 1.0])
    ap.add_argument("--ws", type=float, nargs="+",
                    default=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    # --- Load supervised p_te cache ---
    z = np.load(args.sup_p_cache, allow_pickle=False)
    p_sup, te_score, cost_by_m = z["p_te"], z["te_score"], z["cost_by_m"]
    models = list(z["models"])
    N, M = p_sup.shape
    print(f"[+] p_sup {p_sup.shape}  models={M}", flush=True)

    train = _load_jsonl(Path(args.train_jsonl))
    test = _load_jsonl(Path(args.test_jsonl))
    tr_score, tr_cost, _ = _score_tables(train, models)
    _, te_cost_perq, te_datasets = _score_tables(test, models)

    # --- Fit cluster prior for AP ---
    from sklearn.preprocessing import Normalizer
    from sklearn.cluster import KMeans
    emb = np.load(args.cluster_embedding).astype(np.float32)
    emb_tr = emb[:len(train)]
    emb_te = emb[len(train):]
    norm = Normalizer(norm="l2")
    emb_tr = norm.fit_transform(emb_tr)
    emb_te = norm.transform(emb_te)
    km = KMeans(n_clusters=args.k_clusters, n_init=10,
                random_state=args.seed).fit(emb_tr)
    p_prior = _cluster_prior(tr_score, km.labels_, args.k_clusters, M)
    cost_global = np.nanmean(tr_cost, axis=0)
    cost_global = np.where(np.isnan(cost_global), np.nanmean(cost_global), cost_global).astype(np.float32)
    c_prior = _cluster_cost_prior(tr_cost, km.labels_, args.k_clusters, cost_global)
    labels_te = km.predict(emb_te)
    te_prior = p_prior[labels_te]
    te_cost_prior = c_prior[labels_te]
    print(f"[+] AP cluster prior fit  K={args.k_clusters}", flush=True)

    cost_norm_m = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
    p_sup_rn = _row_norm(p_sup)
    p_cluster_rn = _row_norm(te_prior)
    q_rn = _row_norm(te_cost_prior)

    results = {"supervised": [], "ap": [], "ensemble": []}

    # --- Supervised lambda sweep (Macro) ---
    print(f"\n[+] supervised lambda sweep")
    print(f"    {'lambda':>7s}  {'macro':>6s}  {'flat':>6s}  {'cost':>7s}")
    for lam in args.lambdas:
        score = p_sup - lam * cost_norm_m[None, :]
        flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_datasets)
        results["supervised"].append({"lambda": lam, "flat": flat, "macro": macro, "cost": cost_tot})
        print(f"    {lam:>7.3f}  {macro:>6.4f}  {flat:>6.4f}  ${cost_tot:>6.2f}")

    # --- AP alpha sweep (Macro) ---
    print(f"\n[+] AP alpha sweep")
    print(f"    {'alpha':>6s}  {'macro':>6s}  {'flat':>6s}  {'cost':>7s}")
    for alpha in args.alphas:
        score = alpha * p_cluster_rn + (1 - alpha) * (1 - q_rn)
        flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_datasets)
        results["ap"].append({"alpha": alpha, "flat": flat, "macro": macro, "cost": cost_tot})
        print(f"    {alpha:>6.2f}  {macro:>6.4f}  {flat:>6.4f}  ${cost_tot:>6.2f}")

    # --- Ensemble 2D sweep (Macro) ---
    print(f"\n[+] ensemble w × lambda sweep (showing w=0.4, 0.6, 0.8 only for brevity)")
    for w in args.ws:
        for lam in args.lambdas:
            score = w * p_sup_rn + (1 - w) * p_cluster_rn - lam * cost_norm_m[None, :]
            flat, macro, cost_tot = _score(score, te_score, te_cost_perq, te_datasets)
            results["ensemble"].append({"w": w, "lambda": lam, "flat": flat,
                                          "macro": macro, "cost": cost_tot})

    # --- Dominance at budgets (Macro-ranked) ---
    print(f"\n[+] Best Macro Acc at each Total-Cost budget (v2 paper ruler)")
    print(f"    {'budget':>7s}  {'method':<16s}  {'knob':<20s}  {'macro':>6s}  {'cost':>7s}")
    for budget in [10, 20, 50, 100, 200, 1e9]:
        bcap = "—" if budget > 1e8 else f"${budget}"
        # Best in each family
        sup_cand = [r for r in results["supervised"] if r["cost"] <= budget]
        ap_cand = [r for r in results["ap"] if r["cost"] <= budget]
        ens_cand = [r for r in results["ensemble"] if r["cost"] <= budget]
        for name, cand, knob_of in [
            ("supervised", sup_cand, lambda r: f"λ={r['lambda']:.3f}"),
            ("ap",         ap_cand,  lambda r: f"α={r['alpha']:.2f}"),
            ("ensemble",   ens_cand, lambda r: f"w={r['w']:.1f}  λ={r['lambda']:.3f}"),
        ]:
            if cand:
                b = max(cand, key=lambda r: r["macro"])
                print(f"    {bcap:>7s}  {name:<16s}  {knob_of(b):<20s}  {b['macro']:>6.4f}  ${b['cost']:>6.2f}")
        print()

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(results, f, indent=2)
    print(f"[+] wrote {args.output}")


if __name__ == "__main__":
    main()
