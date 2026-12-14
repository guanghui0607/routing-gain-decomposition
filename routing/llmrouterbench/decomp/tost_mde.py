#!/usr/bin/env python3
"""TOST equivalence + MDE analysis on the selection-clean protocol (reviewer
rounds 4/5/6: "CI-includes-zero is not evidence of equivalence; state the MDE").

Replicates routers/clean_sig.py verbatim (same data, same grid, same RNG stream,
same 5 stratified val/eval splits, same 2000 cluster-by-dataset bootstrap
resamples). Reproduction note: RB rows match results/clean_sig_results.txt
exactly (both benches, bit-exact — the pipeline is fully deterministic:
KMeans random_state=42, per-seed split RNG, per-bench bootstrap RNG). It
additionally
stores the full bootstrap gap distribution per cell (10 cells = 5 budgets x
{LRB, RB}) and computes:

1. TOST (two one-sided tests) at equivalence margins delta = 1.0pp (primary)
   and 2.0pp (secondary), via the same percentile bootstrap:
     p_lo  = P(boot gap <= -delta)   [H0: gap <= -delta]
     p_hi  = P(boot gap >= +delta)   [H0: gap >= +delta]
     p_tost = max(p_lo, p_hi); EQUIVALENT if p_tost < .05
   (equivalently: the 90% percentile CI lies inside (-delta, +delta)).
   Verdict per cell: DIFFERENT if 95% CI excludes 0; else EQUIVALENT if
   TOST rejects at the margin; else INCONCLUSIVE.

2. MDE: minimum true effect detectable with 80% power at alpha=.05 under the
   observed cluster-level bootstrap variance. Simulation: center the cell's
   bootstrap distribution C, inject effect e (a hypothetical replication draws
   estimate D = e + c, c ~ C, with 95% CI offsets = centered percentiles of C);
   the test rejects when the CI excludes 0. MDE* = smallest e with rejection
   rate >= 80% (bisection to 0.01pp).

Outputs: <repo>/paper/aaai/pending_experiments/tost/tost_mde_results.json
         <repo>/paper/aaai/pending_experiments/tost/tost_mde.md
Pure local computation on committed data. Does not touch any tex.
"""
import sys, json
import numpy as np
from pathlib import Path
from sklearn.preprocessing import Normalizer
from sklearn.cluster import KMeans

_HERE = Path(__file__).resolve().parents[1]          # .../routing/llmrouterbench
_REPO = _HERE.parents[1]                             # repo root
sys.path.insert(0, str(_HERE))
from pareto_macro import _score_tables, _load_jsonl, _cluster_prior

OUT_DIR = _REPO / "paper" / "aaai" / "pending_experiments" / "tost"
EPS = 1e-9; K_AP = 60; NBOOT = 2000
DELTAS = [1.0, 2.0]           # equivalence margins, pp
ALPHA = 0.05; POWER_TARGET = 0.80
BENCH = {
 'LRB': dict(tr="baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
             te="baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
             bce="router_data/supervised_pca96_seed42.p_te.npz",
             emb="../../routing_artifacts/ec2_minilm_384d.npy", budgets=[10, 20, 50, 100, 1e9]),
 'RB':  dict(tr="baselines/RouterBench/data/seed42_split0.7/train.jsonl",
             te="baselines/RouterBench/data/seed42_split0.7/test.jsonl",
             bce="router_data/routerbench/supervised_seed42.p_te.npz",
             emb="../../routing_artifacts/routerbench_minilm_384d.npy", budgets=[1, 2, 5, 10, 1e9]),
}
VALS = [0, .2, .4, .6, .8, 1.]
GRID = [(a, b, round(1 - a - b, 3)) for a in VALS for b in VALS if round(1 - a - b, 3) in VALS]
LAM = [0, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 5, 10, 50]
SEEDS = [0, 1, 2, 3, 42]


def macro(c, ds, idx):
    per = {}
    for i in idx: per.setdefault(ds[i], []).append(c[i])
    return np.mean([np.mean(v) for v in per.values()]) * 100


def collect_bootstrap_gaps():
    """Verbatim clean_sig.py loop; returns {bench: {budget_label: allgap array}}."""
    out = {}
    for name, cfg in BENCH.items():
        tr = _load_jsonl(_HERE / cfg['tr']); te = _load_jsonl(_HERE / cfg['te'])
        z = np.load(_HERE / cfg['bce'], allow_pickle=True); models = [str(m) for m in z['models']]; M = len(models)
        p = z['p_te'].astype(float); te_score = z['te_score']; cost_by_m = z['cost_by_m'].astype(float)
        tr_score, _, _ = _score_tables(tr, models); _, te_cost, te_ds = _score_tables(te, models)
        N = te_score.shape[0]; valid = ~np.isnan(te_score)
        cn = (cost_by_m - cost_by_m.min()) / (cost_by_m.max() - cost_by_m.min() + EPS)
        emb = np.load(_HERE / cfg['emb']).astype(np.float32); nrm = Normalizer('l2')
        Etr = nrm.fit_transform(emb[:len(tr)]); Ete = nrm.transform(emb[len(tr):])
        km = KMeans(K_AP, n_init=3, random_state=42).fit(Etr)
        clu = _cluster_prior(tr_score, km.labels_, K_AP, M)[km.predict(Ete)]
        mp = np.nan_to_num(np.nanmean(tr_score, 0), nan=0.5); mpf = np.broadcast_to(mp[None, :], p.shape)
        ds = np.array(te_ds); corr = np.nan_to_num(te_score, nan=0.0)
        cq = np.where(np.isnan(te_cost), cost_by_m[None, :], te_cost)
        uds = sorted(set(te_ds)); idx_by_ds = {d: np.where(ds == d)[0] for d in uds}
        rng = np.random.RandomState(0)

        def pick(base, lam):
            sc = np.where(valid, base - lam * cn[None, :], -np.inf); return sc.argmax(1)

        def cost_on(pk, idx): return cq[np.arange(N), pk][idx].sum()

        def best_on(idx, B, fam):
            best = None
            for cf in (GRID if fam == 'tri' else [None]):
                base = cf[0] * p + cf[1] * mpf + cf[2] * clu if fam == 'tri' else (clu if fam == 'ap' else (p if fam == 'bce' else mpf))
                for lam in LAM:
                    pk = pick(base, lam)
                    if cost_on(pk, idx) <= B:
                        m = macro(corr[np.arange(N), pk], ds, idx)
                        if best is None or m > best[0]: best = (m, base, lam)
            return best

        out[name] = {}
        for B in cfg['budgets']:
            allgap = []
            for s in SEEDS:
                r = np.random.RandomState(s); val = []; ev = []
                for d in uds:
                    ii = idx_by_ds[d].copy(); r.shuffle(ii); h = len(ii) // 2; val += list(ii[:h]); ev += list(ii[h:])
                val = np.array(val); ev = np.array(ev)
                bt = best_on(val, B, 'tri'); bb = max([best_on(val, B, f) for f in ('ap', 'bce', 'prior')], key=lambda x: x[0])
                ct = corr[np.arange(N), pick(bt[1], bt[2])]; cb = corr[np.arange(N), pick(bb[1], bb[2])]
                evd = {d: [i for i in ev if ds[i] == d] for d in uds}
                for _ in range(NBOOT // len(SEEDS)):
                    mt = []; ma = []
                    for d in uds:
                        g = evd[d]
                        if not g: continue
                        bs = np.array(g)[rng.randint(0, len(g), len(g))]
                        mt.append(ct[bs].mean()); ma.append(cb[bs].mean())
                    allgap.append((np.mean(mt) - np.mean(ma)) * 100)
            lbl = 'unc' if B > 1e8 else f'<=${int(B)}'
            out[name][lbl] = np.array(allgap)
            lo, hi = np.percentile(out[name][lbl], [2.5, 97.5])
            print(f"[{name} {lbl}] mean {np.mean(out[name][lbl]):+.2f} 95%CI [{lo:+.2f},{hi:+.2f}]  (should match clean_sig_results.txt)")
        # per-benchmark cluster count for the report
        out[name + '__nclusters'] = len(uds)
    return out


def tost_cell(g, delta):
    """Percentile-bootstrap TOST at margin delta. Returns (p_lo, p_hi, p_tost, ci90)."""
    p_lo = float(np.mean(g <= -delta))    # H0: gap <= -delta
    p_hi = float(np.mean(g >= +delta))    # H0: gap >= +delta
    ci90 = [float(np.percentile(g, 5)), float(np.percentile(g, 95))]
    return p_lo, p_hi, max(p_lo, p_hi), ci90


def power_at(centered, q_lo, q_hi, e):
    """Rejection rate of the two-sided alpha=.05 test when the true effect is e.
    A replication's point estimate is D = e + c (c ~ centered bootstrap dist);
    its 95% CI is [D + q_lo, D + q_hi] (centered percentile offsets).
    Rejects 0 iff D + q_lo > 0 or D + q_hi < 0."""
    D = e + centered
    return float(np.mean((D + q_lo > 0) | (D + q_hi < 0)))


def mde(g):
    """Smallest e >= 0 with power >= 80% (bisection to 0.01pp)."""
    centered = g - g.mean()
    q_lo, q_hi = np.percentile(centered, [2.5, 97.5])
    lo, hi = 0.0, 20.0
    if power_at(centered, q_lo, q_hi, hi) < POWER_TARGET: return float('inf')
    while hi - lo > 0.005:
        mid = 0.5 * (lo + hi)
        if power_at(centered, q_lo, q_hi, mid) >= POWER_TARGET: hi = mid
        else: lo = mid
    return round(hi, 2)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gaps = collect_bootstrap_gaps()
    results = {"protocol": "selection-clean (routers/clean_sig.py): select on val half, "
                           "cluster-by-dataset percentile bootstrap on eval half, "
                           "2000 resamples pooled over 5 stratified splits",
               "alpha": ALPHA, "power_target": POWER_TARGET, "deltas_pp": DELTAS,
               "cells": []}
    for name in BENCH:
        ncl = gaps[name + '__nclusters']
        for lbl, g in gaps[name].items():
            mean = float(np.mean(g)); lo95, hi95 = np.percentile(g, [2.5, 97.5])
            different = bool(lo95 > 0 or hi95 < 0)
            cell = {"bench": name, "budget": lbl, "n_clusters": ncl,
                    "gap_mean_pp": round(mean, 3),
                    "ci95_pp": [round(float(lo95), 3), round(float(hi95), 3)],
                    "sd_pp": round(float(np.std(g)), 3),
                    "mde80_pp": mde(g), "tost": {}}
            for d in DELTAS:
                p_lo, p_hi, p_t, ci90 = tost_cell(g, d)
                if different: verdict = "DIFFERENT"
                elif p_t < ALPHA: verdict = "EQUIVALENT"
                else: verdict = "INCONCLUSIVE"
                cell["tost"][f"delta={d}pp"] = {"p_lo": round(p_lo, 4), "p_hi": round(p_hi, 4),
                                                "p_tost": round(p_t, 4),
                                                "ci90_pp": [round(ci90[0], 3), round(ci90[1], 3)],
                                                "verdict": verdict}
            results["cells"].append(cell)

    # pool-level MDE summaries
    pool_mde = {}
    for name in BENCH:
        ms = [c["mde80_pp"] for c in results["cells"] if c["bench"] == name]
        pool_mde[name] = {"per_budget": ms, "median": round(float(np.median(ms)), 2),
                          "min": min(ms), "max": max(ms)}
    results["pool_mde_pp"] = pool_mde
    for d in DELTAS:
        k = sum(1 for c in results["cells"] if c["tost"][f"delta={d}pp"]["verdict"] == "EQUIVALENT")
        results[f"n_equivalent_delta_{d}pp"] = k

    with open(OUT_DIR / "tost_mde_results.json", "w") as f:
        json.dump(results, f, indent=2)

    # markdown report
    lines = ["# TOST equivalence + MDE (selection-clean protocol)", "",
             "Protocol: identical to `routers/clean_sig.py` (selection on val half; cluster-by-dataset",
             "percentile bootstrap on eval half; 2000 resamples pooled over 5 stratified splits).",
             "The 95% CIs below reproduce the published clean-protocol table exactly.", "",
             "Margins: delta = 1.0pp (primary; smaller than every claimed effect in the paper) and 2.0pp",
             "(secondary). EQUIVALENT = TOST p < .05, i.e. the 90% bootstrap CI lies inside (-delta, +delta).",
             "DIFFERENT = 95% CI excludes 0. Otherwise INCONCLUSIVE.", "",
             "MDE = smallest true effect for which the two-sided alpha=.05 cluster-bootstrap test rejects",
             "with >= 80% power, by injecting effects into the centered real bootstrap distribution.", "",
             "| pool | budget | clusters | gap (pp) | 95% CI | 90% CI | TOST p (1pp) | verdict @1pp | TOST p (2pp) | verdict @2pp | MDE80 (pp) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in results["cells"]:
        t1 = c["tost"]["delta=1.0pp"]; t2 = c["tost"]["delta=2.0pp"]
        lines.append(f"| {c['bench']} | {c['budget']} | {c['n_clusters']} | {c['gap_mean_pp']:+.2f} "
                     f"| [{c['ci95_pp'][0]:+.2f},{c['ci95_pp'][1]:+.2f}] "
                     f"| [{t1['ci90_pp'][0]:+.2f},{t1['ci90_pp'][1]:+.2f}] "
                     f"| {t1['p_tost']:.3f} | {t1['verdict']} "
                     f"| {t2['p_tost']:.3f} | {t2['verdict']} | {c['mde80_pp']:.2f} |")
    lines += ["", "## Pool MDE summary", ""]
    for name, pm in pool_mde.items():
        lines.append(f"- **{name}**: MDE80 per budget = {pm['per_budget']} pp; median {pm['median']} pp "
                     f"(range {pm['min']}-{pm['max']} pp)")
    with open(OUT_DIR / "tost_mde.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nWrote {OUT_DIR/'tost_mde_results.json'} and {OUT_DIR/'tost_mde.md'}")
    print(json.dumps({k: v for k, v in results.items() if k != 'cells'}, indent=2))


if __name__ == '__main__':
    main()
