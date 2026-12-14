#!/usr/bin/env python3
"""Cross-fitted noise share of the oracle room (a reviewer).

The App. E "denoised" oracle is max over models of k=5 sample means, which is
biased UP (max of noisy means). The reviewer's alternative selects each query's
model on s draws and scores it on the other 5-s, which is biased DOWN when s is
small (selection on few draws picks the wrong model). The two bracket the
truth, so we report both, for every s, with a query bootstrap.

room(policy-pair) = mean_q oracle_q - max_m mean_q task-policy, per dataset,
query-weighted across datasets (same pooling as analyze.py). The per-dataset
task policy is cross-fitted the same way as the oracle (selected on S, scored
on E), so both sides of the room carry the same selection/evaluation split.

Ties in selection are broken by averaging the evaluated value over the tied
models (the expectation under a uniform random tie-break).

Denominators:
  cached  the single-draw labels the paper's room is computed from
  fresh1  a single fresh draw, averaged over the 5 sample indices

Inputs: resample_inputs.jsonl, samples.jsonl (paper2/analysis/resample_lrb).
Run on EC2 per project rule.
"""
import argparse
import collections
import itertools
import json
from pathlib import Path

import numpy as np

MODELS = ["claude-sonnet-4", "qwen3-235b-a22b-2507", "deepseek-v3.1-terminus"]
K = 5


def load(d):
    inputs = {(r["dataset"], r["index"]): r
              for r in map(json.loads, open(d / "resample_inputs.jsonl"))}
    samples = collections.defaultdict(dict)
    for s in map(json.loads, open(d / "samples.jsonl")):
        samples[(s["dataset"], s["index"], s["model"])][s["sample_idx"]] = s
    Y, cached, ds, dropped = [], [], [], 0
    for (dname, idx), r in sorted(inputs.items()):
        cells = [samples.get((dname, idx, m), {}) for m in MODELS]
        if any(len(c) < K for c in cells):
            dropped += 1
            continue
        Y.append([[c[i]["correct"] for i in range(K)] for c in cells])
        cached.append([r["cached"][m] for m in MODELS])
        ds.append(dname)
    return (np.array(Y, float), np.array(cached, float), np.array(ds), dropped)


def tie_avg(sel, ev):
    """Row-wise value of ev at argmax(sel), averaged over ties."""
    best = sel.max(axis=-1, keepdims=True)
    win = np.isclose(sel, best)
    return (ev * win).sum(-1) / win.sum(-1)


def room_single(L, ds, uds):
    """Room on one label matrix L (N x M): in-sample oracle minus task policy."""
    tot = 0.0
    for d in uds:
        m = ds == d
        tot += m.sum() * (L[m].max(1).mean() - L[m].mean(0).max())
    return tot / len(ds)


def room_crossfit(Y, ds, uds, S, E):
    """Select on draws S, score on draws E; both oracle and task policy."""
    sel = Y[:, :, S].mean(-1)
    ev = Y[:, :, E].mean(-1)
    tot = 0.0
    for d in uds:
        m = ds == d
        orc = tie_avg(sel[m], ev[m]).mean()
        pol = tie_avg(sel[m].mean(0), ev[m].mean(0))
        tot += m.sum() * (orc - pol)
    return tot / len(ds)


def estimates(Y, cached, ds):
    uds = sorted(set(ds))
    out = {"cached": room_single(cached, ds, uds),
           "fresh1": float(np.mean([room_single(Y[:, :, i], ds, uds)
                                    for i in range(K)])),
           "plugin_meank": room_single(Y.mean(-1), ds, uds)}
    for s in range(1, K):
        vals = [room_crossfit(Y, ds, uds, list(S),
                              [i for i in range(K) if i not in S])
                for S in itertools.combinations(range(K), s)]
        out[f"crossfit_s{s}"] = float(np.mean(vals))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()

    Y, cached, ds, dropped = load(a.data)
    N = len(ds)
    print(f"{N} complete queries, {dropped} dropped (incomplete cells)")
    point = estimates(Y, cached, ds)

    rng = np.random.RandomState(42)
    boots = collections.defaultdict(list)
    uds = sorted(set(ds))
    idx_by = {d: np.where(ds == d)[0] for d in uds}
    for _ in range(a.boot):
        # stratified by dataset so per-dataset n is fixed
        ix = np.concatenate([rng.choice(v, len(v)) for v in idx_by.values()])
        e = estimates(Y[ix], cached[ix], ds[ix])
        for den in ("cached", "fresh1"):
            for k, v in e.items():
                if k not in ("cached", "fresh1"):
                    boots[f"{k}/{den}"].append(v / e[den])

    res = {"n_queries": N, "dropped": dropped, "datasets": uds,
           "room_pp": {k: v * 100 for k, v in point.items()}, "ratios": {}}
    print(f"{'estimator':16s} {'room pp':>8s} {'/cached':>18s} {'/fresh1':>18s}")
    for k, v in point.items():
        row = f"{k:16s} {v*100:8.2f}"
        for den in ("cached", "fresh1"):
            if k in ("cached", "fresh1"):
                row += f" {'':>18s}"
                continue
            b = np.array(boots[f"{k}/{den}"])
            lo, hi = np.percentile(b, [2.5, 97.5])
            r = v / point[den]
            res["ratios"][f"{k}/{den}"] = dict(point=r, ci95=[lo, hi])
            row += f"  {r:5.1%} [{lo:4.0%},{hi:4.0%}]"
        print(row)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
