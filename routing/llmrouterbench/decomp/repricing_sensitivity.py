#!/usr/bin/env python3
"""Repricing sensitivity (reviewer round-3 item 9, R3's "score-changer"):
is the between-/within-task split an artifact of 2024-era price spreads?

The shipped pools have model-mean cost spreads of 47x (LRB) and 71x (RB). A
reviewer can reasonably object that a large between-task term is mechanical:
when tiers are 47x apart, matching whole tasks to tiers is where all the money
is, and per-query re-ranking has little left to add. If prices converge --- as
they have been doing --- the objection says our conclusion should invert.

This reprices the SAME frozen correctness matrices under four cost vectors and
re-runs the identical decomposition, so every row is comparable to Table 2:

  base      shipped cost_by_m (47x / 71x)
  compress5 spread compressed to 5x, log-uniformly (rank order preserved)
  compress10 spread compressed to 10x
  permute   prices randomly permuted across models (destroys the
            price<->capability correlation while keeping the spread; 20 draws,
            reported as median [min, max])

Compression maps each model's log-cost affinely so the cheapest and most
expensive keep their identity and the ratio becomes exactly the target:
    log c'_j = log c_min + (log c_j - log c_min) * log(S) / log(c_max/c_min)
then rescales multiplicatively so the pool's MEAN price is unchanged. This
preserves rank order and relative spacing, changing only the dynamic range ---
the single quantity the objection is about.

Why the mean must be held fixed: lambda has units of accuracy-per-dollar, so a
fixed lambda grid samples different parts of the frontier if the absolute price
level moves. Compression alone shrinks mean cost by up to ~10x, and a
diagnostic showed the shipped grid then collapsed to a single budget point on
RB (realized cost spanned 0.919--0.930 of the pool's price range instead of
0.205--0.919). Holding the mean fixed makes the grid comparable across
conditions; permutation preserves the price multiset and hence the mean for
free. We additionally sweep a 100x wider lambda grid and report both, so no
conclusion rests on where the grid happens to land.

What to read: the ABSOLUTE within-task residual is the paper's claim, and it
should stay small under every repricing. The between-task SHARE is expected to
move (that is the objection's real content, and the paper already declines to
rely on shares); a share that falls as prices converge is the sharper honest
conclusion, not a refutation.

Everything else --- macro objective, lam*(D*n_d/N) pricing of per-group
policies, gain>1pp budget filter, 40-point lambda grid --- is identical to
decomp/cost_aware_decomp.py.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl  # noqa: E402

POOLS = [
    ('LRB', "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ('RB', "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]
LAMS = np.geomspace(1e-3, 50, 40)          # the grid used for Table 2
LAMS_WIDE = np.geomspace(1e-4, 500, 80)    # 100x wider, grid-robustness check
NPERM = 20
MIN_GAIN = 1.0


def macro(v, ds, uds):
    return float(np.mean([v[ds == d].mean() for d in uds]) * 100)


def compress(cost, target, keep_mean=True):
    """Compress the cost spread to exactly `target`x, preserving rank order.

    With keep_mean (default) the result is rescaled so the pool's mean price is
    unchanged, which keeps a fixed lambda grid on the same part of the
    frontier. Without it, compression also shifts the absolute price level and
    the grid samples a different budget range (see module docstring).
    """
    c = np.array(cost, dtype=float)
    pos = c > 0
    lo, hi = c[pos].min(), c[pos].max()
    out = c.copy()
    if hi / lo <= 1.0:
        return out
    lg = np.log(c[pos] / lo) * (np.log(target) / np.log(hi / lo))
    out[pos] = lo * np.exp(lg)
    if keep_mean:
        out[pos] *= c[pos].mean() / out[pos].mean()
    return out


def decompose(C, P, Ctr, cost, ds, dtr, uds, lams=LAMS):
    """One full lambda sweep. Returns per-budget rows, same recipe as
    decomp/cost_aware_decomp.py (which the paper's Table 2 comes from)."""
    N, M = C.shape
    D = len(uds)
    Cq = np.tile(cost, (N, 1))
    n_d = {d: (ds == d).sum() for d in uds}
    rows = []
    for lam in lams:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = macro(C[np.arange(N), rp], ds, uds)
        cand = [macro(C[:, j], ds, uds) for j in range(M)
                if Cq[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        bsa = max(cand)
        gain = ra - bsa
        if gain < MIN_GAIN:
            continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr, mte = dtr == d, ds == d
            if mtr.sum() == 0:
                continue
            w = D * n_d[d] / N
            tk[mte] = int(np.argmax(
                [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
        ta = macro(C[np.arange(N), tk], ds, uds)
        rows.append(dict(lam=float(lam), gain=gain, between=ta - bsa,
                         within=ra - ta))
    return rows


def summarize(rows):
    if not rows:
        return None
    g = np.array([r['gain'] for r in rows])
    b = np.array([r['between'] for r in rows])
    w = np.array([r['within'] for r in rows])
    return dict(n=len(rows), gain=float(np.median(g)),
                between=float(np.median(b)), within=float(np.median(w)),
                within_min=float(w.min()), within_max=float(w.max()),
                share=float(np.median(b) / np.median(g) * 100)
                if np.median(g) else float('nan'))


def run(name, base, bcef):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bcef, allow_pickle=True)
    models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models)
    ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(str_, nan=0.0)
    dtr = np.array(dtr)
    uds = sorted(set(ds))
    pos = cost > 0
    spread = cost[pos].max() / cost[pos].min()

    print(f"\n{'='*66}\n{name}: {len(models)} models, shipped spread "
          f"{spread:.1f}x, {len(uds)} datasets\n{'='*66}")
    out = dict(pool=name, n_models=len(models), spread=float(spread),
               conditions={})

    for label, c in [("base", cost),
                     ("compress5", compress(cost, 5.0)),
                     ("compress10", compress(cost, 10.0))]:
        s = summarize(decompose(C, P, Ctr, c, ds, dtr, uds))
        sw = summarize(decompose(C, P, Ctr, c, ds, dtr, uds, lams=LAMS_WIDE))
        out['conditions'][label] = s
        out['conditions'][label + '_widegrid'] = sw
        cp = c[c > 0]
        if s is None:
            print(f"  {label:<11} no qualifying budgets")
            continue
        print(f"  {label:<11} (spread {cp.max()/cp.min():5.1f}x, mean "
              f"{cp.mean():.3g}, {s['n']:2d} budgets)  gain {s['gain']:+6.2f}  "
              f"between {s['between']:+6.2f}  WITHIN {s['within']:+5.2f}pp  "
              f"[{s['within_min']:+.2f},{s['within_max']:+.2f}]  "
              f"share {s['share']:.0f}%")
        if sw:
            print(f"  {'':<11}  wide grid ({sw['n']:2d} budgets)".ljust(44)
                  + f"  gain {sw['gain']:+6.2f}  between {sw['between']:+6.2f}"
                  f"  WITHIN {sw['within']:+5.2f}pp  "
                  f"[{sw['within_min']:+.2f},{sw['within_max']:+.2f}]  "
                  f"share {sw['share']:.0f}%")

    # permutation: destroy price<->capability alignment, keep the spread
    rng = np.random.RandomState(42)
    perm, dropped = [], 0
    for _ in range(NPERM):
        c = cost.copy()
        idx = np.where(pos)[0]
        c[idx] = cost[idx][rng.permutation(len(idx))]
        s = summarize(decompose(C, P, Ctr, c, ds, dtr, uds))
        if s:
            perm.append(s)
        else:
            # No lambda on the grid clears the 1pp gain bar for this price
            # assignment: the permuted pool has no exploitable routing gain at
            # any budget. Counted and reported, never silently dropped.
            dropped += 1
    out['permute_draws_no_qualifying_budget'] = dropped
    if dropped:
        print(f"  {'permute':<11} NOTE {dropped}/{NPERM} draws had no budget "
              f"clearing the {MIN_GAIN}pp gain bar (gain ~0 at every lambda); "
              f"excluded from the median below and reported here.")
    if perm:
        wi = np.array([p['within'] for p in perm])
        be = np.array([p['between'] for p in perm])
        ga = np.array([p['gain'] for p in perm])
        sh = np.array([p['share'] for p in perm])
        out['conditions']['permute'] = dict(
            n_draws=len(perm), within=float(np.median(wi)),
            within_min=float(wi.min()), within_max=float(wi.max()),
            between=float(np.median(be)), gain=float(np.median(ga)),
            share=float(np.median(sh)))
        print(f"  {'permute':<11} ({len(perm)} draws, spread unchanged)      "
              f"gain {np.median(ga):+6.2f}  between {np.median(be):+6.2f}  "
              f"WITHIN {np.median(wi):+5.2f}pp  "
              f"[{wi.min():+.2f},{wi.max():+.2f}]  share {np.median(sh):.0f}%")
    return out


def main():
    out = [run(*p) for p in POOLS]
    print(f"\n{'='*66}\nHEADLINE: absolute within-task residual by condition\n{'='*66}")
    for o in out:
        cs = o['conditions']
        vals = []
        for k in ("base", "compress5", "compress10", "permute"):
            s = cs.get(k)
            vals.append(f"{k} {s['within']:+.2f}" if s else f"{k} n/a")
        print(f"  {o['pool']:<4} " + "   ".join(vals))
    print("\nThe paper's claim is the ABSOLUTE residual (~0-2pp). Shares move "
          "with the spread\nby construction; that is the objection's real "
          "content and is reported, not relied on.")
    p = H / "results" / "repricing_sensitivity.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
