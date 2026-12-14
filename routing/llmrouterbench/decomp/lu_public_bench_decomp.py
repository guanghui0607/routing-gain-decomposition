#!/usr/bin/env python3
"""Between/within-task decomposition on the PUBLIC benchmarks of Lu et al.
(arXiv 2606.07587 "The Routing Plateau") evaluation suite:
RouterBench (anchor, already committed), CARROT/SPROUT, R2-Bench, EmbedLLM.
Their fifth benchmark (Nine-by-30k/300k) is NOT released — see report.

MATH IS UNCHANGED from the committed F1-corrected scripts:
  * lambda=0 headroom split  == decomp/within_between_metric_robust.py (MACRO):
      fractional scores, TRAIN-selected best-single and per-task model
      (no test peek), per-query-max oracle.
  * cost-aware split         == decomp/cost_matched_decomp_hull.py:
      upper-concave-hull frontiers per policy class, 300-point mu sweep,
      size-weighted per-dataset cost (D*n_d/N), operating-point dedup,
      gain>1pp filter. The "router" whose operating points anchor the sweep
      is the train-fitted per-task utility policy evaluated at each lambda
      (task-prior router) — for benchmarks where we have no trained head.
      For a router-free statement we ALSO report the pure oracle-gap split:
      BS(c) / TPOL(c) / ORC(c) along the oracle's own frontier.

Inputs per benchmark: score matrix C (N x M, fractional in [0,1]),
task labels ds, per-(query,model) cost Q (optional -> lambda=0 only),
plus a train split (Ctr, dtr, Qtr) for no-peek selection.
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

MU = np.geomspace(1e-4, 1e4, 300)

def macro(v, ds, uds):
    return np.mean([v[ds == d].mean() for d in uds]) * 100

def upper_hull(points):
    pts = sorted(set(points))
    if len(pts) == 1: return list(pts)
    hull = []
    for p in pts:
        while len(hull) >= 2:
            (x1, y1), (x2, y2) = hull[-2], hull[-1]
            if (x2 - x1) * (p[1] - y1) - (p[0] - x1) * (y2 - y1) >= 0:
                hull.pop()
            else:
                break
        hull.append(p)
    return hull

def hull_at(hull, c):
    xs = [p[0] for p in hull]; ys = [p[1] for p in hull]
    if c <= xs[0]:  return ys[0] if c >= xs[0] - 1e-15 else -np.inf
    if c >= xs[-1]: return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))


def lambda0_decomp(name, Ctr, dtr, C, ds):
    """Identical protocol to within_between_metric_robust.py MACRO row."""
    N, M = C.shape; uds = sorted(set(ds)); udtr = sorted(set(dtr))
    ft = lambda v: np.mean([v[dtr == d].mean() for d in udtr]) * 100
    bj = int(np.argmax([ft(Ctr[:, j]) for j in range(M)]))
    bs = macro(C[:, bj], ds, uds)
    tk = np.zeros(N)
    for d in uds:
        mtr = dtr == d; mte = ds == d
        if mtr.sum() == 0:
            tk[mte] = C[mte, bj]; continue
        bjd = int(np.argmax([Ctr[mtr, j].mean() for j in range(M)]))
        tk[mte] = C[mte, bjd]
    ob = macro(tk, ds, uds); ow = macro(C.max(1), ds, uds)
    tot = ow - bs; btw = ob - bs; wth = ow - ob
    print(f"\n== {name} lambda=0 headroom decomposition (MACRO, train-selected) ==")
    print(f"  best-single {bs:6.2f} | oracle-between {ob:6.2f} | oracle-within {ow:6.2f}")
    print(f"  total gap {tot:5.2f}pp = between {btw:+5.2f}pp ({btw/tot*100:4.0f}%) "
          f"+ within {wth:5.2f}pp ({wth/tot*100:4.0f}%)")
    return dict(bs=bs, ob=ob, ow=ow, tot=tot, btw=btw, wth=wth)


def cost_decomp(name, Ctr, dtr, Qtr, C, ds, Q):
    """Identical construction to cost_matched_decomp_hull.py; operating points
    from the train-fitted per-task utility policy (task-prior router)."""
    N, M = C.shape; uds = sorted(set(ds)); D = len(uds)
    nshare = {d: (ds == d).sum() / N for d in uds}
    wq = np.array([D * nshare[d] for d in ds])
    cost_m_tr = np.nanmean(Qtr, axis=0)     # mean $ per query per model (train)

    bs_pts = [(float(Q[:, j].mean()), macro(C[:, j], ds, uds)) for j in range(M)]
    tpol_pts, task_pts, orc_pts = list(bs_pts), list(bs_pts), []
    for mu in MU:
        tk = np.zeros(N, dtype=int); to = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            w = D * nshare[d]
            if mtr.sum():
                tk[mte] = int(np.argmax([Ctr[mtr, j].mean() - mu * w * cost_m_tr[j]
                                         for j in range(M)]))
            to[mte] = int(np.argmax([C[mte, j].mean() - mu * w * Q[mte, j].mean()
                                     for j in range(M)]))
        tpol_pts.append((float(Q[np.arange(N), tk].mean()), macro(C[np.arange(N), tk], ds, uds)))
        task_pts.append((float(Q[np.arange(N), to].mean()), macro(C[np.arange(N), to], ds, uds)))
        op = (C - mu * wq[:, None] * Q).argmax(1)
        orc_pts.append((float(Q[np.arange(N), op].mean()), macro(C[np.arange(N), op], ds, uds)))
    H_bs, H_tp, H_tk, H_or = map(upper_hull, (bs_pts, tpol_pts, task_pts, orc_pts))

    # operating points: train-fitted per-task policy across lambda sweep
    rows = []; seen = set()
    print(f"\n== {name} cost-matched decomposition (hull, 300-pt mu sweep; "
          f"task-prior router operating points) ==")
    print(f"{'lam':>9} {'$/q':>9} {'BS(c*)':>7} {'TP(c*)':>7} {'RTR':>6} {'ORC(c*)':>7} "
          f"{'share%':>6} {'within':>7} {'orcRoom':>8}")
    for lam in np.geomspace(1e-3, 50, 40):
        rp = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            w = D * nshare[d]
            if mtr.sum():
                rp[mte] = int(np.argmax([Ctr[mtr, j].mean() - lam * w * cost_m_tr[j]
                                         for j in range(M)]))
        cstar = float(Q[np.arange(N), rp].mean()); a_r = macro(C[np.arange(N), rp], ds, uds)
        bs = hull_at(H_bs, cstar); tp = hull_at(H_tp, cstar)
        tk_ = hull_at(H_tk, cstar); oc = hull_at(H_or, cstar)
        gain = a_r - bs
        if gain < 1.0: continue
        key = (round(cstar, 6), round(a_r, 2))
        if key in seen: continue
        seen.add(key)
        between = tp - bs; within = a_r - tp; share = between / gain * 100
        rows.append((gain, between, within, share, oc - tk_))
        print(f"{lam:9.4f} {cstar:9.6f} {bs:7.1f} {tp:7.1f} {a_r:6.1f} {oc:7.1f} "
              f"{share:6.0f} {within:+7.1f} {oc-tk_:+8.1f}")
    rows = np.array(rows)
    if not len(rows):
        print("  (no non-trivial operating points with gain>1pp)")
    else:
        print(f"--- {name} summary over {len(rows)} unique non-trivial points ---")
        print(f"  gain vs cost-matched BS        : median {np.median(rows[:,0]):+.1f}pp")
        print(f"  between-task (TPOL-BS)         : median {np.median(rows[:,1]):+.1f}pp")
        print(f"  within-task residual (RTR-TPOL): median {np.median(rows[:,2]):+.1f}pp")
        print(f"  BETWEEN SHARE                  : median {np.median(rows[:,3]):.0f}%  "
              f"range [{rows[:,3].min():.0f},{rows[:,3].max():.0f}]%")
        print(f"  oracle within room (ORC-TASK)@c*: median {np.median(rows[:,4]):+.1f}pp")

    # router-free oracle-gap split along the ORACLE frontier (cost axis)
    print(f"--- {name} router-free oracle-gap split at oracle operating points ---")
    og = []
    for (c_o, a_o) in H_or:
        bs = hull_at(H_bs, c_o); tp = hull_at(H_tp, c_o)
        if not np.isfinite(bs) or not np.isfinite(tp):
            continue  # oracle point cheaper than any fixed model: cost-match undefined
        gap = a_o - bs
        if gap < 1.0: continue
        og.append(((tp - bs) / gap * 100, gap, tp - bs, a_o - tp))
    if og:
        og = np.array(og)
        print(f"  oracle gap vs BS               : median {np.median(og[:,1]):+.1f}pp")
        print(f"  between (TPOL-BS)              : median {np.median(og[:,2]):+.1f}pp "
              f"({np.median(og[:,0]):.0f}% of gap)")
        print(f"  within  (ORC-TPOL)             : median {np.median(og[:,3]):+.1f}pp "
              f"({100-np.median(og[:,0]):.0f}% of gap)")
    return rows


def load_sprout():
    z = np.load(H / 'baselines/sprout/sprout_matrix.npz', allow_pickle=True)
    Ctr = np.nan_to_num(z['tr_score'], nan=0.0); dtr = z['tr_ds']
    C = np.nan_to_num(z['te_score'], nan=0.0);   ds = z['te_ds']
    Qtr = np.nan_to_num(z['tr_cost'], nan=0.0)
    Q = np.nan_to_num(z['te_cost'], nan=0.0)
    return Ctr, dtr, Qtr, C, ds, Q

def load_r2bench():
    z = np.load(H / 'baselines/r2bench/r2bench_matrix.npz', allow_pickle=True)
    return (np.nan_to_num(z['tr_score'], nan=0.0), z['tr_ds'], None,
            np.nan_to_num(z['te_score'], nan=0.0), z['te_ds'], None)

def load_jsonl_bench(trf, tef):
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    models = sorted({m for r in tr + te for m in r['records']})
    str_, ctr, dtr = _score_tables(tr, models)
    ste, cte, dte = _score_tables(te, models)
    return (np.nan_to_num(str_, nan=0.0), np.array(dtr), np.nan_to_num(ctr, nan=0.0),
            np.nan_to_num(ste, nan=0.0), np.array(dte), np.nan_to_num(cte, nan=0.0))

if __name__ == '__main__':
    which = sys.argv[1] if len(sys.argv) > 1 else 'all'

    if which in ('all', 'rb'):
        Ctr, dtr, Qtr, C, ds, Q = load_jsonl_bench(
            'baselines/RouterBench/data/seed42_split0.7/train.jsonl',
            'baselines/RouterBench/data/seed42_split0.7/test.jsonl')
        lambda0_decomp('RouterBench', Ctr, dtr, C, ds)
        cost_decomp('RouterBench', Ctr, dtr, Qtr, C, ds, Q)

    if which in ('all', 'sprout'):
        Ctr, dtr, Qtr, C, ds, Q = load_sprout()
        lambda0_decomp('CARROT/SPROUT', Ctr, dtr, C, ds)
        cost_decomp('CARROT/SPROUT', Ctr, dtr, Qtr, C, ds, Q)

    if which in ('all', 'r2bench'):
        Ctr, dtr, _, C, ds, _ = load_r2bench()
        lambda0_decomp('R2-Bench', Ctr, dtr, C, ds)

    if which in ('all', 'embedllm'):
        Ctr, dtr, _, C, ds, _ = load_jsonl_bench(
            'baselines/EmbedLLM/data/seed42_split0.7/train.jsonl',
            'baselines/EmbedLLM/data/seed42_split0.7/test.jsonl')
        lambda0_decomp('EmbedLLM', Ctr, dtr, C, ds)
