#!/usr/bin/env python3
"""Matched-protocol evaluation for a HEAVY learned router (RouterDC /
GraphRouter) on the LRB seed-42 70/30 split — the paper's Table-4 /
faithful-baselines ruler, plus THE cost-matched hull decomposition.

Inputs
  --p-npz    npz with p_te (N_te x M) router scores for the test split and
             models (order MUST match the reference cache) — produced by
             train_routerdc_lrb.py / train_graphrouter_lrb.py
  --ref-npz  router_data/supervised_pca96_seed42.p_te.npz (te_score, cost_by_m, models)
  --train-jsonl / --test-jsonl   baselines/AvengersPro/data/seed42_split0.7/*.jsonl

Outputs (numbers only; no tex edits)
  1. macro AvgAcc at lambda=0 (+ per-dataset, #models used)
  2. cost-accuracy curve over lambda grid np.geomspace(1e-3, 50, 40) with
     model-level mean costs for the routing decision (identical construction
     to decomp/cost_matched_decomp_hull.py)
  3. cost-matched decomposition at each non-trivial operating point:
     gain = RTR - BS(c*), between = TPOL(c*) - BS(c*), within = RTR - TPOL(c*)
     (hull accounting, 300-point mu sweep, size-weighted cost — verbatim
     from decomp/cost_matched_decomp_hull.py)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[2]  # .../routing/llmrouterbench
sys.path.insert(0, str(H))
from pareto_macro import _load_jsonl, _score_tables  # noqa: E402

EPS = 1e-9
MU = np.geomspace(1e-4, 1e4, 300)
LAM_GRID = np.geomspace(1e-3, 50, 40)


def macro(v, ds, uds):
    return float(np.mean([v[ds == d].mean() for d in uds]) * 100)


def upper_hull(points):
    """Upper concave envelope (verbatim from cost_matched_decomp_hull.py)."""
    pts = sorted(set(points))
    if len(pts) == 1:
        return list(pts)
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
    xs = [p[0] for p in hull]
    ys = [p[1] for p in hull]
    if c <= xs[0]:
        return ys[0] if c >= xs[0] - 1e-15 else -np.inf
    if c >= xs[-1]:
        return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p-npz", required=True)
    ap.add_argument("--ref-npz", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--test-jsonl", required=True)
    ap.add_argument("--name", default="heavy")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    zr = np.load(args.ref_npz, allow_pickle=True)
    models = [str(m) for m in zr["models"]]
    C = np.nan_to_num(zr["te_score"], nan=0.0)          # fractional scores, NOT binarized
    cost = np.nan_to_num(zr["cost_by_m"], nan=0.0)      # model-level mean $ cost
    N, M = C.shape

    zp = np.load(args.p_npz, allow_pickle=True)
    p_models = [str(m) for m in zp["models"]]
    assert p_models == models, f"model order mismatch:\n{p_models}\nvs\n{models}"
    P = zp["p_te"].astype(np.float64)
    assert P.shape == (N, M), f"P shape {P.shape} != {(N, M)}"

    tr = _load_jsonl(Path(args.train_jsonl))
    te = _load_jsonl(Path(args.test_jsonl))
    _, _, ds = _score_tables(te, models)
    ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(str_, nan=0.0)
    dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1))
    uds = sorted(set(ds))

    out = {"name": args.name, "p_npz": args.p_npz}

    # ---------- 1. lambda = 0 ----------
    pick0 = P.argmax(1)
    macro0 = macro(C[np.arange(N), pick0], ds, uds)
    per_ds = {d: float(C[np.arange(N), pick0][ds == d].mean() * 100) for d in uds}
    n_used = len(set(pick0.tolist()))
    cost0 = float(Cq[np.arange(N), pick0].mean())
    print(f"===== {args.name}: lambda=0 =====")
    print(f"  macro AvgAcc = {macro0:.2f}   (mean $/q {cost0:.4f}, models used {n_used}/{M})")
    print(f"  refs: best-single 65.1 | between-oracle 66.35 | ProxRouter 68.52 | band 60.6-68.6 | length 65.3 | oracle 84.7")
    for d in uds:
        print(f"    {d:<15} {per_ds[d]:6.2f}")
    from collections import Counter
    print("  pick distribution:", dict(Counter(np.array(models)[pick0].tolist())))
    out["lambda0"] = {"macro": macro0, "cost": cost0, "models_used": n_used, "per_dataset": per_ds,
                      "pick_counts": {m: int((np.array(models)[pick0] == m).sum()) for m in models}}

    # ---------- 2. cost-accuracy curve (lambda sweep, model-level mean costs) ----------
    curve = []
    for lam in LAM_GRID:
        rp = (P - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(N), rp].mean())
        a_r = macro(C[np.arange(N), rp], ds, uds)
        curve.append({"lambda": float(lam), "cost": cstar, "macro": a_r})
    out["curve"] = curve
    print(f"\n===== {args.name}: lambda sweep (40 pts, geomspace 1e-3..50) =====")
    print(f"{'lambda':>9} {'$/q':>8} {'macro':>7}")
    for r in curve:
        print(f"{r['lambda']:9.4f} {r['cost']:8.4f} {r['macro']:7.2f}")

    # ---------- 3. cost-matched hull decomposition ----------
    bs_pts = [(float(cost[j]), macro(C[:, j], ds, uds)) for j in range(M)]
    tpol_pts, task_pts, orc_pts = list(bs_pts), list(bs_pts), []
    D = len(uds)
    nshare = {d: (ds == d).sum() / N for d in uds}
    wq = np.array([D * nshare[d] for d in ds])
    for mu in MU:
        tk = np.zeros(N, dtype=int)
        to = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d
            mte = ds == d
            w = D * nshare[d]
            if mtr.sum():
                tk[mte] = int(np.argmax([Ctr[mtr, j].mean() - mu * w * cost[j] for j in range(M)]))
            to[mte] = int(np.argmax([C[mte, j].mean() - mu * w * cost[j] for j in range(M)]))
        tpol_pts.append((float(Cq[np.arange(N), tk].mean()), macro(C[np.arange(N), tk], ds, uds)))
        task_pts.append((float(Cq[np.arange(N), to].mean()), macro(C[np.arange(N), to], ds, uds)))
        op = (C - mu * wq[:, None] * Cq).argmax(1)
        orc_pts.append((float(Cq[np.arange(N), op].mean()), macro(C[np.arange(N), op], ds, uds)))
    H_bs, H_tp, H_tk, H_or = map(upper_hull, (bs_pts, tpol_pts, task_pts, orc_pts))

    rows = []
    seen = set()
    detail = []
    print(f"\n===== {args.name}: cost-matched decomposition (hull, 300-pt mu sweep) =====")
    print(f"{'lam':>8} {'$/q':>7} {'BS(c*)':>7} {'TP(c*)':>7} {'RTR':>6} {'ORC(c*)':>7} {'share%':>6} {'within':>7} {'orcRoom':>7}")
    for lam in LAM_GRID:
        rp = (P - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(N), rp].mean())
        a_r = macro(C[np.arange(N), rp], ds, uds)
        bs = float(hull_at(H_bs, cstar))
        tp = float(hull_at(H_tp, cstar))
        tk_ = float(hull_at(H_tk, cstar))
        oc = float(hull_at(H_or, cstar))
        gain = a_r - bs
        if gain < 1.0:
            continue
        key = (round(cstar, 4), round(a_r, 2))
        if key in seen:
            continue
        seen.add(key)
        between = tp - bs
        within = a_r - tp
        share = between / gain * 100
        rows.append((gain, between, within, share, oc - tk_))
        detail.append({"lambda": float(lam), "cost": cstar, "bs": bs, "tpol": tp, "rtr": a_r,
                       "orc": oc, "gain": gain, "between": between, "within": within,
                       "share": share, "orc_room": oc - tk_})
        print(f"{lam:8.4f} {cstar:7.4f} {bs:7.1f} {tp:7.1f} {a_r:6.1f} {oc:7.1f} {share:6.0f} {within:+7.1f} {oc - tk_:+7.1f}")
    out["decomp_rows"] = detail
    if rows:
        rows = np.array(rows)
        summ = {
            "n_points": int(len(rows)),
            "gain_median": float(np.median(rows[:, 0])),
            "gain_range": [float(rows[:, 0].min()), float(rows[:, 0].max())],
            "between_median": float(np.median(rows[:, 1])),
            "within_median": float(np.median(rows[:, 2])),
            "within_range": [float(rows[:, 2].min()), float(rows[:, 2].max())],
            "share_median": float(np.median(rows[:, 3])),
            "orc_room_median": float(np.median(rows[:, 4])),
        }
        out["decomp_summary"] = summ
        print(f"--- summary over {len(rows)} unique non-trivial operating points (gain>1pp) ---")
        print(f"  router gain vs cost-matched BS : median {summ['gain_median']:+.1f}pp  range [{summ['gain_range'][0]:+.1f},{summ['gain_range'][1]:+.1f}]")
        print(f"  between-task (TPOL-BS)         : median {summ['between_median']:+.1f}pp")
        print(f"  within-task residual (RTR-TPOL): median {summ['within_median']:+.1f}pp  range [{summ['within_range'][0]:+.1f},{summ['within_range'][1]:+.1f}]")
        print(f"  BETWEEN SHARE                  : median {summ['share_median']:.0f}%")
        print(f"  oracle within room (ORC-TASK)  : median {summ['orc_room_median']:+.1f}pp")
    else:
        out["decomp_summary"] = None
        print("  (no non-trivial budgets: router never beats cost-matched best-single by >1pp)")

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[+] wrote {args.out_json}")


if __name__ == "__main__":
    main()
