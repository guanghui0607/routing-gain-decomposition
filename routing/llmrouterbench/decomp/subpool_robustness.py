#!/usr/bin/env python3
"""LRB sub-pool robustness of the within/between decomposition (EXPLORATORY).

Question: does the paper's conclusion (within-task residual ~2pp, small vs
oracle within-room 14-25pp) depend on LRB's specific 13-model pool, or does it
replicate on disjoint sub-pools?

Protocol (pure replay on cached matrices, zero API cost, deterministic):
  * Data: router_data/supervised_pca96_seed42.p_te.npz (te_score, p_te,
    cost_by_m, models) + AvengersPro seed42_split0.7 train/test jsonl.
  * For each sub-pool, restrict columns of C (test scores), P (router
    predictions), cost to the sub-pool and rerun BOTH canonical analyses:
      (1) hull decomposition — EXACT construction of
          decomp/cost_matched_decomp_hull.py (300-point mu sweep, F1
          size-weighted per-dataset cost, upper concave envelopes), evaluated
          at the router's realized cost over the standard 40-lambda grid
          geomspace(1e-3, 50, 40), budgets with gain>1pp only;
      (2) realized-cost decomposition — decomp/cost_aware_decomp.py
          (best-single = best fixed model with mean cost <= router's realized
          cost; task policy train-selected at the router's own lambda).
    The helper functions (macro, upper_hull, hull_at) and both loops are
    copied VERBATIM from the committed scripts (they execute at import, so
    cannot be imported); no math is forked.
  * CAVEAT (stated, standard): the router head p_te was trained on the FULL
    13-model pool; sub-pool routing = argmax restricted to sub-pool columns,
    i.e. the router is NOT retrained per sub-pool.

Pool splits over the 13-model npz roster:
  A  capability tier: 7 cheapest vs 6 most expensive (by cost_by_m).
  B  interleaved: models ranked by cost, alternate assignment -> two disjoint
     pools each spanning the full cost axis (the cleaner test).
  C  provider family: China labs (deepseek x3, qwen x2, glm, kimi, intern = 8)
     vs US labs (claude, gpt-5, gpt-5-chat, gemini x2 = 5).

Outputs: paper/aaai/subpool_experiment/subpool_robustness.json (+ printout).
NOT part of the paper; user decides whether it enters.
"""
import json, sys
import numpy as np
from pathlib import Path

H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

# --- helpers copied verbatim from decomp/cost_matched_decomp_hull.py ---
def macro(v, ds, uds):
    return np.mean([v[ds == d].mean() for d in uds]) * 100

def upper_hull(points):
    """Upper concave envelope of (cost, acc) points; returns (xs, ys) sorted by cost."""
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
    """Best achievable acc at mean cost exactly c (mixing allowed, money can be left unspent)."""
    xs = [p[0] for p in hull]; ys = [p[1] for p in hull]
    if c <= xs[0]:  return ys[0] if c >= xs[0] - 1e-15 else -np.inf
    if c >= xs[-1]: return ys[-1]
    y = np.interp(c, xs, ys)
    return max(y, max(yy for xx, yy in zip(xs, ys) if xx <= c))

MU = np.geomspace(1e-4, 1e4, 300)
LAM = np.geomspace(1e-3, 50, 40)

# --- load LRB once ---
tr = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
te = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
MODELS = [str(m) for m in z['models']]
C_full = np.nan_to_num(z['te_score'], nan=0.0)
P_full = np.nan_to_num(z['p_te'], nan=0.0)
cost_full = np.nan_to_num(z['cost_by_m'], nan=0.0)
_, _, ds = _score_tables(te, MODELS); ds = np.array(ds)
str_, _, dtr = _score_tables(tr, MODELS); Ctr_full = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
uds = sorted(set(ds)); N = C_full.shape[0]; D = len(uds)
nshare = {d: (ds == d).sum() / N for d in uds}


def hull_decomp(mi, label):
    """Exact cost_matched_decomp_hull.py construction on sub-pool columns mi."""
    mi = np.array(mi)
    C = C_full[:, mi]; P = P_full[:, mi]; Ctr = Ctr_full[:, mi]
    cost = cost_full[mi]; M = len(mi)
    Cq = np.tile(cost, (N, 1))

    bs_pts = [(float(cost[j]), macro(C[:, j], ds, uds)) for j in range(M)]
    tpol_pts, task_pts, orc_pts = list(bs_pts), list(bs_pts), []
    for mu in MU:
        tk = np.zeros(N, dtype=int); to = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            w = D * nshare[d]
            if mtr.sum():
                tk[mte] = int(np.argmax([Ctr[mtr, j].mean() - mu * w * cost[j] for j in range(M)]))
            to[mte] = int(np.argmax([C[mte, j].mean() - mu * w * cost[j] for j in range(M)]))
        tpol_pts.append((float(Cq[np.arange(N), tk].mean()), macro(C[np.arange(N), tk], ds, uds)))
        task_pts.append((float(Cq[np.arange(N), to].mean()), macro(C[np.arange(N), to], ds, uds)))
        op = (C - mu * Cq).argmax(1)
        orc_pts.append((float(Cq[np.arange(N), op].mean()), macro(C[np.arange(N), op], ds, uds)))

    H_bs, H_tp, H_tk, H_or = map(upper_hull, (bs_pts, tpol_pts, task_pts, orc_pts))

    rows = []; seen = set()
    print(f"\n----- {label}: hull decomposition (40-lambda grid, gain>1pp budgets) -----")
    print(f"{'lam':>8} {'$/q':>7} {'BS(c*)':>7} {'TP(c*)':>7} {'RTR':>6} {'ORC(c*)':>7} {'share%':>6} {'within':>7} {'orcRoom':>7}")
    for lam in LAM:
        rp = (P - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(N), rp].mean()); a_r = macro(C[np.arange(N), rp], ds, uds)
        bs = hull_at(H_bs, cstar); tp = hull_at(H_tp, cstar)
        tk_ = hull_at(H_tk, cstar); oc = hull_at(H_or, cstar)
        gain = a_r - bs
        if gain < 1.0: continue
        key = (round(cstar, 4), round(a_r, 2))
        if key in seen: continue                # dedup repeated operating points
        seen.add(key)
        between = tp - bs; within = a_r - tp; share = between / gain * 100
        rows.append((gain, between, within, share, oc - tk_))
        print(f"{lam:8.4f} {cstar:7.4f} {bs:7.1f} {tp:7.1f} {a_r:6.1f} {oc:7.1f} {share:6.0f} {within:+7.1f} {oc-tk_:+7.1f}")
    if not rows:
        print("  (no non-trivial budgets: router never beats cost-matched BS by >1pp)")
        return dict(n_budgets=0)
    r = np.array(rows)
    out = dict(
        n_budgets=len(r),
        gain_median=float(np.median(r[:, 0])), gain_range=[float(r[:, 0].min()), float(r[:, 0].max())],
        between_median=float(np.median(r[:, 1])),
        within_median=float(np.median(r[:, 2])), within_range=[float(r[:, 2].min()), float(r[:, 2].max())],
        share_median=float(np.median(r[:, 3])), share_range=[float(r[:, 3].min()), float(r[:, 3].max())],
        orc_room_median=float(np.median(r[:, 4])), orc_room_range=[float(r[:, 4].min()), float(r[:, 4].max())],
    )
    print(f"  summary: gain med {out['gain_median']:+.1f}pp | between med {out['between_median']:+.1f}pp | "
          f"within med {out['within_median']:+.1f}pp [{out['within_range'][0]:+.1f},{out['within_range'][1]:+.1f}] | "
          f"share med {out['share_median']:.0f}% | oracle within room med {out['orc_room_median']:+.1f}pp")
    return out


def realized_decomp(mi, label):
    """Exact cost_aware_decomp.py construction (realized-cost, no hull) on sub-pool mi."""
    mi = np.array(mi)
    C = C_full[:, mi]; P = P_full[:, mi]; Ctr = Ctr_full[:, mi]
    cost = cost_full[mi]; M = len(mi)
    Cq = np.tile(cost, (N, 1))
    rows = []
    for lam in LAM:
        rp = (P - lam * Cq).argmax(1); rc = Cq[np.arange(N), rp].mean()
        ra = macro(C[np.arange(N), rp], ds, uds)
        cand = [macro(C[:, j], ds, uds) for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
        if not cand: continue
        bsa = max(cand); gain = ra - bsa
        if gain < 1.0: continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d; mte = ds == d
            if mtr.sum() == 0: continue
            # 2026-07 audit (reviewer round 3): per-task cost priced at
            # lam*(D*n_d/N), matching cost_aware_decomp.py's objective.
            w = len(uds) * mte.sum() / N
            util = [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]
            tk[mte] = int(np.argmax(util))
        ta = macro(C[np.arange(N), tk], ds, uds)
        rows.append((gain, ta - bsa, ra - ta))
    if not rows:
        print(f"  {label}: realized-cost variant — no gain>1pp budgets")
        return dict(n_budgets=0)
    r = np.array(rows)
    out = dict(
        n_budgets=len(r),
        gain_median=float(np.median(r[:, 0])),
        between_median=float(np.median(r[:, 1])),
        within_median=float(np.median(r[:, 2])), within_range=[float(r[:, 2].min()), float(r[:, 2].max())],
    )
    print(f"  {label}: realized-cost variant (n={len(r)}): gain med {out['gain_median']:+.1f}pp, "
          f"between med {out['between_median']:+.1f}pp, within med {out['within_median']:+.1f}pp "
          f"[{out['within_range'][0]:+.1f},{out['within_range'][1]:+.1f}]")
    return out


def degeneracy(mi):
    """# distinct train-selected per-dataset winners at lambda=0 (1 => RB-like degenerate)."""
    mi = np.array(mi)
    winners = set()
    for d in uds:
        mtr = dtr == d
        winners.add(int(np.argmax([Ctr_full[mtr, j].mean() for j in mi])))
    return len(winners)


# --- define splits from the npz roster ---
order = np.argsort(cost_full)  # cheapest -> most expensive
splits = {
    "A_cheap7":  sorted(order[:7].tolist()),
    "A_expensive6": sorted(order[7:].tolist()),
    "B_interleave_even": sorted(order[0::2].tolist()),
    "B_interleave_odd":  sorted(order[1::2].tolist()),
    "C_china8": sorted([i for i, m in enumerate(MODELS)
                        if any(k in m for k in ("deepseek", "qwen", "glm", "kimi", "intern"))]),
    "C_us5":    sorted([i for i, m in enumerate(MODELS)
                        if any(k in m for k in ("claude", "gpt", "gemini"))]),
}

results = {"models": MODELS, "cost_by_m": cost_full.tolist(), "splits": {}}
print("Roster (cost-sorted):")
for i in order:
    print(f"  {MODELS[i]:32s} ${cost_full[i]:.5f}/q")

full = {"hull": hull_decomp(list(range(len(MODELS))), "FULL(13)"),
        "realized": realized_decomp(list(range(len(MODELS))), "FULL(13)"),
        "members": MODELS, "n_distinct_task_winners": degeneracy(list(range(len(MODELS))))}
results["splits"]["FULL13"] = full

for name, mi in splits.items():
    members = [MODELS[i] for i in mi]
    nw = degeneracy(mi)
    print(f"\n===== {name} ({len(mi)} models, {nw} distinct per-task train winners) =====")
    print("  members:", ", ".join(members))
    results["splits"][name] = {
        "members": members, "n_distinct_task_winners": nw,
        "hull": hull_decomp(mi, name),
        "realized": realized_decomp(mi, name),
    }

out = Path(H).resolve().parents[1] / "paper/aaai/subpool_experiment"
out.mkdir(parents=True, exist_ok=True)
(out / "subpool_robustness.json").write_text(json.dumps(results, indent=2))
print(f"\nWrote {out/'subpool_robustness.json'}")
