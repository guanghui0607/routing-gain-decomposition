#!/usr/bin/env python3
"""EXACT fixed-budget hull, replacing the 300-point mu sweep of
cost_matched_decomp_hull.py (reviewer round 6: "replace sampled hull
construction with exact breakpoint enumeration or an LP").

Why a Lagrangian sweep is the right object at all. At a fixed budget c* the
best achievable macro accuracy for a policy class is a linear program: choose
per-group selection probabilities maximizing macro accuracy subject to mean
cost <= c*. Its optimal value as a function of c* is concave and piecewise
linear, and by LP duality every vertex of that frontier is the solution of the
Lagrangian argmax_j [acc_j - mu*cost_j] for some mu >= 0. So sweeping mu and
taking the upper concave envelope (mixing = the LP's fractional solutions)
recovers the LP frontier EXACTLY -- provided the sweep misses no vertex. A
sampled mu grid can miss vertices; that is the only gap, and it is what this
script closes.

How. For a fixed group, utility is affine in mu: u_j(mu) = a_j - mu*w*cost_j.
The argmax over j is therefore the upper envelope of M lines, whose
breakpoints are exactly mu = (a_j - a_k) / (w*(cost_j - cost_k)). We build each
group's envelope in closed form, merge all groups' breakpoints into one
event list, and walk it, updating one group's choice per event. Every distinct
policy the family contains is enumerated -- no grid, no sampling.

Policy classes (same four as the sampled script, same objective throughout:
macro accuracy vs query-weighted $/query, per-group cost priced at
lambda*(D*n_d/N)):
  BS    fixed models (M points, no sweep needed)
  TPOL  train-selected per-task policy    (groups = datasets)
  TASK  test-selected  per-task policy    (groups = datasets, oracle task)
  ORC   per-query oracle                  (groups = unique (dataset, correctness row))

Dominated points are removed explicitly (R3: "may retain dominated
endpoints"), since money may always be left unspent.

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
LAMS = np.geomspace(1e-3, 50, 40)
MU_SAMPLED = np.geomspace(1e-4, 1e4, 300)   # the grid we are replacing


def macro(v, ds, uds):
    return float(np.mean([v[ds == d].mean() for d in uds]) * 100)


def envelope(slopes, intercepts):
    """Upper envelope of lines y_j(mu)=intercepts[j]+slopes[j]*mu for mu>=0.

    Returns [(mu_start, j), ...] with mu_start ascending; piece j is the
    argmax on [mu_start, next mu_start). Exact, in closed form."""
    n = len(slopes)
    order = sorted(range(n), key=lambda j: (slopes[j], intercepts[j]))
    # equal slopes are parallel: only the highest intercept can ever win
    lines = []
    for j in order:
        if lines and abs(slopes[j] - slopes[lines[-1]]) <= 1e-18:
            if intercepts[j] > intercepts[lines[-1]]:
                lines[-1] = j
            continue
        lines.append(j)

    def xint(a, b):
        """mu where line a and line b cross (slopes differ by construction)."""
        return (intercepts[b] - intercepts[a]) / (slopes[a] - slopes[b])

    stack = []
    for j in lines:
        while stack:
            if len(stack) == 1:
                # j has the larger slope; it dominates everywhere if also >= intercept
                if intercepts[j] >= intercepts[stack[0]]:
                    stack.pop()
                    continue
                break
            if xint(stack[-2], j) <= xint(stack[-2], stack[-1]) + 1e-18:
                stack.pop()
            else:
                break
        stack.append(j)

    out = [(0.0, stack[0])]
    for a, b in zip(stack, stack[1:]):
        mu = xint(a, b)
        if mu > 0:                      # mu<=0 pieces are outside the sweep
            out.append((float(mu), b))
    # keep ascending and drop any piece a later breakpoint supersedes at equal mu
    out = sorted(out, key=lambda t: t[0])
    dedup = []
    for mu, j in out:
        if dedup and abs(mu - dedup[-1][0]) <= 1e-18:
            dedup[-1] = (mu, j)
        else:
            dedup.append((mu, j))
    return dedup


def sweep_exact(groups, cost, n_d_by_ds, uds, N):
    """Event-driven exact enumeration of a mu-parameterized policy family.

    groups: list of dicts with
      ds   dataset label (for macro bookkeeping)
      k    number of TEST queries in the group
      sel  intercepts used for SELECTION (length M)
      ev   per-model accuracy the group CONTRIBUTES when selected (length M)
      w    cost weight D*n_d/N for this group's dataset
    Returns the exact set of achievable (mean cost, macro acc) points."""
    D = len(uds)
    di = {d: i for i, d in enumerate(uds)}
    nd = np.array([n_d_by_ds[d] for d in uds], dtype=float)

    envs, cur = [], []
    for g in groups:
        slopes = [-g['w'] * cost[j] for j in range(len(cost))]
        e = envelope(slopes, list(g['sel']))
        envs.append(e)
        cur.append(e[0][1])

    # running aggregates
    cost_num = sum(g['k'] * cost[j] for g, j in zip(groups, cur))
    acc_num = np.zeros(D)
    for g, j in zip(groups, cur):
        acc_num[di[g['ds']]] += g['k'] * g['ev'][j]

    events = []
    for gi, e in enumerate(envs):
        for mu, j in e[1:]:
            events.append((mu, gi, j))
    events.sort()

    pts = [(cost_num / N, float(np.mean(acc_num / nd) * 100))]
    i = 0
    while i < len(events):
        mu = events[i][0]
        while i < len(events) and events[i][0] <= mu + 1e-18:
            _, gi, j = events[i]
            g = groups[gi]
            old = cur[gi]
            if j != old:
                cost_num += g['k'] * (cost[j] - cost[old])
                acc_num[di[g['ds']]] += g['k'] * (g['ev'][j] - g['ev'][old])
                cur[gi] = j
            i += 1
        pts.append((cost_num / N, float(np.mean(acc_num / nd) * 100)))
    return pts, len(events)


def upper_hull(points):
    """Upper concave envelope, with dominated points removed. Monotone in
    cost: leaving money unspent is always allowed."""
    pts = sorted(set((round(float(c), 12), round(float(a), 10)) for c, a in points))
    # keep only points not dominated by a cheaper-or-equal, at-least-as-accurate one
    keep, best = [], -np.inf
    for c, a in pts:
        if a > best + 1e-12:
            keep.append((c, a))
            best = a
    hull = []
    for p in keep:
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
    return float(max(np.interp(c, xs, ys),
                     max(y for x, y in zip(xs, ys) if x <= c)))


def main():
    out_all = {}
    for name, base, bcef in POOLS:
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        z = np.load(H / bcef, allow_pickle=False)
        models = [str(m) for m in z['models']]
        C = np.nan_to_num(z['te_score'], nan=0.0)
        P = np.nan_to_num(z['p_te'], nan=0.0)
        cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
        _, _, ds = _score_tables(te, models)
        ds = np.array(ds)
        str_, _, dtr = _score_tables(tr, models)
        Ctr = np.nan_to_num(str_, nan=0.0)
        dtr = np.array(dtr)
        N, M = C.shape
        uds = sorted(set(ds))
        D = len(uds)
        n_d = {d: int((ds == d).sum()) for d in uds}
        Cq = np.tile(cost, (N, 1))

        # ---- policy families as groups ----
        tpol_g, task_g = [], []
        for d in uds:
            mtr, mte = dtr == d, ds == d
            w = D * n_d[d] / N
            ev = C[mte].mean(0)                      # test contribution per model
            tpol_g.append(dict(ds=d, k=n_d[d], w=w, ev=ev,
                               sel=Ctr[mtr].mean(0) if mtr.sum() else ev))
            task_g.append(dict(ds=d, k=n_d[d], w=w, ev=ev, sel=ev))

        # per-query oracle: group identical (dataset, correctness row)
        keys = {}
        for i in range(N):
            k = (ds[i], C[i].tobytes())
            keys.setdefault(k, []).append(i)
        orc_g = []
        for (d, _), idx in keys.items():
            w = D * n_d[d] / N
            row = C[idx[0]]
            orc_g.append(dict(ds=d, k=len(idx), w=w, ev=row, sel=row))

        bs_pts = [(float(cost[j]), macro(C[:, j], ds, uds)) for j in range(M)]
        tp_pts, n_tp = sweep_exact(tpol_g, cost, n_d, uds, N)
        tk_pts, n_tk = sweep_exact(task_g, cost, n_d, uds, N)
        or_pts, n_or = sweep_exact(orc_g, cost, n_d, uds, N)
        print(f"\n===== {name}: EXACT breakpoint hull "
              f"(N={N} M={M} D={D}) =====")
        print(f"  oracle groups (unique dataset x correctness row): {len(orc_g)}")
        print(f"  exact breakpoints  TPOL {n_tp}  TASK {n_tk}  ORC {n_or}")
        print(f"  distinct policies  TPOL {len(tp_pts)}  TASK {len(tk_pts)}  "
              f"ORC {len(or_pts)}   (sampled grid used {len(MU_SAMPLED)})")

        Hb = upper_hull(bs_pts + [(0.0, 0.0)])
        Ht = upper_hull(tp_pts + bs_pts)
        Hk = upper_hull(tk_pts + bs_pts)
        Ho = upper_hull(or_pts + bs_pts)
        print(f"  hull vertices      BS {len(Hb)}  TPOL {len(Ht)}  "
              f"TASK {len(Hk)}  ORC {len(Ho)}")

        rows, seen = [], set()
        print(f"{'lam':>8} {'$/q':>8} {'BS':>6} {'TPOL':>6} {'RTR':>6} "
              f"{'ORC':>6} {'share%':>7} {'within':>7} {'orcRoom':>8}")
        for lam in LAMS:
            rp = (P - lam * Cq).argmax(1)
            cstar = float(Cq[np.arange(N), rp].mean())
            a_r = macro(C[np.arange(N), rp], ds, uds)
            bs = hull_at(Hb, cstar)
            tp = hull_at(Ht, cstar)
            tk = hull_at(Hk, cstar)
            oc = hull_at(Ho, cstar)
            gain = a_r - bs
            if gain < 1.0:
                continue
            key = (round(cstar, 4), round(a_r, 2))
            if key in seen:
                continue
            seen.add(key)
            rows.append((gain, tp - bs, a_r - tp, (tp - bs) / gain * 100, oc - tk))
            print(f"{lam:8.4f} {cstar:8.4f} {bs:6.1f} {tp:6.1f} {a_r:6.1f} "
                  f"{oc:6.1f} {(tp-bs)/gain*100:7.0f} {a_r-tp:+7.2f} {oc-tk:+8.2f}")
        R = np.array(rows)
        if not len(R):
            print("  (no non-trivial budgets)")
            continue
        print(f"--- {name} EXACT summary over {len(R)} operating points "
              f"(gain>1pp) ---")
        print(f"  gain vs cost-matched BS : median {np.median(R[:,0]):+.2f}pp")
        print(f"  TIER VALUE (TPOL-BS)    : median {np.median(R[:,1]):+.2f}pp")
        print(f"  WITHIN residual         : median {np.median(R[:,2]):+.2f}pp  "
              f"range [{R[:,2].min():+.2f},{R[:,2].max():+.2f}]")
        print(f"  BETWEEN SHARE           : median {np.median(R[:,3]):.1f}%  "
              f"range [{R[:,3].min():.0f},{R[:,3].max():.0f}]%")
        print(f"  oracle within room      : median {np.median(R[:,4]):+.2f}pp")
        out_all[name] = dict(
            # NOTE on the key name: `between` here is TPOL - BS, which the paper
            # calls TIER VALUE. The paper's BETWEEN TASK is TASKORC - BS, a
            # different (larger) quantity. The key is kept for compatibility with
            # already-committed JSON; read it as TIER VALUE.
            n_points=len(R), gain=float(np.median(R[:, 0])),
            between=float(np.median(R[:, 1])), resid=float(np.median(R[:, 2])),
            share=float(np.median(R[:, 3])), room=float(np.median(R[:, 4])),
            share_min=float(R[:, 3].min()), share_max=float(R[:, 3].max()),
            resid_min=float(R[:, 2].min()), resid_max=float(R[:, 2].max()),
            n_policies=dict(tpol=len(tp_pts), task=len(tk_pts), orc=len(or_pts)),
            n_hull=dict(bs=len(Hb), tpol=len(Ht), task=len(Hk), orc=len(Ho)))

    p = H / "results" / "exact_hull_decomp.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out_all, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
