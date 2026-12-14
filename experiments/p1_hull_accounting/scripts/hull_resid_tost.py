#!/usr/bin/env python3
"""Hull-accounting equivalence bounds (panel-5 R1 W2/Q2).

decomp/headline_resid_tost.py computes delta* on the REALIZED-cost residual,
while the abstract and Table 3 headline the hull accounting; a reviewer verified
that the two are therefore not the same estimand. This script runs the same
dataset-clustered percentile bootstrap and the same TOST convention on the HULL
residual, and adds two quantities the retitled paper leads with:

  slack  = RTR - TASKORC(c*)   the accounting-invariant gap to the label-reading
                               per-task oracle (negative = router never reaches it)
  share  = (TASKPOL - BS)/(RTR - BS)  reported with its interval, demoted to a
                               robustness statistic

Conventions copied verbatim from decomp/headline_resid_tost.py so the numbers
are comparable: B=2000, RandomState(42), delta in {1,2,3}pp,
delta* = max(|lo90|,|hi90|), p_tost = max(p_lo, p_hi), and the RB "mmlu_block"
clustering that collapses the 57 MMLU subjects into one resampling unit.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
sys.path.insert(0, str(HERE))
from hullcore import POOLS, load_pool, upper_hull, hull_at, MU, LAMS, GAIN_MIN

B = 2000
DELTAS = [1.0, 2.0, 3.0]
SEED = 42


def tables(d):
    """Per-dataset quantities the bootstrap recombines (nothing is refit)."""
    C, Ctr, P, cost, ds, dtr = d['C'], d['Ctr'], d['P'], d['cost'], d['ds'], d['dtr']
    N, M = C.shape
    uds = sorted(set(ds))
    D = len(uds)
    TEm = np.stack([C[ds == u].mean(0) for u in uds])
    TRm = np.stack([Ctr[dtr == u].mean(0) if (dtr == u).sum() else Ctr.mean(0)
                    for u in uds])
    n_d = np.array([(ds == u).sum() for u in uds], dtype=float)
    r_sd = np.zeros((len(LAMS), D)); rc_d = np.zeros((len(LAMS), D))
    for li, lam in enumerate(LAMS):
        rp = (P - lam * cost[None, :]).argmax(1)
        for k, u in enumerate(uds):
            m = ds == u
            r_sd[li, k] = C[np.where(m)[0], rp[m]].mean()
            rc_d[li, k] = cost[rp[m]].mean()
    return dict(TEm=TEm, TRm=TRm, n_d=n_d, r_sd=r_sd, rc_d=rc_d, cost=cost,
                uds=uds, M=M)


def stats(T, idx):
    """Median-over-budgets (share%, residual pp, slack pp) on the hull accounting."""
    TE = T['TEm'][idx]; TR = T['TRm'][idx]; cost = T['cost']
    k = len(idx); M = T['M']
    n = T['n_d'][idx]; nshare = n / n.sum()
    w = k * nshare                                   # per-cell cost multiplier
    cw = w[:, None] * cost[None, :]                  # (k, M)
    bs_pts = [(float(cost[j]), float(TE[:, j].mean() * 100)) for j in range(M)]
    rows = np.arange(k)
    U_tr = TR[None, :, :] - MU[:, None, None] * cw[None, :, :]
    U_te = TE[None, :, :] - MU[:, None, None] * cw[None, :, :]
    pk = U_tr.argmax(2); po = U_te.argmax(2)         # (300, k)
    tpol_pts = list(bs_pts) + [(float((nshare * cost[pk[i]]).sum()),
                                float(TE[rows, pk[i]].mean() * 100))
                               for i in range(len(MU))]
    tkor_pts = list(bs_pts) + [(float((nshare * cost[po[i]]).sum()),
                                float(TE[rows, po[i]].mean() * 100))
                               for i in range(len(MU))]
    H_bs, H_tp, H_tk = map(upper_hull, (bs_pts, tpol_pts, tkor_pts))
    sh, rs, sl, seen = [], [], [], set()
    for li in range(len(LAMS)):
        a_r = float(T['r_sd'][li, idx].mean() * 100)
        c_r = float((nshare * T['rc_d'][li, idx]).sum())
        bs = hull_at(H_bs, c_r); tp = hull_at(H_tp, c_r); tk = hull_at(H_tk, c_r)
        gain = a_r - bs
        if gain < GAIN_MIN:
            continue
        key = (round(c_r, 4), round(a_r, 2))
        if key in seen:
            continue
        seen.add(key)
        sh.append((tp - bs) / gain * 100); rs.append(a_r - tp); sl.append(a_r - tk)
    if not sh:
        return None
    return (float(np.median(sh)), float(np.median(rs)), float(np.median(sl)),
            float(np.mean(np.array(sl) < 0)))


def tost(boot, delta):
    p_lo = float(np.mean(boot <= -delta)); p_hi = float(np.mean(boot >= +delta))
    return max(p_lo, p_hi), p_lo, p_hi


out = {"accounting": "hull", "B": B, "seed": SEED, "deltas_pp": DELTAS, "pools": {}}
for name, trf, tef, bcef in POOLS:
    d = load_pool(H, trf, tef, bcef)
    T = tables(d)
    uds = T['uds']; D = len(uds)
    schemes = {"dataset": [np.array([i]) for i in range(D)]}
    mmlu = np.array([i for i, u in enumerate(uds) if u.lower().startswith("mmlu-")], dtype=int)
    if len(mmlu) > 1:
        other = [np.array([i]) for i in range(D) if i not in set(mmlu.tolist())]
        schemes["mmlu_block"] = other + [mmlu]

    point = stats(T, np.arange(D))
    out["pools"][name] = {"point": {"share_pct": point[0], "residual_pp": point[1],
                                    "slack_pp": point[2], "frac_slack_negative": point[3]},
                          "n_clusters": int(D), "clusterings": {}}
    print(f"\n===== {name}: hull accounting, point estimates =====")
    print(f"  share {point[0]:.2f}%   residual {point[1]:+.3f}pp   "
          f"slack(RTR-TASKORC) {point[2]:+.3f}pp   budgets with slack<0: {point[3]*100:.0f}%")

    for sname, blocks in schemes.items():
        rng = np.random.RandomState(SEED)
        nb = len(blocks)
        bs_, br_, bl_ = [], [], []
        for _ in range(B):
            idx = []
            for j in rng.randint(0, nb, nb):
                blk = blocks[j]
                if len(blk) > 1:
                    idx.extend(rng.choice(blk, len(blk), replace=True).tolist())
                else:
                    idx.extend(blk.tolist())
            st = stats(T, np.array(idx))
            if st:
                bs_.append(st[0]); br_.append(st[1]); bl_.append(st[2])
        bs_, br_, bl_ = map(np.array, (bs_, br_, bl_))
        lo95, hi95 = np.percentile(br_, [2.5, 97.5])
        lo90, hi90 = np.percentile(br_, [5, 95])
        dstar = float(max(abs(lo90), abs(hi90)))
        different = lo95 > 0 or hi95 < 0
        rows = {}
        for dl in DELTAS:
            p, p_lo, p_hi = tost(br_, dl)
            rows[str(dl)] = dict(p_tost=p, p_lo=p_lo, p_hi=p_hi,
                                 verdict=("DIFFERENT" if different else
                                          "EQUIVALENT" if p < 0.05 else "INCONCLUSIVE"))
        sl_lo, sl_hi = np.percentile(bl_, [2.5, 97.5])
        sh_lo95, sh_hi95 = np.percentile(bs_, [2.5, 97.5])
        rec = dict(n_blocks=int(nb), B_valid=int(len(br_)),
                   residual=dict(point=point[1], ci95=[float(lo95), float(hi95)],
                                 ci90=[float(lo90), float(hi90)], delta_star=dstar,
                                 tost=rows),
                   slack=dict(point=point[2], ci95=[float(sl_lo), float(sl_hi)],
                              p_negative=float(np.mean(bl_ < 0))),
                   share_pct=dict(point=point[0], ci95=[float(sh_lo95), float(sh_hi95)],
                                  p_gt_50=float(np.mean(bs_ > 50)),
                                  p_gt_100=float(np.mean(bs_ > 100))))
        out["pools"][name]["clusterings"][sname] = rec
        print(f"  --- clustering={sname} ({nb} units, B={len(br_)}) ---")
        print(f"    residual {point[1]:+.2f}pp  95% CI [{lo95:+.2f},{hi95:+.2f}]  "
              f"90% CI [{lo90:+.2f},{hi90:+.2f}]  delta*={dstar:.2f}pp")
        for dl in DELTAS:
            r = rows[str(dl)]
            print(f"    TOST delta={dl:.1f}: p={r['p_tost']:.4f}  {r['verdict']}")
        print(f"    slack {point[2]:+.2f}pp  95% CI [{sl_lo:+.2f},{sl_hi:+.2f}]  "
              f"P(median slack<0)={np.mean(bl_ < 0)*100:.1f}%")
        print(f"    share {point[0]:.1f}%  95% CI [{sh_lo95:.0f},{sh_hi95:.0f}]%  "
              f"P(>50%)={np.mean(bs_ > 50)*100:.1f}%  P(>100%)={np.mean(bs_ > 100)*100:.1f}%")

dst = HERE.parent / "results" / "hull_resid_tost.json"
dst.write_text(json.dumps(out, indent=2))
print(f"\nwrote {dst}")
