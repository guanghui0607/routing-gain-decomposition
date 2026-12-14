#!/usr/bin/env python3
"""Reviewer round 4 (R1 #5): App C reports the micro (query-weighted) variant of
the decomposition only at lambda=0. Re-run the FULL canonical 40-lambda sweep
with macro AvgAcc replaced by a query-weighted mean, on both pools, and report
the between-task share and the within-task residual under micro accounting.

Everything else is the canonical protocol of cost_aware_decomp.py (same cached
router scores, same cost-matched best-single rule, same per-task cost pricing,
same gain>1pp cell filter), so any difference is attributable to the weighting.
Note that under micro weighting the per-task cost weight is n_d/N * D -> the
natural micro analogue is simply lam*cost[j] (no reweighting), since the micro
objective already weights each query once; we report BOTH pricings.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import sys, json, numpy as np
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

LAMS = np.geomspace(1e-3, 50, 40)
POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]


def macro(v, ds):
    return float(np.mean([v[ds == d].mean() for d in sorted(set(ds))]) * 100)


def micro(v, ds=None):
    return float(v.mean() * 100)


def sweep(agg, C, P, Cq, cost, Ctr, dtr, dte, uds, micro_price):
    N, M = C.shape
    D = len(uds)
    rows = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = agg(C[np.arange(N), rp], dte)
        cand = [agg(C[:, j], dte) for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        bsa = max(cand); gain = ra - bsa
        if gain < 1.0:
            continue
        tk = np.zeros(N, dtype=int)
        for d in uds:
            m = dtr == d; mte = dte == d
            if m.sum() == 0:
                continue
            w = 1.0 if micro_price else D * mte.sum() / N
            tk[mte] = int(np.argmax([Ctr[m, j].mean() - lam * w * cost[j]
                                     for j in range(M)]))
        ta = agg(C[np.arange(N), tk], dte)
        rows.append(dict(lam=float(lam), bs=bsa, rtr=ra, tpol=ta, gain=gain,
                         share=(ta - bsa) / gain * 100, resid=ra - ta,
                         orc=agg(C.max(1), dte)))
    return rows


def summarize(tag, rows):
    if not rows:
        print(f"  {tag:26s}  no cell with gain>1pp", flush=True); return None
    g = np.median([r["gain"] for r in rows]); sh = np.median([r["share"] for r in rows])
    rs = np.median([r["resid"] for r in rows])
    print(f"  {tag:26s} cells={len(rows):2d}  gain {g:+.2f}pp  "
          f"between {sh:5.1f}%  WITHIN-RESID {rs:+.2f}pp  "
          f"(resid range {min(r['resid'] for r in rows):+.2f}..{max(r['resid'] for r in rows):+.2f})",
          flush=True)
    return dict(n_cells=len(rows), gain=g, share=sh, resid=rs,
                resid_min=min(r["resid"] for r in rows),
                resid_max=max(r["resid"] for r in rows),
                orc=rows[0]["orc"])


def main():
    out = {}
    for name, base, bce in POOLS:
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        z = np.load(H / bce, allow_pickle=True)
        models = [str(m) for m in z["models"]]
        C = np.nan_to_num(z["te_score"], nan=0.0)
        P = np.nan_to_num(z["p_te"], nan=0.0)
        cost = np.nan_to_num(z["cost_by_m"], nan=0.0)
        _, _, dte = _score_tables(te, models); dte = np.array(dte)
        s_tr, _, dtr = _score_tables(tr, models)
        Ctr = np.nan_to_num(s_tr, nan=0.0); dtr = np.array(dtr)
        N, M = C.shape
        Cq = np.tile(cost, (N, 1))
        uds = sorted(set(dte))
        # dataset size skew, which is exactly what micro vs macro trades on
        ns = np.array([(dte == d).sum() for d in uds])
        print(f"\n===== {name}: N={N} M={M} D={len(uds)}  "
              f"per-task n min/median/max = {ns.min()}/{int(np.median(ns))}/{ns.max()} "
              f"(max/min = {ns.max()/ns.min():.1f}x) =====", flush=True)
        out[name] = {}
        out[name]["macro_ref"] = summarize("MACRO (paper, reference)",
                                          sweep(macro, C, P, Cq, cost, Ctr, dtr, dte, uds, False))
        out[name]["micro_wpriced"] = summarize("MICRO, macro cost pricing",
                                               sweep(micro, C, P, Cq, cost, Ctr, dtr, dte, uds, False))
        out[name]["micro_natural"] = summarize("MICRO, micro cost pricing",
                                               sweep(micro, C, P, Cq, cost, Ctr, dtr, dte, uds, True))
    Path("micro_results.json").write_text(json.dumps(out, indent=1, default=float))
    print("\nwrote micro_results.json")


if __name__ == "__main__":
    main()
