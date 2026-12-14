#!/usr/bin/env python3
"""Does ANY tested router reach the per-task oracle? (title claim)

The hull suite establishes `RTR < TASKORC` for the headline supervised head at
every budget. The title generalizes over routers, so this script repeats the
matched-budget comparison for the published baselines whose swept (cost, macro)
operating points are committed:

  Shnitzer per-model kNN      router_data/shnitzer_baseline_5seed.json
  ProxRouter                  router_data/proxrouter_baseline_5seed.json
  IRT-Router                  router_data/irt_router_baseline_5seed.json
  Avengers-Pro (alpha sweep)  router_data/pareto_macro_full.json ["ap"] (LRB)
                              router_data/routerbench/pareto_5seed.json (RB, seed 42)

Each file stores mean macro AvgAcc and TOTAL test cost (USD) at that router's own
cost-aware operating point, so cost per query = total / n_test. For each point we
read the TASKORC hull (per-task TEST-selected policies, mixing allowed,
300-point mu sweep) at that same cost per query and report

  slack = macro_router - TASKORC(c)

The heavy routers
(RouterDC / GraphRouter / RadialRouter / prefill-activation / LLM-as-router) are
measured against TASKPOL in their own appendices; since TASKORC >= TASKPOL, a
non-positive residual there implies negative slack a fortiori.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
sys.path.insert(0, str(HERE))
from hullcore import POOLS, load_pool, upper_hull, hull_at, MU

FILES = {
    "Shnitzer kNN": "router_data/shnitzer_baseline_5seed.json",
    "ProxRouter": "router_data/proxrouter_baseline_5seed.json",
    "IRT-Router": "router_data/irt_router_baseline_5seed.json",
}
POOLKEY = {"LRB": "LLMRouterBench", "RB": "RouterBench"}

out = {"comparator": "TASKORC hull (per-task test-selected, mixing allowed)", "pools": {}}
for name, trf, tef, bcef in POOLS:
    d = load_pool(H, trf, tef, bcef)
    C, Ctr, cost, ds = d['C'], d['Ctr'], d['cost'], d['ds']
    N, M = C.shape
    uds = sorted(set(ds))
    masks = [ds == u for u in uds]
    D = len(uds)
    n_d = np.array([m.sum() for m in masks], dtype=float)
    nshare = n_d / N
    w = D * nshare
    TEm = np.stack([C[m].mean(0) for m in masks])
    idx = np.arange(D)
    pts = [(float(cost[j]), float(TEm[:, j].mean() * 100)) for j in range(M)]
    for mu in MU:
        po = np.argmax(TEm - mu * w[:, None] * cost[None, :], 1)
        pts.append((float((nshare * cost[po]).sum()), float(TEm[idx, po].mean() * 100)))
    H_tk = upper_hull(pts)
    H_bs = upper_hull([(float(cost[j]), float(TEm[:, j].mean() * 100)) for j in range(M)])

    print(f"\n===== {name} (n_test={N}) : published routers vs TASKORC at matched budget =====")
    print(f"{'router':14s} {'point':>6} {'$/q':>9} {'macro':>7} {'TASKORC':>8} {'slack':>7} "
          f"{'gain':>7} {'nontriv':>8}")
    rec = {"n_test": int(N), "rows": []}
    # Avengers-Pro's own alpha sweep (macro is stored as a fraction there)
    if name == "LRB":
        ap = [{"key": f"a{r['alpha']:g}", "cost": r["cost"], "macro_mean": r["macro"] * 100}
              for r in json.load(open(H / "router_data/pareto_macro_full.json"))["ap"]]
    else:
        ap = [{"key": f"a{r['alpha']:g}", "cost": r["cost"], "macro_mean": r["macro"] * 100}
              for r in json.load(open(H / "router_data/routerbench/pareto_5seed.json"))["ap_sweeps"]["42"]]
    sources = {rn: json.load(open(H / f))[POOLKEY[name]] for rn, f in FILES.items()}
    sources["Avengers-Pro"] = {r["key"]: r for r in ap}
    for rname, blob in sources.items():
        for key, v in blob.items():
            cq = float(v["cost"]) / N
            m = float(v["macro_mean"])
            tk = hull_at(H_tk, cq); bs = hull_at(H_bs, cq)
            gain = m - bs
            nontriv = gain >= 1.0
            # These files store each router's REALIZED per-query spend, while the
            # hull prices models at their model-level mean cost. Realized spend is
            # weakly below the model-mean price, so reading the hull at cq
            # understates the comparator and the comparison is conservative
            # (it favours the router). Points cheaper than the cheapest model's
            # mean price fall outside the hull's domain entirely and are flagged.
            in_domain = cq >= float(cost.min())
            print(f"  {rname:14s} {key:>6} {cq:9.5f} {m:7.2f} {tk:8.2f} {m - tk:+7.2f} "
                  f"{gain:+7.2f} {str(nontriv and in_domain):>8}")
            rec["rows"].append({"router": rname, "point": key, "cost_per_query": cq,
                                "macro": m, "TASKORC": float(tk), "slack": float(m - tk),
                                "BS_hull": float(bs), "gain_vs_bs_hull": float(gain),
                                "non_trivial": bool(nontriv), "in_hull_domain": bool(in_domain)})
    sl = np.array([r["slack"] for r in rec["rows"]])
    nt = np.array([r["non_trivial"] and r["in_hull_domain"] for r in rec["rows"]])
    rec["n_points"] = int(len(sl)); rec["n_negative"] = int((sl < 0).sum())
    rec["slack_max"] = float(sl.max()); rec["slack_median"] = float(np.median(sl))
    rec["n_points_nontrivial"] = int(nt.sum())
    rec["n_negative_nontrivial"] = int((sl[nt] < 0).sum())
    rec["slack_max_nontrivial"] = float(sl[nt].max()) if nt.any() else None
    print(f"  --> slack negative at {int((sl<0).sum())}/{len(sl)} points; "
          f"max {sl.max():+.2f}pp, median {np.median(sl):+.2f}pp")
    print(f"  --> restricted to non-trivial, in-domain budgets: "
          f"{int((sl[nt]<0).sum())}/{int(nt.sum())} negative, max {sl[nt].max():+.2f}pp")
    out["pools"][name] = rec

dst = HERE.parent / "results" / "baseline_router_slack.json"
dst.write_text(json.dumps(out, indent=2))
print(f"\nwrote {dst}")
