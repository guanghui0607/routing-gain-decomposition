#!/usr/bin/env python3
"""Reviewer round 5 (R1 W2): the cost-aware decomposition -- the accounting that
carries the paper's claim -- is only run on LRB and RB. The two extra benchmarks
(FusionBench, EmbedLLM) appear cost-blind, so a reviewer can read the headline
as specific to two pools' pricing. FusionBench carries a per-query cost for
every model in its release, so it can take the FULL cost axis with no external
pricing assumption. This script runs the canonical decomposition there.

Protocol is cost_aware_decomp.py, line for line:
  - 40 log-spaced lambdas in [1e-3, 50]
  - router : per-model logistic regression on frozen MiniLM-L6 train embeddings,
             picking argmax_m [p_m(x) - lambda*cost_m]  (the paper's supervised proxy)
  - bs     : best single model whose mean per-query cost <= router's realized cost
  - taskpol: TRAIN-selected best model per dataset under the same utility, with
             per-task cost priced at lam*(D*n_d/N) to match the macro objective
  - orc    : per-query oracle
  - cells  : median over cells with router gain > 1pp
Two cost accountings are reported:
  (A) MODEL-MEAN cost -- the deployable constant used for LRB/RB, where the
      release gives no per-query price. Directly comparable to Table 1.
  (B) TRUE PER-QUERY cost -- FusionBench's own usages[m]['cost'] per row. This
      is strictly more information than LRB/RB have, and is the check on whether
      the constant-cost idealisation is what produces the between-task split.
Plus a dataset-clustered bootstrap (B=2000) on the between-task share and the
within-task residual, and the oracle within-task room.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import sys, json, numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

LAMS = np.geomspace(1e-3, 50, 40)
BOOT = 2000
BASE = "baselines/FusionBench/data/seed42_split0.7"
EMB = "baselines/FusionBench/emb_minilm_l6.npy"


def macro(v, d_arr, uds=None):
    uds = uds if uds is not None else sorted(set(d_arr))
    return float(np.mean([v[d_arr == d].mean() for d in uds]) * 100)


def build():
    tr = _load_jsonl(H / BASE / "train.jsonl")
    te = _load_jsonl(H / BASE / "test.jsonl")
    rows = tr + te
    models = [m for m in rows[0]["records"].keys() if not m.endswith("_think")]
    s, c, ds = _score_tables(rows, models)
    C = np.nan_to_num(s, nan=0.0)
    Cq_all = np.nan_to_num(c, nan=0.0)
    ds = np.array(ds)
    E = np.load(H / EMB).astype(np.float32)
    assert len(E) == len(rows), f"embedding rows {len(E)} != records {len(rows)}"
    E = Normalizer("l2").fit_transform(E)
    ntr = len(tr)
    return dict(models=models, C=C, Cq=Cq_all, ds=ds, E=E, ntr=ntr)


def router_probs(Etr, Ctr, Ete):
    """Per-model logistic regression on frozen embeddings (paper's proxy)."""
    M = Ctr.shape[1]
    P = np.zeros((len(Ete), M), dtype=np.float32)
    for j in range(M):
        y = (Ctr[:, j] > 0.5).astype(int)
        if len(set(y)) < 2:
            P[:, j] = float(y[0])
            continue
        P[:, j] = LogisticRegression(max_iter=2000).fit(Etr, y).predict_proba(Ete)[:, 1]
    return P


def decompose(C, Cq, ds, ntr, P, tag):
    """Return per-cell rows + per-(lam,dataset) tensors for the bootstrap."""
    Ctr, Cte = C[:ntr], C[ntr:]
    Qtr, Qte = Cq[:ntr], Cq[ntr:]
    dtr, dte = ds[:ntr], ds[ntr:]
    N, M = Cte.shape
    uds = sorted(set(dte))
    D = len(uds)
    n_d = np.array([(dte == d).sum() for d in uds], dtype=float)
    # model-level mean per-query cost, estimated on TRAIN (deployable constant)
    cost_const = Qtr.mean(0)

    orc = macro(Cte.max(1), dte, uds)
    # per-query oracle and per-task test-selected best, for the oracle room
    tk_orc = np.zeros(N, dtype=int)
    for d in uds:
        m = dte == d
        tk_orc[m] = int(np.argmax(Cte[m].mean(0)))
    taorc = macro(Cte[np.arange(N), tk_orc], dte, uds)

    rows = []
    # per-(lam, dataset) means for the clustered bootstrap
    T_r, T_t, T_bs, keep = [], [], [], []
    s_dj = np.stack([[Cte[dte == d, j].mean() for j in range(M)] for d in uds])
    q_dj = np.stack([[Qte[dte == d, j].mean() for j in range(M)] for d in uds])

    for lam in LAMS:
        rp = (P - lam * (Qte if tag == "perquery" else np.tile(cost_const, (N, 1)))).argmax(1)
        rc = Qte[np.arange(N), rp].mean()          # realized cost, always true $
        ra = macro(Cte[np.arange(N), rp], dte, uds)
        cand = [(macro(Cte[:, j], dte, uds), j) for j in range(M)
                if Qte[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        bsa, bsj = max(cand)
        gain = ra - bsa
        if gain < 1.0:
            continue
        tk = np.zeros(N, dtype=int)
        pick = {}
        for k, d in enumerate(uds):
            mtr = dtr == d
            mte = dte == d
            if mtr.sum() == 0:
                continue
            w = D * n_d[k] / N
            cj = Qtr[mtr].mean(0) if tag == "perquery" else cost_const
            util = [Ctr[mtr, j].mean() - lam * w * cj[j] for j in range(M)]
            j = int(np.argmax(util))
            tk[mte] = j
            pick[k] = j
        ta = macro(Cte[np.arange(N), tk], dte, uds)
        rows.append(dict(lam=float(lam), gain=gain, between=ta - bsa, resid=ra - ta,
                         share=(ta - bsa) / gain * 100, bs=bsa, rtr=ra, tpol=ta,
                         cost=float(rc), bs_model=bsj))
        # bootstrap tensors: per-dataset means of router / taskpol / chosen bs
        T_r.append([Cte[(dte == d), :][np.arange((dte == d).sum()),
                    rp[dte == d]].mean() for d in uds])
        T_t.append([s_dj[k, pick.get(k, 0)] for k in range(D)])
        T_bs.append(list(s_dj[:, bsj]))
        keep.append(True)
    return (rows, orc, taorc,
            np.array(T_r), np.array(T_t), np.array(T_bs), uds, cost_const, q_dj)


def clustered_boot(T_r, T_t, T_bs, uds, seed=42):
    """Resample datasets with replacement; recompute median-over-cells share
    and residual on each replicate (test side only, train picks fixed)."""
    rng = np.random.RandomState(seed)
    D = len(uds)
    sh, rs = [], []
    for _ in range(BOOT):
        idx = rng.randint(0, D, D)
        r = T_r[:, idx].mean(1) * 100
        t = T_t[:, idx].mean(1) * 100
        b = T_bs[:, idx].mean(1) * 100
        g = r - b
        ok = g > 1e-9
        if not ok.any():
            continue
        # mask BEFORE dividing: cells with g<=0 are excluded, not divided by
        sh.append(np.median((t[ok] - b[ok]) / g[ok]) * 100)
        rs.append(np.median((r - t)[ok]))
    f = lambda a: (np.percentile(a, 2.5), np.percentile(a, 97.5))
    return dict(share_ci=f(np.array(sh)), resid_ci=f(np.array(rs)),
                n_rep=len(sh))


def main():
    d = build()
    C, Cq, ds, E, ntr = d["C"], d["Cq"], d["ds"], d["E"], d["ntr"]
    models = d["models"]
    print(f"FusionBench: N={len(ds)} (train {ntr} / test {len(ds)-ntr})  "
          f"M={len(models)}  D={len(set(ds))}", flush=True)
    cm = Cq[:ntr].mean(0)
    print(f"  model-mean cost spread: {cm.max()/max(cm.min(),1e-12):.1f}x  "
          f"[{cm.min():.3g}, {cm.max():.3g}]", flush=True)
    per_model = sorted([(macro(C[ntr:][:, j], ds[ntr:]), models[j])
                        for j in range(len(models))], reverse=True)
    print(f"  best single (cost-blind macro): {per_model[0][1]} {per_model[0][0]:.2f}  "
          f"worst {per_model[-1][1]} {per_model[-1][0]:.2f}", flush=True)

    P = router_probs(E[:ntr], C[:ntr], E[ntr:])
    out = {}
    for tag, label in [("modelmean", "(A) model-mean cost (LRB/RB protocol)"),
                       ("perquery", "(B) true per-query cost (FusionBench only)")]:
        rows, orc, taorc, T_r, T_t, T_bs, uds, cost_const, q_dj = decompose(
            C, Cq, ds, ntr, P, tag)
        print(f"\n===== {label} =====", flush=True)
        if not rows:
            print("  no cell with router gain > 1pp", flush=True)
            out[tag] = dict(n_cells=0, orc=orc, taorc=taorc)
            continue
        G = np.array([r["gain"] for r in rows])
        Bt = np.array([r["between"] for r in rows])
        Rs = np.array([r["resid"] for r in rows])
        Sh = np.array([r["share"] for r in rows])
        boot = clustered_boot(T_r, T_t, T_bs, uds)
        print(f"  cells with gain>1pp        : {len(rows)}/{len(LAMS)}", flush=True)
        print(f"  router gain vs best-single : median {np.median(G):+.2f}pp  "
              f"range [{G.min():+.2f}, {G.max():+.2f}]", flush=True)
        print(f"  between-task term          : median {np.median(Bt):+.2f}pp  "
              f"({np.median(Sh):.0f}% of gain)  95% CI [{boot['share_ci'][0]:.0f}, "
              f"{boot['share_ci'][1]:.0f}]%", flush=True)
        print(f"  WITHIN-task residual       : median {np.median(Rs):+.2f}pp  "
              f"95% CI [{boot['resid_ci'][0]:+.2f}, {boot['resid_ci'][1]:+.2f}]pp",
              flush=True)
        print(f"  per-query oracle           : {orc:.2f}   per-task best "
              f"{taorc:.2f}   oracle within-task room {orc-taorc:+.2f}pp", flush=True)
        out[tag] = dict(n_cells=len(rows), gain=float(np.median(G)),
                        between=float(np.median(Bt)), share=float(np.median(Sh)),
                        resid=float(np.median(Rs)), orc=orc, taorc=taorc,
                        room=orc - taorc, boot=boot, rows=rows)
    p = H / "results" / "fusionbench_cost_decomp.json"
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(out, indent=1, default=float))
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
