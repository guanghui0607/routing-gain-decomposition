#!/usr/bin/env python3
"""Reviewer round 4 (R3 W5 MAJOR, R2 Q4, noted by R1): the paper's CIs are over
dataset clusters and seeds but the 70/30 train/test partition is fixed once.
Re-run the full cost-aware decomposition over S INDEPENDENT random splits and
report whether the headline within-task residual is stable across them.

Protocol is identical to cost_aware_decomp.py except that the split is redrawn:
  - stratified by dataset, 70/30, seed s in {0,1,2,3,4} (plus 42 = the paper's)
  - router: per-model logistic regression on train MiniLM embeddings, picking
    argmax_m [p_m(x) - lambda*cost_m]   (the paper's supervised proxy)
  - bs   : best single model whose model-mean cost <= router's realized cost
  - taskpol: TRAIN-selected best model per dataset under the same utility,
    with per-task cost priced at lam*(D*n_d/N) to match the paper's objective
  - orc  : per-query oracle
  - cost : model-level mean per-query cost (deployable constant)
  - cells: 40 log-spaced lambdas, median over cells with router gain > 1pp
Reports, per split and pooled: router gain, between-task share, within-task
residual (the headline), and the oracle within-task room.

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
SPLITS = [0, 1, 2, 3, 4, 42]
POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz",
     "../../routing_artifacts/ec2_minilm_384d.npy"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz",
     "../../routing_artifacts/routerbench_minilm_384d.npy"),
]


def macro(v, d_arr):
    return float(np.mean([v[d_arr == d].mean() for d in sorted(set(d_arr))]) * 100)


def one_split(C_all, ds_all, E_all, cost, seed):
    """Redraw a 70/30 split stratified by dataset; return per-cell stats."""
    rng = np.random.RandomState(seed)
    uds = sorted(set(ds_all))
    tr_idx, te_idx = [], []
    for d in uds:
        idx = np.where(ds_all == d)[0]
        rng.shuffle(idx)
        k = int(round(0.7 * len(idx)))
        tr_idx.extend(idx[:k]); te_idx.extend(idx[k:])
    tr_idx = np.array(sorted(tr_idx)); te_idx = np.array(sorted(te_idx))

    Ctr, Cte = C_all[tr_idx], C_all[te_idx]
    dtr, dte = ds_all[tr_idx], ds_all[te_idx]
    Etr, Ete = E_all[tr_idx], E_all[te_idx]
    N, M = Cte.shape
    Cq = np.tile(cost, (N, 1))
    uds_te = sorted(set(dte))
    D = len(uds_te)

    # router: per-model logistic on train embeddings (paper's supervised proxy)
    P = np.zeros((N, M), dtype=np.float32)
    for j in range(M):
        y = (Ctr[:, j] > 0.5).astype(int)
        if len(set(y)) < 2:
            P[:, j] = float(y[0]); continue
        P[:, j] = LogisticRegression(max_iter=2000).fit(Etr, y).predict_proba(Ete)[:, 1]

    orc = macro(Cte.max(1), dte)
    rows = []
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        rc = Cq[np.arange(N), rp].mean()
        ra = macro(Cte[np.arange(N), rp], dte)
        cand = [macro(Cte[:, j], dte) for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
        if not cand:
            continue
        bsa = max(cand); gain = ra - bsa
        if gain < 1.0:
            continue
        # train-selected per-task policy, cost priced at lam*(D*n_d/N)
        tk = np.zeros(N, dtype=int)
        for d in uds_te:
            m_tr = dtr == d; m_te = dte == d
            if m_tr.sum() == 0:
                continue
            w = D * m_te.sum() / N
            tk[m_te] = int(np.argmax([Ctr[m_tr, j].mean() - lam * w * cost[j]
                                      for j in range(M)]))
        ta = macro(Cte[np.arange(N), tk], dte)
        # oracle within-task room at this cell: orc - (test-selected per-task best)
        tk_orc = np.zeros(N, dtype=int)
        for d in uds_te:
            m_te = dte == d
            tk_orc[m_te] = int(np.argmax(Cte[m_te].mean(0)))
        taorc = macro(Cte[np.arange(N), tk_orc], dte)
        rows.append(dict(lam=float(lam), gain=gain, share=(ta - bsa) / gain * 100,
                         resid=ra - ta, room=orc - taorc, bs=bsa, rtr=ra, tpol=ta))
    return rows, orc


def main():
    out = {}
    for name, base, bce, embp in POOLS:
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        z = np.load(H / bce, allow_pickle=True)
        models = [str(m) for m in z["models"]]
        cost = np.nan_to_num(z["cost_by_m"], nan=0.0)
        rows_all = tr + te
        s, _, ds = _score_tables(rows_all, models)
        C_all = np.nan_to_num(s, nan=0.0)
        ds_all = np.array(ds)
        E = np.load(H / embp).astype(np.float32)[:len(rows_all)]
        E_all = Normalizer("l2").fit_transform(E)
        print(f"\n===== {name}: N={len(rows_all)} M={len(models)} "
              f"D={len(set(ds_all))} =====", flush=True)
        per = {}
        for seed in SPLITS:
            rows, orc = one_split(C_all, ds_all, E_all, cost, seed)
            if not rows:
                print(f"  split {seed}: no cell with gain>1pp", flush=True); continue
            g = np.median([r["gain"] for r in rows])
            sh = np.median([r["share"] for r in rows])
            rs = np.median([r["resid"] for r in rows])
            rm = np.median([r["room"] for r in rows])
            per[seed] = dict(n_cells=len(rows), gain=g, share=sh, resid=rs,
                             room=rm, orc=orc)
            print(f"  split {seed:2d}: cells={len(rows):2d}  gain {g:+.1f}pp  "
                  f"between {sh:5.1f}%  WITHIN-RESID {rs:+.2f}pp  "
                  f"oracle-room {rm:+.1f}pp", flush=True)
        if per:
            R = np.array([v["resid"] for v in per.values()])
            S = np.array([v["share"] for v in per.values()])
            G = np.array([v["gain"] for v in per.values()])
            print(f"  --- across {len(R)} independent splits ---")
            print(f"  within-task residual: mean {R.mean():+.2f}pp  sd {R.std(ddof=1):.2f}  "
                  f"min {R.min():+.2f}  max {R.max():+.2f}")
            print(f"  between-task share  : mean {S.mean():.1f}%  sd {S.std(ddof=1):.1f}  "
                  f"min {S.min():.1f}  max {S.max():.1f}")
            print(f"  router gain         : mean {G.mean():+.2f}pp  sd {G.std(ddof=1):.2f}")
            out[name] = per
    Path("multisplit_results.json").write_text(json.dumps(out, indent=1, default=float))
    print("\nwrote multisplit_results.json")


if __name__ == "__main__":
    main()
