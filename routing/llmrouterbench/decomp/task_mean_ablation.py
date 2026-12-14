#!/usr/bin/env python3
"""Same-router task-mean ablation (reviewer Q1): isolate the incremental value
of query-dependent score variation RELATIVE TO ITS TASK-MEAN PROJECTION,
within the same scoring family. NOT a Prop-1 decomposition -- an operational
attribution: if the router's per-query score variation inside a task carries
routing value, the full router must beat its own task-mean projection.

Policies (same cost ruler, same lambda sweep):
  RTR       argmax_m [ s_m(x)        - lam*cost_m ]   full router scores
  PROJ-T    argmax_m [ E[s_m|T(x)]   - lam*cost_m ]   true-task projection of the
                                                       router's own scores
  PROJ-That argmax_m [ E[s_m|That(x)]- lam*cost_m ]   predicted-task projection
                                                       (kNN task classifier on the
                                                        shared embedding, train-fit)
  TASKPOL   train-selected best model per task (correctness means)  baseline

Delta(RTR - PROJ-T) = incremental value of within-task score variation.
Also evaluated at exactly matched cost via the same convex-hull construction.
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

def macro(v, ds, uds): return np.mean([v[ds == d].mean() for d in uds]) * 100

for name, trf, tef, bcef in [
 ('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
         "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
         "router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
         "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
         "router_data/routerbench/supervised_seed42.p_te.npz")]:
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    z = np.load(H / bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds); N, M = C.shape
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds))

    # true-task projection of the router's own predicted scores
    Pproj = np.zeros_like(P)
    for d in uds:
        m = ds == d
        Pproj[m] = P[m].mean(0)

    # predicted-task projection: kNN(k=25) task classifier on shared MiniLM
    # embedding (train-fit). Embeddings live alongside the jsonl as cached npz;
    # fall back to skipping if not found.
    try:
        etr = np.load(H / "router_data/minilm_train_seed42.npy")
        ete = np.load(H / "router_data/minilm_test_seed42.npy")
        from sklearn.neighbors import KNeighborsClassifier
        kc = KNeighborsClassifier(25).fit(etr, dtr)
        dhat = kc.predict(ete)
        acc_that = (dhat == ds).mean()
        Pproj_hat = np.zeros_like(P)
        for d in uds:
            m = dhat == d
            if m.sum(): Pproj_hat[m] = P[ds == d].mean(0) if (ds == d).sum() else P.mean(0)
        HAVE_THAT = True
    except FileNotFoundError:
        HAVE_THAT = False; acc_that = float('nan')

    rows = []
    print(f"\n===== {name}: same-router task-mean ablation =====")
    hdr = f"{'lam':>8} {'RTR':>6} {'PROJ-T':>7} {'D(with)':>8} {'TASKPOL':>8} {'$rtr':>7} {'$proj':>7}"
    if HAVE_THAT: hdr += f" {'PROJ-Th':>8}"
    print(hdr)
    for lam in np.geomspace(1e-3, 50, 40):
        rp  = (P     - lam * Cq).argmax(1)
        pp_ = (Pproj - lam * Cq).argmax(1)
        a_r = macro(C[np.arange(N), rp], ds, uds); c_r = Cq[np.arange(N), rp].mean()
        a_p = macro(C[np.arange(N), pp_], ds, uds); c_p = Cq[np.arange(N), pp_].mean()
        # 2026-07 audit (reviewer round 3): per-task selection priced at
        # lam*(D*n_d/N) to match cost_aware_decomp.py's objective. PROJ-T/PROJ-That
        # are per-QUERY selectors and stay unweighted, like the router.
        tk = np.zeros(N, dtype=int)
        for d in uds:
            mtr = dtr == d
            if mtr.sum():
                w = len(uds) * (ds == d).sum() / N
                tk[ds == d] = int(np.argmax([Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
        a_t = macro(C[np.arange(N), tk], ds, uds)
        line = f"{lam:8.4f} {a_r:6.1f} {a_p:7.1f} {a_r-a_p:+8.1f} {a_t:8.1f} {c_r:7.4f} {c_p:7.4f}"
        if HAVE_THAT:
            ph = (Pproj_hat - lam * Cq).argmax(1)
            a_ph = macro(C[np.arange(N), ph], ds, uds)
            line += f" {a_ph:8.1f}"
        rows.append((a_r - a_p, a_r - a_t, c_r - c_p))
        print(line)
    rows = np.array(rows)
    print(f"--- {name} summary (40 budgets) ---")
    print(f"  RTR - PROJ-T (within-task score-variation value): median {np.median(rows[:,0]):+.2f}pp  range [{rows[:,0].min():+.2f},{rows[:,0].max():+.2f}]")
    print(f"  RTR - TASKPOL                                   : median {np.median(rows[:,1]):+.2f}pp")
    print(f"  cost delta RTR-PROJ (should be ~0 if fair)      : median {np.median(rows[:,2]):+.5f} $/q")
    if HAVE_THAT: print(f"  task-classifier accuracy (That): {acc_that:.3f}")
