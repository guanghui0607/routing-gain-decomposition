#!/usr/bin/env python3
"""Predicted-task comparator, on the HEADLINE hull and with a clustered CI.

Reviewer item 3. App. AN's two-stage table (routers/two_stage_router.py) reports
that the *deployable* predicted-task policy edges the *true*-task policy on LRB,
"+10.4 vs +10.1pp", and the main text repeats it as the deployable version
"beats" the comparator. Two things are missing before that sentence can carry
weight:

  1. It is computed against the DISCRETE realized-cost comparator, not the
     exact mixing hull the headline decomposition uses. The two-stage policy and
     the true-task policy sit at different realized costs, so comparing their
     gains over a step-function baseline can reward whichever one happens to
     land just past a cost breakpoint. On the hull both are read at a COMMON
     budget, which is the comparison the claim actually needs.
  2. It has no interval. +0.3pp is small; whether it is distinguishable from 0
     decides between "beats" and "is level with".

This script fixes both, changing nothing else:

  * the two policies are evaluated as policy FAMILIES swept over mu and hulled
    with exact_hull_decomp.sweep_exact / upper_hull -- the same machinery, and
    the same lam*(D*n_d/N) pricing, as the headline;
  * TSTAGE's groups are the PREDICTED task (a partition of test queries by the
    stage-1 classifier's output), so its accuracy contribution is measured on
    exactly the queries it actually routes -- mis-assigned queries hurt it,
    which is the whole point of calling it deployable;
  * both hulls are read at the router's realized cost c*(lam) on the canonical
    40-point grid, and the paired difference TSTAGE - TPOL is bootstrapped over
    DATASET clusters with B=2000, seed 42 -- identical resampling to
    hierarchical_bootstrap_ci.py, plus the RB MMLU-block variant.

Stage 1 is the published one: logistic regression (C=1) on l2-normalised MiniLM,
trained on the train split with the dataset label as class. No test label is
used anywhere in TSTAGE.

Reported per (pool, clustering): the median-over-cells gains of both policies,
the paired median difference, its 95% CI, and the verdict -- "beats" only if the
CI excludes 0.

Pure CPU post-processing over committed correctness tables and cached
embeddings; no model inference.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pareto_macro import _score_tables, _load_jsonl            # noqa: E402
from exact_hull_decomp import sweep_exact, upper_hull, hull_at, macro  # noqa: E402

LAMS = np.geomspace(1e-3, 50, 40)
B = 2000
SEED = 42

POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz",
     "../../routing_artifacts/ec2_minilm_384d.npy"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz",
     "../../routing_artifacts/routerbench_minilm_384d.npy"),
]


def hull_curves(C, Ctr, grp, dtr, pred, cost, ugrp, sel_tab):
    """Build BS / TPOL / TSTAGE hulls for one (possibly resampled) sample.

    Two label spaces are kept deliberately separate, because conflating them is
    the easy way to get this wrong:

      grp / ugrp   the MACRO grouping. Under a bootstrap resample a dataset may
                   be drawn twice, and each copy must count once in the macro
                   average, so copies carry distinct labels ("gsm8k#0",
                   "gsm8k#1").
      sel_tab      the train-selected per-task utility table, keyed by the
                   ORIGINAL dataset name. Stage 1 predicts an original dataset
                   name, so a MISCLASSIFIED query must be routed by the policy
                   of the dataset it was predicted to be -- which is a real
                   policy regardless of which copies were drawn. Keying the
                   prediction by copy label instead would send misrouted queries
                   to a group that does not exist, silently dropping them from
                   TSTAGE and erasing exactly the misclassification cost this
                   comparison exists to charge it.

    Groups are priced w = D*n_d/N with D and N from THIS sample, so a resample is
    priced consistently with its own composition. The hull cannot be reduced to
    per-dataset scalars, so it is rebuilt per replicate.

    TPOL   groups = TRUE task; selection from sel_tab[true task]. The published
           comparator: a free idealization, since it is handed the test label.
    TSTAGE groups = (true task, PREDICTED task) cells; selection from
           sel_tab[predicted task]. Fully deployable, and misclassification
           costs it because the cell's accuracy is measured on its own queries.
    """
    M = len(cost)
    N = len(grp)
    D = len(ugrp)
    n_d = {d: int((grp == d).sum()) for d in ugrp}

    tpol_g, tstg_g = [], []
    for d in ugrp:
        mte = grp == d
        if not mte.sum():
            continue
        w = D * n_d[d] / N
        ev_d = C[mte].mean(0)
        # base name: the original dataset this copy came from
        base = d.split("#")[0]
        sel = sel_tab.get(base)
        tpol_g.append(dict(ds=d, k=int(mte.sum()), w=w, ev=ev_d,
                           sel=sel if sel is not None else ev_d))
        # TSTAGE: split this macro group by the stage-1 PREDICTED dataset, and
        # let each piece be selected by that prediction's own policy.
        for pd in sorted(set(pred[mte].tolist())):
            mm = mte & (pred == pd)
            psel = sel_tab.get(pd)
            tstg_g.append(dict(ds=d, k=int(mm.sum()), w=w,
                               ev=C[mm].mean(0),
                               sel=psel if psel is not None else C[mm].mean(0)))

    bs_pts = [(float(cost[j]), macro(C[:, j], grp, ugrp)) for j in range(M)]
    Hb = upper_hull(bs_pts + [(0.0, 0.0)])
    Ht = upper_hull(sweep_exact(tpol_g, cost, n_d, ugrp, N)[0] + bs_pts)
    Hs = upper_hull(sweep_exact(tstg_g, cost, n_d, ugrp, N)[0] + bs_pts)
    return Hb, Ht, Hs, N, n_d


def cells(C, P, Ctr, grp, dtr, pred, cost, ugrp, sel_tab, thr=1.0):
    """Median-over-qualifying-cells gains of TPOL and TSTAGE, read on the hull
    at the router's realized cost. Returns (g_tpol, g_tstage, n_cells)."""
    Hb, Ht, Hs, N, _ = hull_curves(C, Ctr, grp, dtr, pred, cost, ugrp, sel_tab)
    Cs, dss = C, grp
    Cq = np.tile(cost, (len(dss), 1))
    Psub = P
    gt, gs = [], []
    for lam in LAMS:
        rp = (Psub - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(len(dss)), rp].mean())
        a_r = macro(Cs[np.arange(len(dss)), rp], dss, ugrp)
        bs = hull_at(Hb, cstar)
        if a_r - bs < thr:
            continue
        gt.append(hull_at(Ht, cstar) - bs)
        gs.append(hull_at(Hs, cstar) - bs)
    if not gt:
        return np.nan, np.nan, 0
    return float(np.median(gt)), float(np.median(gs)), len(gt)


def main():
    out = {}
    for name, base, bcef, embf in POOLS:
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        z = np.load(H / bcef, allow_pickle=True)
        models = [str(m) for m in z["models"]]
        C = np.nan_to_num(z["te_score"], nan=0.0)
        P = np.nan_to_num(z["p_te"], nan=0.0)
        cost = np.nan_to_num(z["cost_by_m"], nan=0.0)
        _, _, ds = _score_tables(te, models)
        ds = np.array([str(d) for d in ds])
        s_tr, _, dtr = _score_tables(tr, models)
        Ctr = np.nan_to_num(s_tr, nan=0.0)
        dtr = np.array([str(d) for d in dtr])
        ntr = len(tr)

        E = Normalizer("l2").fit_transform(
            np.load(H / embf).astype(np.float32))
        assert len(E) == ntr + len(te), (len(E), ntr, len(te))
        clf = LogisticRegression(C=1, max_iter=1000).fit(E[:ntr], dtr)
        pred = clf.predict(E[ntr:])
        tacc = float((pred == ds).mean())

        uds_all = sorted(set(ds))
        # train-selected utility intercepts, keyed by ORIGINAL dataset name.
        # Independent of the resample, so computed once.
        sel_tab = {d: Ctr[dtr == d].mean(0) for d in sorted(set(dtr))
                   if (dtr == d).sum()}
        gt, gs, nc = cells(C, P, Ctr, ds, dtr, pred, cost, uds_all, sel_tab)
        print(f"\n===== {name}: hull-read two-stage vs true-task "
              f"(stage-1 acc {100*tacc:.1f}%, {nc} cells) =====", flush=True)
        print(f"  TPOL   (true task, comparator) : {gt:+.2f}pp")
        print(f"  TSTAGE (predicted task, deploy): {gs:+.2f}pp")
        print(f"  paired difference TSTAGE-TPOL  : {gs-gt:+.2f}pp", flush=True)

        # clustered bootstrap on the paired difference
        D = len(uds_all)
        schemes = {"dataset": [[d] for d in uds_all]}
        mmlu = [d for d in uds_all if d.lower().startswith("mmlu-")]
        if len(mmlu) > 1:
            schemes["mmlu_block"] = [[d] for d in uds_all
                                     if d not in set(mmlu)] + [mmlu]

        out[name] = dict(stage1_acc=tacc, n_cells=nc,
                         tpol=gt, tstage=gs, diff=gs - gt, boot={})
        for sname, blocks in schemes.items():
            rng = np.random.RandomState(SEED)
            nb = len(blocks)
            diffs, tps, tss = [], [], []
            for b in range(B):
                drawn = []
                for j in rng.randint(0, nb, nb):
                    blk = blocks[j]
                    drawn.extend(rng.choice(blk, len(blk), replace=True).tolist()
                                 if len(blk) > 1 else blk)
                # A resampled dataset multiset. Only the MACRO grouping gets a
                # copy-suffixed label, so a twice-drawn dataset counts twice in
                # the macro average. `pred` keeps its ORIGINAL dataset names and
                # is indexed through sel_tab, so a misclassified query is still
                # routed by a real policy and is still charged for the mistake.
                idx, labs = [], []
                for r, d in enumerate(drawn):
                    w = np.where(ds == d)[0]
                    idx.append(w)
                    labs.append(np.full(len(w), f"{d}#{r}"))
                idx = np.concatenate(idx)
                labs = np.concatenate(labs)
                a, c, n = cells(C[idx], P[idx], Ctr, labs, dtr, pred[idx],
                                cost, sorted(set(labs)), sel_tab)
                if n and not (np.isnan(a) or np.isnan(c)):
                    tps.append(a); tss.append(c); diffs.append(c - a)
            diffs = np.array(diffs)
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            verdict = ("TSTAGE BEATS TPOL" if lo > 0 else
                       "TPOL BEATS TSTAGE" if hi < 0 else
                       "LEVEL (CI contains 0)")
            out[name]["boot"][sname] = dict(
                n_blocks=nb, B=len(diffs), diff=float(np.median(diffs)),
                ci95=[float(lo), float(hi)],
                tpol_med=float(np.median(tps)), tstage_med=float(np.median(tss)),
                verdict=verdict)
            print(f"  [{sname}] {nb} units, B={len(diffs)}: "
                  f"diff {np.median(diffs):+.2f}pp  "
                  f"95% CI [{lo:+.2f},{hi:+.2f}]  -> {verdict}", flush=True)

    dest = H / "results" / "twostage_hull_ci.json"
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
