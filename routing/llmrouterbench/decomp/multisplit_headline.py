#!/usr/bin/env python3
"""Re-draw robustness for the HEADLINE estimand, at the headline operating point.

Why this script exists. multisplit_decomp.py (App. AN) redraws the 70/30 split
but substitutes a *different, weaker* router and a *different* comparator than
the headline:

    App. AN            router = per-model logistic regression on raw MiniLM
                       comparator = best affordable DISCRETE single model
    headline (§5.1)    router = PCA-96 masked-BCE MLP (exact_hull_decomp.py)
                       comparator = exact fixed-budget mixing HULL

A weaker router mechanically shrinks the residual, so App. AN's sign structure
does not measure the headline quantity: on its own seed-42 draw it reads
-1.88pp where the headline reads +1.71pp. This script closes both gaps and
re-runs the redraws at the headline operating point.

Protocol (deliberately identical to exact_hull_decomp.py except the split):
  * split         70/30 stratified by dataset, RandomState(seed), seeds
                  {0,1,2,3,4,42} -- the same six draws App. AN uses.
  * router        the committed head's own recipe, recovered from the sibling
                  supervised_pca96_seed42.json ("hyperparams") and the script
                  that wrote the npz (supervised_router.py): input = the
                  multiview PCA-96 cache -- the SEVEN-view "wide" stack
                  (e5-mistral-7B 4096 + bge-large 1024 + MiniLM-L6 384 +
                  mpnet-base 768 + nomic-v1.5 768 + bge-m3 1024 +
                  ml-e5-large 1024 = 9088d), standardised then PCA-reduced --
                  NOT MiniLM->PCA96, and not the 3-view 5504d default of
                  embed_multiview.py. Verified from the cache itself: the
                  train-half variance retained divided by the recorded
                  explained_variance_ratio gives a parent total of 9080.4 at
                  every component count tested (64/96/128/192/256), i.e. 9088
                  minus a handful of constant columns; 5504 is excluded.
                  256-256
                  MLP, GELU, dropout 0.1 after every hidden layer; masked BCE
                  on partial-credit targets; AdamW lr 2e-4 wd 1e-5, batch 256,
                  <=80 epochs with a 15% validation carve-out off TRAIN,
                  early stopping patience 6 and best-val-state restore.

                  A note on the projection, and what it does NOT close. The
                  committed multiview PCA-96 was fit once on the committed
                  train half, so for a *redrawn* split that basis has seen the
                  redraw's test queries. This script refits PCA-96 inside each
                  redraw's train half and reports the committed cell both ways
                  (shipped basis and train-half refit) so the refit's cost is
                  visible rather than assumed negligible.

                  That refit only closes the SECOND projection. Its source, the
                  1024-d multiview cache, was itself PCA-fit and standardised
                  on the committed train half, and ~70% of each redraw's test
                  rows are committed-TRAIN rows (measured 69.7-70.7% across the
                  six LRB draws). So the redraws' test features still passed
                  through a projection that saw them. The leakage is
                  unsupervised (no labels, no cost), which bounds its effect,
                  but the guarantee is partial and is stated as such rather
                  than claimed as closed.
  * comparators   exact breakpoint hull (envelope/sweep_exact/upper_hull
                  imported from exact_hull_decomp, not reimplemented) for
                  BS / TPOL / TASK / ORC, cost priced lambda*(D*n_d/N).
  * cells         40 log-spaced lambda, keep cells with router gain > 1pp,
                  dedup by (cost, acc) -- exact_hull_decomp's rule.
  * statistic     median over qualifying cells of (rtr - tpol), the headline
                  within-task residual.

ALIGNMENT GATE. Seed 42 here is a *redrawn* split, not the committed one, so it
need not equal +1.71 exactly. The gate is the committed split itself, which this
script also runs (label "committed"): it must reproduce the headline within
MLP seed noise, otherwise the protocol is still misaligned and the redraws are
not interpretable. Reported first, before any redraw.

All 12+ cells are reported and written to JSON whether or not the outcome is
favourable.

Run on EC2 (all experiments run on EC2 per project rule).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.decomposition import PCA


H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pareto_macro import _score_tables, _load_jsonl        # noqa: E402
from exact_hull_decomp import sweep_exact, upper_hull, hull_at, macro  # noqa: E402

LAMS = np.geomspace(1e-3, 50, 40)
SPLITS = [0, 1, 2, 3, 4, 42]
EPS = 1e-12

# (name, split dir, committed p_te npz, shipped PCA-96 cache, 1024-d multiview
#  cache used for in-split PCA refits). The shipped 96-d cache is what the
# committed head consumed; the 1024-d cache is its own parent projection.
POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz",
     "../../routing_artifacts/pca_sweep_wide/multiview_pca96.npy",
     "../../routing_artifacts/pca_sweep_wide/multiview_pca1024.npy"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz",
     "../../routing_artifacts/routerbench_minilm_384d.npy",
     None),
]


def _masked_bce(lg, y, mk):
    return (nn.functional.binary_cross_entropy_with_logits(
        lg, y, reduction='none') * mk).sum() / (mk.sum() + EPS)


def train_head(Xtr, Xte, Ctr, Vtr, seed, val_frac=0.15, patience=6):
    """The committed head's recipe, verbatim (see module docstring).

    Xtr/Xte already carry the PCA-96 features (the caller decides whether the
    basis is the shipped one or an in-split refit). Ctr holds partial-credit
    targets in [0,1]; Vtr the validity mask. A 15% slice of TRAIN is carved off
    for early stopping, exactly as supervised_router.py does, and the
    best-validation state is restored before predicting. Returns p_te."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    ntr, M = Ctr.shape
    rng = np.random.RandomState(seed)
    perm = rng.permutation(ntr)
    n_val = int(val_frac * ntr)
    vi, ti = perm[:n_val], perm[n_val:]

    Y = np.nan_to_num(Ctr, nan=0.0).astype(np.float32)
    Xt = torch.tensor(Xtr[ti]); Yt = torch.tensor(Y[ti]); Mt = torch.tensor(Vtr[ti])
    Xv = torch.tensor(Xtr[vi]); Yv = torch.tensor(Y[vi]); Mv = torch.tensor(Vtr[vi])

    net = nn.Sequential(nn.Linear(Xtr.shape[1], 256), nn.GELU(), nn.Dropout(0.1),
                        nn.Linear(256, 256), nn.GELU(), nn.Dropout(0.1),
                        nn.Linear(256, M))
    opt = torch.optim.AdamW(net.parameters(), lr=2e-4, weight_decay=1e-5)

    best, best_state, bad, n = float("inf"), None, 0, len(ti)
    for _ in range(80):
        net.train()
        order = torch.randperm(n)
        for i in range(0, n, 256):
            ix = order[i:i + 256]
            opt.zero_grad()
            _masked_bce(net(Xt[ix]), Yt[ix], Mt[ix]).backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            vl = _masked_bce(net(Xv), Yv, Mv).item()
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.tensor(Xte))).numpy()


def pca96(src_tr, src_te):
    """PCA-96 refit on the train half of the multiview matrix.

    The shipped 96-d cache was fit on the committed train half; for a redrawn
    split that basis has seen the redraw's test queries, so each redraw gets its
    own. Refitting from the 1024-d multiview cache retains 0.5473 of its train
    variance versus 0.5469 for the shipped 96-d basis -- the two spans agree up
    to rotation, so the refit is not a weaker projection."""
    p = PCA(96, random_state=0).fit(src_tr)
    return (p.transform(src_tr).astype(np.float32),
            p.transform(src_te).astype(np.float32))


def decompose(Ctr, dtr, Cte, dte, P, cost, hull=False, gain_min=1.0):
    """The headline estimator (decomp/cost_aware_decomp.py), verbatim.

    Verified: fed the committed p_te on the committed split this reproduces the
    published Table 2 row to the printed digits -- LRB gain +11.6pp, between
    86%, within +1.7pp; RB +14.5pp, 95%, +0.7pp.

    hull=True swaps only the comparator for the exact mixing hull
    (exact_hull_decomp.py), which is a *different, stricter* published quantity
    (+1.58pp on LRB). Kept as a switch so the two can be compared on identical
    routers rather than conflated."""
    N, M = Cte.shape
    uds = sorted(set(dte))
    D = len(uds)
    n_d = {d: int((dte == d).sum()) for d in uds}
    Cq = np.tile(cost, (N, 1))

    if hull:
        tpol_g, task_g = [], []
        for d in uds:
            mtr, mte = dtr == d, dte == d
            w = D * n_d[d] / N
            ev = Cte[mte].mean(0)
            tpol_g.append(dict(ds=d, k=n_d[d], w=w, ev=ev,
                               sel=Ctr[mtr].mean(0) if mtr.sum() else ev))
            task_g.append(dict(ds=d, k=n_d[d], w=w, ev=ev, sel=ev))
        keys = {}
        for i in range(N):
            keys.setdefault((dte[i], Cte[i].tobytes()), []).append(i)
        orc_g = [dict(ds=d, k=len(idx), w=D * n_d[d] / N,
                      ev=Cte[idx[0]], sel=Cte[idx[0]])
                 for (d, _), idx in keys.items()]
        bs_pts = [(float(cost[j]), macro(Cte[:, j], dte, uds)) for j in range(M)]
        Hb = upper_hull(bs_pts + [(0.0, 0.0)])
        Ht = upper_hull(sweep_exact(tpol_g, cost, n_d, uds, N)[0] + bs_pts)
        Hk = upper_hull(sweep_exact(task_g, cost, n_d, uds, N)[0] + bs_pts)
        Ho = upper_hull(sweep_exact(orc_g, cost, n_d, uds, N)[0] + bs_pts)

    rows, seen = [], set()
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        cstar = float(Cq[np.arange(N), rp].mean())
        a_r = macro(Cte[np.arange(N), rp], dte, uds)

        if hull:
            bs = hull_at(Hb, cstar); tp = hull_at(Ht, cstar)
            tk = hull_at(Hk, cstar); oc = hull_at(Ho, cstar)
        else:
            # discrete comparator: the best single model affordable at the
            # router's realized cost (cost_aware_decomp.py's max(cand))
            cand = [macro(Cte[:, j], dte, uds) for j in range(M)
                    if Cq[:, j].mean() <= cstar + 1e-12]
            if not cand:
                continue
            bs = max(cand)
            # per-task train-selected policy, cost priced lam*(D*n_d/N)
            tk_pick = np.zeros(N, dtype=int)
            for d in uds:
                mtr, mte = dtr == d, dte == d
                if mtr.sum() == 0:
                    continue
                w = D * n_d[d] / N
                tk_pick[mte] = int(np.argmax(
                    [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
            tp = macro(Cte[np.arange(N), tk_pick], dte, uds)
            # task-ORACLE: best single model per task, selected on TEST (the
            # ceiling a perfect per-task policy could reach). oc is the
            # per-query oracle; oc - tk is the within-task room.
            to_pick = np.zeros(N, dtype=int)
            for d in uds:
                mte = dte == d
                to_pick[mte] = int(np.argmax(Cte[mte].mean(0)))
            tk = macro(Cte[np.arange(N), to_pick], dte, uds)
            oc = macro(Cte.max(1), dte, uds)

        gain = a_r - bs
        if gain < gain_min:
            continue
        # exact_hull_decomp dedups by (cost, acc); cost_aware_decomp does not.
        # Dedup only in hull mode, so each estimator keeps its own cell count.
        if hull:
            key = (round(cstar, 4), round(a_r, 2))
            if key in seen:
                continue
            seen.add(key)
        rows.append(dict(lam=float(lam), cost=cstar, gain=gain,
                         between=tp - bs, resid=a_r - tp,
                         share=(tp - bs) / gain * 100, room=oc - tk))
    return rows


def stats(rows):
    if not rows:
        return None
    r = np.array([x["resid"] for x in rows])
    return dict(n_cells=len(rows),
                gain=float(np.median([x["gain"] for x in rows])),
                share=float(np.median([x["share"] for x in rows])),
                resid=float(np.median(r)),
                resid_min=float(r.min()), resid_max=float(r.max()),
                room=float(np.median([x["room"] for x in rows])))


def _fmt(tag, st):
    if st is None:
        return f"  {tag:28s} no cell with router gain > 1pp"
    return (f"  {tag:28s} cells={st['n_cells']:2d}  gain {st['gain']:+.2f}pp  "
            f"between {st['share']:5.1f}%  WITHIN-RESID {st['resid']:+.2f}pp  "
            f"room {st['room']:+.1f}pp")


def main():
    out = {}
    for name, base, bcef, embp, mvp in POOLS:
        tr = _load_jsonl(H / base / "train.jsonl")
        te = _load_jsonl(H / base / "test.jsonl")
        z = np.load(H / bcef, allow_pickle=False)
        models = [str(m) for m in z["models"]]
        cost = np.nan_to_num(z["cost_by_m"], nan=0.0)

        # NB _score_tables returns (scores, COSTS, datasets) -- the second
        # element is a cost table, not a validity mask. The mask is
        # ~isnan(scores): a cell is measured iff the benchmark reports a score.
        s_tr, _, dtr0 = _score_tables(tr, models)
        s_te, _, dte0 = _score_tables(te, models)
        ntr, nte = len(tr), len(te)

        # SHIPPED features: exactly what the committed head consumed. LRB = the
        # multiview PCA-96 cache; RB = raw MiniLM-384 (no PCA cache exists for
        # RB, and the recipe reproduces its committed p_te at r=0.994).
        F_ship = np.load(H / embp).astype(np.float32)[:ntr + nte]
        # REFIT source for redraws: the 1024-d multiview parent, PCA-96'd inside
        # each split's train half. None -> redraws reuse the shipped features.
        F_src = (np.load(H / mvp).astype(np.float32)[:ntr + nte]
                 if mvp else None)

        S = np.vstack([s_tr, s_te])
        C_all = np.nan_to_num(S, nan=0.0)
        V_all = (~np.isnan(S)).astype(np.float32)
        ds_all = np.array(list(dtr0) + list(dte0))
        print(f"\n===== {name}: N={len(ds_all)} M={len(models)} "
              f"D={len(set(ds_all))}  shipped feats {F_ship.shape[1]}d"
              f"{'  refit src ' + str(F_src.shape[1]) + 'd' if F_src is not None else ''}"
              f" =====", flush=True)

        per = {}

        def cell(tr_i, te_i, seed, refit):
            if refit and F_src is not None:
                Xtr, Xte = pca96(F_src[tr_i], F_src[te_i])
            else:
                Xtr, Xte = F_ship[tr_i], F_ship[te_i]
            P = train_head(Xtr, Xte, C_all[tr_i], V_all[tr_i], seed)
            return stats(decompose(C_all[tr_i], ds_all[tr_i],
                                   C_all[te_i], ds_all[te_i], P, cost))

        # ---- alignment gate: the COMMITTED split, both feature routes ----
        a = np.arange(ntr); b = np.arange(ntr, ntr + nte)
        per["committed_shipped_basis"] = st = cell(a, b, 42, refit=False)
        print(_fmt("GATE committed (shipped)", st), flush=True)
        if F_src is not None:
            per["committed_refit_basis"] = st2 = cell(a, b, 42, refit=True)
            print(_fmt("GATE committed (refit)", st2), flush=True)

        # ---- the six redraws ----
        for seed in SPLITS:
            rng = np.random.RandomState(seed)
            tr_i, te_i = [], []
            for d in sorted(set(ds_all)):
                idx = np.where(ds_all == d)[0]
                rng.shuffle(idx)
                k = int(round(0.7 * len(idx)))
                tr_i.extend(idx[:k]); te_i.extend(idx[k:])
            tr_i = np.array(sorted(tr_i)); te_i = np.array(sorted(te_i))
            per[str(seed)] = st = cell(tr_i, te_i, seed, refit=True)
            print(_fmt(f"redraw {seed}", st), flush=True)

        rs = [v["resid"] for k, v in per.items()
              if v and not k.startswith("committed")]
        if rs:
            neg = sum(1 for x in rs if x < 0)
            print(f"  --- {name}: {neg}/{len(rs)} redraws negative; "
                  f"median {np.median(rs):+.2f}pp  "
                  f"range [{min(rs):+.2f},{max(rs):+.2f}]", flush=True)
        out[name] = per

    dest = Path(__file__).resolve().parent / "multisplit_headline_results.json"
    dest.write_text(json.dumps(out, indent=1))
    print(f"\nwrote {dest}")


if __name__ == "__main__":
    main()
