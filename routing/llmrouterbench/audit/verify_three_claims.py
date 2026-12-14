#!/usr/bin/env python3
"""Independent verification of three main-paper numbers that had no committed
source script, so every number in the paper is reproducible from committed
data. Nothing here is a new experiment; each block recomputes a claim.

  (1) Intro: "a 47x and a 71x per-query cost spread in the two pools we
      study, at model-level mean cost."  ->  max_j mean_i cost[i,j] divided
      by min_j mean_i cost[i,j], on the SAME pools and model lists the
      decomposition uses (LRB = AvengersPro release, RB = RouterBench).
  (2) Sec 5.1: "two or more models are correct on 73% of LRB queries."
      Correctness threshold is the canonical score>=0.999 used by mi/.
      Reported over all queries; the routable-only variant is printed too
      because the surrounding sentence is about the within-task room, which
      is defined on routable queries.
  (3) Table 2 denominator: the within-task column is "% of the label's own
      entropy = mean H(M*|T)". The table reads 0.05 bits = 2.0% for LRB,
      which implies a denominator of ~2.5 bits, while App. AB's
      lambda-sweep paragraph says "target entropy 1.85-2.07 bits". This
      block prints BOTH the query-weighted and the unweighted per-task mean
      H(M*|T), for cheapest-correct and for M*_lambda at lambda in
      {0,1,5,20}, so the two statements can be checked against one
      denominator each.

Run on EC2 (all experiments run on EC2 per project rule).
"""
import sys
import numpy as np
from pathlib import Path

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

LOG2 = np.log(2)
POOLS = [
    ("LRB", "baselines/AvengersPro/data/seed42_split0.7",
     "router_data/supervised_pca96_seed42.p_te.npz"),
    ("RB", "baselines/RouterBench/data/seed42_split0.7",
     "router_data/routerbench/supervised_seed42.p_te.npz"),
]


def Hd(lab):
    """Entropy in bits of an integer label array."""
    c = np.bincount(lab).astype(float)
    p = c[c > 0] / c.sum()
    return float(-(p * np.log(p)).sum() / LOG2)


def load(base, bce):
    tr = _load_jsonl(H / base / "train.jsonl")
    te = _load_jsonl(H / base / "test.jsonl")
    z = np.load(H / bce, allow_pickle=True)
    models = [str(m) for m in z["models"]]
    rows = tr + te
    s, c, ds = _score_tables(rows, models)
    return rows, models, s, c, np.array(ds), len(tr)


def claim1_cost_spread():
    print("=" * 72)
    print("(1) per-query cost spread at model-level mean cost")
    print("=" * 72)
    out = {}
    for name, base, bce in POOLS:
        rows, models, s, c, ds, ntr = load(base, bce)
        # nan cost = model not run on that query; exclude from the model's mean
        # rather than treating it as free (no [:N]-style silent handling).
        cm = np.array([np.nanmean(c[:, j]) for j in range(len(models))])
        n_nan = int(np.isnan(c).sum())
        assert not np.isnan(cm).any(), "a model has no priced query at all"
        lo, hi = cm.min(), cm.max()
        jlo, jhi = int(cm.argmin()), int(cm.argmax())
        print(f"{name}: N={len(rows)} M={len(models)}  nan cost cells={n_nan}")
        print(f"  cheapest  {models[jlo]:<45} {lo:.6g}")
        print(f"  dearest   {models[jhi]:<45} {hi:.6g}")
        print(f"  SPREAD = {hi/lo:.2f}x")
        # sensitivity: nan->0 (the _score_tables default elsewhere)
        c0 = np.nan_to_num(c, nan=0.0).mean(0)
        print(f"  [nan->0 variant: {c0.max()/max(c0.min(),1e-30):.2f}x]")
        out[name] = hi / lo
    print()
    return out


def claim2_two_or_more():
    print("=" * 72)
    print("(2) fraction of queries with >=2 correct models")
    print("=" * 72)
    out = {}
    for name, base, bce in POOLS:
        rows, models, s, c, ds, ntr = load(base, bce)
        sc = np.nan_to_num(s, nan=0.0)
        for thr, tag in [(0.999, "score>=0.999 (canonical)"),
                         (0.5, "score>0.5")]:
            ok = sc >= thr if thr > 0.9 else sc > thr
            k = ok.sum(1)
            all_q = float((k >= 2).mean() * 100)
            routable = float((k[k >= 1] >= 2).mean() * 100)
            print(f"{name} {tag:<26} >=2 correct: {all_q:.1f}% of all queries"
                  f"   {routable:.1f}% of routable")
            if thr > 0.9:
                out[name] = (all_q, routable)
        # how many queries have any correct model at all, for context
        print(f"{name} routable (>=1 correct)        : "
              f"{(np.nan_to_num(s,nan=0.0)>=0.999).any(1).mean()*100:.1f}%")
    print()
    return out


def claim3_entropy_denominator():
    print("=" * 72)
    print("(3) mean H(M*|T): Table 2 denominator vs App. AB lambda sweep")
    print("=" * 72)
    for name, base, bce in POOLS:
        rows, models, s, c, ds, ntr = load(base, bce)
        M = len(models)
        correct = np.nan_to_num(s, nan=0.0) >= 0.999
        cost = np.where(np.isnan(c), 1e9, c)
        has = correct.any(1)
        sc = np.nan_to_num(s, nan=0.0)
        cmean = np.array([np.nanmean(c[:, j]) for j in range(M)])

        targets = [("cheapest-correct", np.where(correct, cost, 1e18).argmin(1))]
        for lam in (0, 1, 5, 20):
            # M*_lambda = argmax_m [c_m - lam*cost_m], the App. AB target.
            # Priced at model-level mean cost, matching the routers' cost model.
            targets.append((f"M*_lambda lam={lam}",
                            (sc - lam * cmean[None, :]).argmax(1)))

        print(f"-- {name} (M={M}, tasks={len(set(ds))}, "
              f"routable={int(has.sum())}/{len(ds)})")
        for tag, Mstar in targets:
            # mi/ scripts restrict to routable queries and to tasks with >=50
            # of them, and relabel to the classes present in that task.
            HW, WW = [], []
            for t in sorted(set(ds)):
                idx = np.where((ds == t) & has)[0]
                if len(idx) < 50:
                    continue
                y = Mstar[idx]
                _, yr = np.unique(y, return_inverse=True)
                HW.append(Hd(yr))
                WW.append(len(idx))
            HW, WW = np.array(HW), np.array(WW)
            wmean = float(np.average(HW, weights=WW))
            umean = float(HW.mean())
            print(f"   {tag:<22} mean H(M*|T): "
                  f"query-weighted {wmean:.3f} bits | "
                  f"unweighted {umean:.3f} bits | "
                  f"per-task range [{HW.min():.2f}, {HW.max():.2f}] "
                  f"({len(HW)} tasks)")
        # what a 0.05-bit within-task MI would score against each denominator
        if name == "LRB":
            HW, WW = [], []
            Mstar = np.where(correct, cost, 1e18).argmin(1)
            for t in sorted(set(ds)):
                idx = np.where((ds == t) & has)[0]
                if len(idx) < 50:
                    continue
                _, yr = np.unique(Mstar[idx], return_inverse=True)
                HW.append(Hd(yr))
                WW.append(len(idx))
            d = float(np.average(np.array(HW), weights=np.array(WW)))
            print(f"   -> Table 2 reads 0.05 bits = 2.0%; against this "
                  f"denominator 0.05/{d:.3f} = {0.05/d*100:.1f}%")
    print()


if __name__ == "__main__":
    claim1_cost_spread()
    claim2_two_or_more()
    claim3_entropy_denominator()
