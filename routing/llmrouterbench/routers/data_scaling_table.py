#!/usr/bin/env python3
"""Machine-readable data-scaling ladder for the supplement's data-invariance table.

`data_scaling.py` established the result (main text, invariance (ii)) but only
printed it; nothing was written to `results/`, so the ladder had no citable
artifact. This runs the identical experiment and serialises it, adding the three
deployable anchors the table needs to be read on its own: train-selected
best-single, the train-selected per-dataset between-oracle (the per-task
policy), and the per-query oracle. Estimators are IMPORTED from
`data_scaling.py` verbatim, not reimplemented.

Subsampling the TRAIN half is the experiment's independent variable, not a
truncation: test is always the full held-out split, every fraction is evaluated
on identical rows, and the row counts are recorded per fraction.

Usage:  python3 data_scaling_table.py [--seeds 3]
Writes: ../results/data_scaling.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import Normalizer

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pareto_macro import _score, _score_tables, _load_jsonl   # noqa: E402
from data_scaling import prox_pick, bce_pick                  # noqa: E402

FRACS = [0.1, 0.25, 0.5, 1.0]

POOLS = {
    "LRB": ("baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
            "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            "router_data/supervised_pca96_seed42.p_te.npz",
            "../../routing_artifacts/ec2_minilm_384d.npy"),
    "RB": ("baselines/RouterBench/data/seed42_split0.7/train.jsonl",
           "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
           "router_data/routerbench/supervised_seed42.p_te.npz",
           "../../routing_artifacts/routerbench_minilm_384d.npy"),
}


def run(name, trp, tep, bcep, embp, seeds):
    tr = _load_jsonl(HERE / trp)
    te = _load_jsonl(HERE / tep)
    z = np.load(HERE / bcep, allow_pickle=True)
    models = [str(m) for m in z["models"]]
    M = len(models)
    trs_f, _, trds = _score_tables(tr, models)
    tes, tec, teds = _score_tables(te, models)
    tev = ~np.isnan(tes)

    emb = np.load(HERE / embp).astype(np.float32)
    N = len(tr) + len(te)
    if emb.shape[0] != N:
        raise SystemExit(
            f"{name}: embedding cache has {emb.shape[0]} rows, pool has {N}; "
            "refusing to slice (see MEMORY: no silent truncation)")
    nrm = Normalizer("l2")
    Etr_f = nrm.fit_transform(emb[:len(tr)])
    Ete = nrm.transform(emb[len(tr):])
    Ntr = len(tr)

    def macro(P):
        return _score(np.where(tev, P, -np.inf), tes, tec, teds)[1] * 100

    # ---- deployable anchors, all selected on TRAIN, evaluated on TEST ----
    dsset = sorted(set(trds))
    acc = np.zeros((len(dsset), M))
    for di, d in enumerate(dsset):
        rows = [i for i in range(Ntr) if trds[i] == d]
        sub = trs_f[rows]
        v = ~np.isnan(sub)
        acc[di] = np.where(v.any(0),
                           np.where(v, sub, 0).sum(0) / v.sum(0).clip(min=1),
                           -1)
    bs_m = int(np.argmax(acc.mean(0)))
    sc = np.full((len(te), M), -1e9)
    sc[:, bs_m] = 1e9
    best_single = macro(sc)
    ds_best = {d: int(np.argmax(acc[di])) for di, d in enumerate(dsset)}
    sc = np.full((len(te), M), -1e9)
    sc[np.arange(len(te)), [ds_best.get(teds[i], bs_m) for i in range(len(te))]] = 1e9
    task_policy = macro(sc)
    oracle = macro(np.where(tev, tes, -np.inf))

    print(f"== {name}: Ntrain={Ntr} Ntest={len(te)} M={M} D={len(dsset)}", flush=True)
    print(f"   anchors: best-single {best_single:.2f}  task-policy "
          f"{task_policy:.2f}  oracle {oracle:.2f}", flush=True)

    rows_out = []
    for frac in FRACS:
        n = max(50, int(Ntr * frac))
        pr, bc = [], []
        for sd in seeds:
            r = np.random.RandomState(sd)
            idx = r.choice(Ntr, n, replace=False)
            Etr, trs = Etr_f[idx], trs_f[idx]
            pr.append(macro(prox_pick(Etr, Ete, trs)))
            bc.append(macro(bce_pick(Etr, Ete, trs)))
        rows_out.append(dict(
            frac=frac, n_train=n,
            prox_mean=float(np.mean(pr)), prox_sd=float(np.std(pr, ddof=1)),
            bce_mean=float(np.mean(bc)), bce_sd=float(np.std(bc, ddof=1)),
            prox_seeds=[float(x) for x in pr], bce_seeds=[float(x) for x in bc]))
        s = rows_out[-1]
        print(f"   {frac*100:5.0f}% n={n:<6} Prox {s['prox_mean']:6.2f}"
              f"+-{s['prox_sd']:.2f}   BCE {s['bce_mean']:6.2f}"
              f"+-{s['bce_sd']:.2f}", flush=True)

    p = [r["prox_mean"] for r in rows_out]
    print(f"   => Prox {p[0]:.2f} -> {p[-1]:.2f} "
          f"(delta {p[-1]-p[0]:+.2f}pp); half-data gap to full "
          f"{p[2]-p[-1]:+.2f}pp; full is {oracle-p[-1]:.1f}pp below oracle",
          flush=True)
    return dict(n_train_full=Ntr, n_test=len(te), n_models=M,
                n_datasets=len(dsset), models=models,
                best_single=float(best_single),
                task_policy=float(task_policy), oracle=float(oracle),
                rows=rows_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = tuple(range(a.seeds))
    out = {"seeds": list(seeds), "fracs": FRACS, "pools": {}}
    for name, args in POOLS.items():
        out["pools"][name] = run(name, *args, seeds=seeds)
    dest = Path(a.out) if a.out else HERE / "results" / "data_scaling.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"[+] wrote {dest}", flush=True)


if __name__ == "__main__":
    main()
