#!/usr/bin/env python3
"""a reviewer: is ORB-mixed's +3.4pp within-task residual driven by its four ~8B
open-weight models or by its task mix?

ORB-mixed shares its 13 frontier models with LRB (whose residual is ~0), so the
pool differs from LRB in two ways only: four added ~8B models and three
arenahard sub-category subsets that LRB does not have. This script re-runs the
exact protocol of decomp/cost_aware_decomp_orb.py (per-model logistic proxy on
MiniLM, realized-cost accounting, model-mean cost, 40 lambdas, median over
cells with gain > 1pp) under four arms:

  full          17 models x 8 subsets   (positive control: must reproduce +3.35pp)
  frontier13    drop the four ~8B models
  shared5       keep only the five subsets shared with LRB
  frontier13_shared5

Each arm runs on the committed seed-42 split (comparable to the published
number) and on 8 dataset-stratified 70/30 redraws of the pooled rows, with an
approximate Nadeau-Bengio corrected 95% interval over redraw means.
"""
import sys, json, numpy as np
from pathlib import Path
from scipy import stats as sps
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import Normalizer

H = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / "routing/llmrouterbench"
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

BASE = H / "baselines/OpenRouterBench-mixed/data/seed42_split0.7"
EMB = H / "baselines/OpenRouterBench-mixed/emb_minilm_384d.npy"
LAMS = np.geomspace(1e-3, 50, 40)
SMALL = ["DeepSeek-R1-0528-Qwen3-8B", "Qwen3-8B", "gemma-2-9b-it", "glm-4-9b-chat"]
SHARED = ["aime/hybrid", "arenahard", "gpqa/test", "livecodebench/test", "livemathbench/test"]
N_REDRAW = 8
TRAIN_FRAC = 0.7

tr0 = _load_jsonl(BASE / "train.jsonl"); te0 = _load_jsonl(BASE / "test.jsonl")
rows = tr0 + te0
emb_all = np.load(EMB).astype(np.float32)
assert len(emb_all) == len(rows), (len(emb_all), len(rows))
all_models = sorted(tr0[0]['records'].keys())
assert set(SMALL) <= set(all_models)


def mean_cost(rws, models):
    tot = np.zeros(len(models)); cnt = np.zeros(len(models))
    for r in rws:
        u = r.get('usages', {})
        for j, m in enumerate(models):
            c = u.get(m, {}).get('cost')
            if c is not None:
                tot[j] += float(c); cnt[j] += 1
    return tot / np.maximum(cnt, 1)


def residual(tr_idx, te_idx, models, keep_ds):
    tr = [rows[i] for i in tr_idx if rows[i]['dataset'] in keep_ds]
    te = [rows[i] for i in te_idx if rows[i]['dataset'] in keep_ds]
    etr = emb_all[[i for i in tr_idx if rows[i]['dataset'] in keep_ds]]
    ete = emb_all[[i for i in te_idx if rows[i]['dataset'] in keep_ds]]
    M = len(models)
    strn, _, dtr = _score_tables(tr, models); tes, _, ds = _score_tables(te, models)
    Ctr = np.nan_to_num(strn, nan=0.0); C = np.nan_to_num(tes, nan=0.0)
    dtr = np.array(dtr); ds = np.array(ds); N = len(te)
    cost = mean_cost(tr, models); Cq = np.tile(cost, (N, 1))
    uds = sorted(set(ds)); D = len(uds)
    nrm = Normalizer('l2'); Etr = nrm.fit_transform(etr); Ete = nrm.transform(ete)
    P = np.zeros((N, M), dtype=np.float32)
    for j in range(M):
        y = (Ctr[:, j] > 0.5).astype(int)
        if len(set(y)) < 2:
            P[:, j] = y[0]; continue
        P[:, j] = LogisticRegression(max_iter=2000).fit(Etr, y).predict_proba(Ete)[:, 1]
    s_dj = np.stack([[C[ds == d, j].mean() for j in range(M)] for d in uds])
    n_d = np.array([(ds == d).sum() for d in uds], float)
    res, gains, oks = [], [], 0
    for lam in LAMS:
        rp = (P - lam * Cq).argmax(1)
        r_d = np.array([C[np.where(ds == d)[0], rp[ds == d]].mean() for d in uds])
        rc_d = np.array([cost[rp[ds == d]].mean() for d in uds])
        t_d = []
        for d in uds:
            m = ds == d; mtr = dtr == d
            if mtr.sum() == 0:
                t_d.append(np.nan); continue
            w = D * m.sum() / N
            util = [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]
            t_d.append(C[m, int(np.argmax(util))].mean())
        ra = 100 * r_d.mean(); rc = (rc_d * n_d).sum() / n_d.sum()
        cand = [100 * s_dj[:, j].mean() for j in range(M) if cost[j] <= rc + 1e-12]
        if not cand:
            continue
        gain = ra - max(cand)
        if gain < 1.0:
            continue
        oks += 1; res.append(ra - 100 * np.nanmean(t_d)); gains.append(gain)
    if not res:
        return dict(residual_pp=float('nan'), gain_pp=float('nan'), n_cells=0, n_test=N, n_datasets=D)
    return dict(residual_pp=float(np.median(res)), gain_pp=float(np.median(gains)),
                n_cells=oks, n_test=N, n_datasets=D, n_models=M)


def redraw(seed):
    rng = np.random.RandomState(seed); tr_i, te_i = [], []
    by = {}
    for i, r in enumerate(rows):
        by.setdefault(r['dataset'], []).append(i)
    for d in sorted(by):
        ii = np.array(by[d]); rng.shuffle(ii); k = int(round(TRAIN_FRAC * len(ii)))
        tr_i += ii[:k].tolist(); te_i += ii[k:].tolist()
    return tr_i, te_i


def nb_ci(x, n_tr, n_te):
    x = np.asarray(x, float); J = len(x); m = x.mean(); v = x.var(ddof=1)
    se = np.sqrt((1 / J + n_te / n_tr) * v); t = sps.t.ppf(0.975, J - 1)
    return [float(m - t * se), float(m + t * se)]


ARMS = {
    "full": (all_models, sorted({r['dataset'] for r in rows})),
    "frontier13": ([m for m in all_models if m not in SMALL], sorted({r['dataset'] for r in rows})),
    "shared5": (all_models, SHARED),
    "frontier13_shared5": ([m for m in all_models if m not in SMALL], SHARED),
}
committed = (list(range(len(tr0))), list(range(len(tr0), len(rows))))
out = {"_doc": __doc__, "small_models": SMALL, "shared_subsets": SHARED, "arms": {}}
for name, (models, keep) in ARMS.items():
    c = residual(*committed, models, set(keep))
    reds = [residual(*redraw(1000 + s), models, set(keep)) for s in range(N_REDRAW)]
    rv = [r['residual_pp'] for r in reds]
    out["arms"][name] = {"committed_split": c, "redraws": reds,
                         "redraw_mean_pp": float(np.nanmean(rv)),
                         "redraw_nb95": nb_ci(rv, TRAIN_FRAC, 1 - TRAIN_FRAC),
                         "n_positive": int(np.sum(np.array(rv) > 0))}
    print(f"{name:20s} committed {c['residual_pp']:+.2f}pp (gain {c['gain_pp']:+.2f}, cells {c['n_cells']}, N={c['n_test']}) "
          f"| redraws mean {np.nanmean(rv):+.2f} NB95 {out['arms'][name]['redraw_nb95']} pos {out['arms'][name]['n_positive']}/{N_REDRAW}", flush=True)

pc = out["arms"]["full"]["committed_split"]["residual_pp"]
out["positive_control_ok"] = bool(abs(pc - 3.3522233366966248) < 0.05)
print("positive control (full, committed == published +3.3522):", out["positive_control_ok"], pc)
OUT.mkdir(parents=True, exist_ok=True)
json.dump(out, open(OUT / "orb_pool_ablation.json", "w"), indent=2)
print("wrote", OUT / "orb_pool_ablation.json")
