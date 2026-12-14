#!/usr/bin/env python3
"""Hierarchical (block) bootstrap CIs: MMLU's 57 subjects resampled as ONE block.

Reviewer ask (three independent rounds): RB's dataset-clustered interval treats
57 MMLU subjects as 57 independent clusters, but they share one format and one
dominant model, so the interval is optimistic. The supplement concedes this in
words; this script quantifies it.

Two-level resample:
  level 1  resample the 11 heterogeneous BLOCKS with replacement
           (10 non-MMLU datasets + MMLU-as-one-block)
  level 2  when the MMLU block is drawn, resample its 57 subjects within it
           (so within-block variance is not discarded, only the false
           independence between subjects is)

Everything else -- estimator, lambda grid, gain>1pp cell filter, cost pricing
of the per-task policy at lam*(D*n_d/N), macro averaging, B=2000, seed 42 --
is identical to bootstrap_share_ci.py, so the only difference is the cluster
definition. LRB has no such nesting (10 heterogeneous datasets); it is run
unchanged as a control and must reproduce bootstrap_share_ci.py.
"""
import sys, json, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

B = 2000
LAMS = np.geomspace(1e-3, 50, 40)
OUT = {}

for name, trf, tef, bcef in [
 ('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
         "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
         "router_data/supervised_pca96_seed42.p_te.npz"),
 ('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
         "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
         "router_data/routerbench/supervised_seed42.p_te.npz")]:
    rng = np.random.RandomState(42)
    tr = _load_jsonl(H/trf); te = _load_jsonl(H/tef)
    z = np.load(H/bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array([str(d) for d in ds])
    N, M = C.shape
    strn, _, dtr = _score_tables(tr, models)
    Ctr = np.nan_to_num(strn, nan=0.0); dtr = np.array([str(d) for d in dtr])
    Cq = np.tile(cost, (N, 1)); uds = sorted(set(ds)); D = len(uds)
    n_d = np.array([(ds == d).sum() for d in uds], dtype=float)

    # ---- per-(lambda, dataset) statistics: identical to bootstrap_share_ci.py ----
    s_dj = np.stack([[C[ds == d, j].mean() for j in range(M)] for d in uds])
    r_sd = np.zeros((len(LAMS), D)); rc_d = np.zeros((len(LAMS), D))
    t_sd = np.zeros((len(LAMS), D))
    for li, lam in enumerate(LAMS):
        rp = (P - lam*Cq).argmax(1)
        for k, d in enumerate(uds):
            m = ds == d
            r_sd[li, k] = C[np.where(m)[0], rp[m]].mean()
            rc_d[li, k] = cost[rp[m]].mean()
        for k, d in enumerate(uds):
            mtr = dtr == d
            if mtr.sum() == 0:
                t_sd[li, k] = np.nan; continue
            w = D*n_d[k]/N
            util = [Ctr[mtr, j].mean() - lam*w*cost[j] for j in range(M)]
            t_sd[li, k] = C[ds == d, int(np.argmax(util))].mean()

    def stats(idx, thr=1.0):
        w = n_d[idx]; sh = []; res = []
        for li in range(len(LAMS)):
            ra = 100*r_sd[li, idx].mean()
            rc = (rc_d[li, idx]*w).sum()/w.sum()
            cand = [100*s_dj[idx, j].mean() for j in range(M) if cost[j] <= rc+1e-12]
            if not cand: continue
            bsa = max(cand); gain = ra - bsa
            if gain < thr: continue
            ta = 100*np.nanmean(t_sd[li, idx])
            sh.append((ta-bsa)/gain*100); res.append(ra-ta)
        return (np.median(sh) if sh else np.nan,
                np.median(res) if res else np.nan, len(sh))

    # ---- block structure ----
    # RB's 57 subjects are labelled 'mmlu-<subject>'; LRB's single 'mmlupro' is
    # a different dataset, not a subject family, so match the prefix exactly.
    is_sub = lambda d: d.lower().startswith('mmlu-')
    mmlu = np.array([i for i, d in enumerate(uds) if is_sub(d)], dtype=int)
    other = np.array([i for i, d in enumerate(uds) if not is_sub(d)], dtype=int)
    blocks = [np.array([i]) for i in other]
    if len(mmlu) > 1:
        blocks.append(mmlu)                 # MMLU subjects = ONE block
    nb = len(blocks)

    full_sh, full_res, ncell = stats(np.arange(D))
    bs_sh = []; bs_res = []
    for b in range(B):
        bi = rng.randint(0, nb, nb)         # level 1: resample blocks
        idx = []
        for j in bi:
            blk = blocks[j]
            if len(blk) > 1:                # level 2: within MMLU block
                idx.extend(rng.choice(blk, len(blk), replace=True).tolist())
            else:
                idx.extend(blk.tolist())
        s, r, _ = stats(np.array(idx))
        if not np.isnan(s): bs_sh.append(s); bs_res.append(r)
    bs_sh = np.array(bs_sh); bs_res = np.array(bs_res)
    slo, shi = np.percentile(bs_sh, [2.5, 97.5])
    rlo, rhi = np.percentile(bs_res, [2.5, 97.5])

    print(f"===== {name}: HIERARCHICAL bootstrap "
          f"({nb} blocks from {D} datasets, MMLU={len(mmlu)} as one block, "
          f"B={len(bs_sh)}) =====")
    print(f"  between-task share  : point {full_sh:.0f}%  "
          f"95% CI [{slo:.0f}%, {shi:.0f}%]")
    print(f"  within-task residual: point {full_res:+.2f}pp "
          f"95% CI [{rlo:+.2f}, {rhi:+.2f}]pp")
    print(f"  P(residual < 3pp)   : {np.mean(bs_res < 3)*100:.1f}%   "
          f"cells={ncell}/{len(LAMS)}")
    OUT[name] = dict(n_blocks=int(nb), n_datasets=int(D), n_mmlu=int(len(mmlu)),
                     B=int(len(bs_sh)), share_point=float(full_sh),
                     share_ci=[float(slo), float(shi)],
                     resid_point=float(full_res),
                     resid_ci=[float(rlo), float(rhi)],
                     p_resid_lt_3=float(np.mean(bs_res < 3)))

p = H/'results'/'hierarchical_bootstrap_ci.json'
p.parent.mkdir(exist_ok=True)
p.write_text(json.dumps(OUT, indent=2))
print(f"\nwrote {p}")
