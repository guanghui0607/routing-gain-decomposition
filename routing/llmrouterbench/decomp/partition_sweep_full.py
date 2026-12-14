#!/usr/bin/env python3
"""App V rebuild (reviewer W-repro): regenerate the FIVE-partition sweep from
committed code, replacing the unpreserved original. Partitions of the same
LRB frontier (and RB): dataset labels (default), coarse 4-way domain map,
length quintiles, dataset x length-quintile product, and K-means clusters on
the MiniLM embedding with K = dataset count. For each partition: between-task
share (median over budgets with gain>1pp) and within-task residual.

Extends the committed partition_robustness.py (3 partitions) to the full 5,
with the same train-selected, no-test-peek protocol.
"""
import numpy as np, re
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pareto_macro import _score_tables, _load_jsonl

H = Path(__file__).resolve().parents[1]

DOMAIN = {  # coarse map, mirrors partition_robustness.py
 'aime':'math','math':'math','gsm8k':'math','gpqa':'knowledge','mmlu':'knowledge',
 'mmlu_pro':'knowledge','arc':'knowledge','simpleqa':'knowledge','humaneval':'code',
 'mbpp':'code','livecodebench':'code','bbh':'logic','knights':'logic','zebra':'logic',
 'ifeval':'chat','arena':'chat','alpaca':'chat','winogrande':'logic','hellaswag':'knowledge',
}
def to_domain(d):
    dl = d.lower()
    for k, v in DOMAIN.items():
        if k in dl: return v
    return 'other'

def run(name, trf, tef, bcef):
    tr = _load_jsonl(H / trf); te = _load_jsonl(H / tef)
    z = np.load(H / bcef, allow_pickle=True); models = [str(m) for m in z['models']]
    C = np.nan_to_num(z['te_score'], nan=0.0); P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds); N, M = C.shape
    str_, _, dtr = _score_tables(tr, models); Ctr = np.nan_to_num(str_, nan=0.0); dtr = np.array(dtr)
    Cq = np.tile(cost, (N, 1))
    def q(r): return str(r.get('query') or r.get('prompt') or '')
    Ltr = np.array([len(q(r)) for r in tr]); Lte = np.array([len(q(r)) for r in te])
    edges = np.quantile(Ltr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(Ltr, edges) - 1, 0, 4).astype(str)
    bte = np.clip(np.digitize(Lte, edges) - 1, 0, 4).astype(str)

    parts = {
        'dataset (default)': (dtr, ds),
        'coarse 5-domain':   (np.array([to_domain(d) for d in dtr]), np.array([to_domain(d) for d in ds])),
        'length quintiles':  (btr, bte),
        'dataset x length':  (np.char.add(dtr, btr), np.char.add(ds, bte)),
    }
    # K-means on MiniLM embedding, K = dataset count
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import KMeans
        enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        Etr = enc.encode([q(r) for r in tr], batch_size=256, show_progress_bar=False)
        Ete = enc.encode([q(r) for r in te], batch_size=256, show_progress_bar=False)
        K = len(set(ds))
        km = KMeans(K, n_init=5, random_state=42).fit(Etr)
        parts['K-means (K=%d)' % K] = (km.labels_.astype(str), km.predict(Ete).astype(str))
    except Exception as e:
        print('  [kmeans skipped]', e)

    print(f"\n===== {name}: five-partition sweep (train-selected, median over gain>1pp budgets) =====")
    for pname, (ptr, pte) in parts.items():
        uds = sorted(set(pte))
        def macro(v): return np.mean([v[pte == d].mean() for d in uds]) * 100
        rows = []
        for lam in np.geomspace(1e-3, 50, 40):
            rp = (P - lam * Cq).argmax(1); rc = Cq[np.arange(N), rp].mean()
            cand = [macro(C[:, j]) for j in range(M) if cost[j] <= rc + 1e-12]
            if not cand: continue
            bsa = max(cand); ra = macro(C[np.arange(N), rp]); gain = ra - bsa
            if gain < 1.0: continue
            # 2026-07 audit (reviewer round 3): per-cell cost priced at
            # lam*(#cells * n_p/N), matching cost_aware_decomp.py's objective.
            tk = np.zeros(N, dtype=int)
            for d in uds:
                mtr = ptr == d; mte = pte == d
                if mtr.sum():
                    w = len(uds) * mte.sum() / N
                    tk[mte] = int(np.argmax([Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]))
            ta = macro(C[np.arange(N), tk])
            rows.append(((ta - bsa) / gain * 100, ra - ta))
        rows = np.array(rows)
        if not len(rows): print(f"  {pname:22s}: (no non-trivial budgets)"); continue
        print(f"  {pname:22s} #tasks={len(uds):3d}: between-share median {np.median(rows[:,0]):.0f}%  residual median {np.median(rows[:,1]):+.1f}pp")

run('LRB', "baselines/AvengersPro/data/seed42_split0.7/train.jsonl",
          "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
          "router_data/supervised_pca96_seed42.p_te.npz")
run('RB',  "baselines/RouterBench/data/seed42_split0.7/train.jsonl",
          "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
          "router_data/routerbench/supervised_seed42.p_te.npz")
