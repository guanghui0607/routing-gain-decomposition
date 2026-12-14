#!/usr/bin/env python3
"""Panel post-review experiment (R2 finding): run the between-/within-task
decomposition and the same-router task-mean ablation on the LLMRouterBench
PERFORMANCE pool (OpenRouterBench-small: 20 lightweight ~7B models, 15
datasets, seed42 30% test) -- the one pool where the length rule LOSES to
best-single (-1.4pp) and published learned routers (EmbedLLM/Model-SAT/
Avengers) clear best-single. If the paper's thesis holds, the routers' edge
here should still be between-task (task-identity recovery), not within-task
re-ranking.

No cost axis on this pool (near-uniform ~7B pricing), so the decomposition
is at lambda=0 in pure accuracy: BS -> TASKPOL -> ROUTER -> ORACLE, plus a
kNN router trained on the shared MiniLM embedding as the strongest
query-side representative (matching the paper's protocol), and its
task-mean projection ablation.
"""
import numpy as np
from pathlib import Path
import sys; sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pareto_macro import _score_tables, _load_jsonl

H = Path(__file__).resolve().parents[1]
base = H / "baselines/OpenRouterBench-small/data/seed42_split0.7"
tr = _load_jsonl(base / "train.jsonl"); te = _load_jsonl(base / "test.jsonl")
models = list(tr[0]['records'].keys()); M = len(models)
Ctr = np.nan_to_num(_score_tables(tr, models)[0], nan=0.0)
Cte = np.nan_to_num(_score_tables(te, models)[0], nan=0.0)
_, _, dtr = _score_tables(tr, models); _, _, dte = _score_tables(te, models)
dtr = np.array(dtr); dte = np.array(dte)
uds = sorted(set(dte)); N = len(te)

def macro(v): return np.mean([v[dte == d].mean() for d in uds]) * 100

# --- embeddings (MiniLM, computed fresh; CPU, ~15k queries) ---
from sentence_transformers import SentenceTransformer
enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
def q(r): return str(r.get('query') or r.get('prompt') or '')
Etr = enc.encode([q(r) for r in tr], batch_size=256, show_progress_bar=False)
Ete = enc.encode([q(r) for r in te], batch_size=256, show_progress_bar=False)

# --- policies ---
# BS: best single by train macro
bs_j = int(np.argmax([np.mean([Ctr[dtr == d, j].mean() for d in sorted(set(dtr))]) for j in range(M)]))
a_bs = macro(Cte[:, bs_j])
# TASKPOL: train-selected per-task best
tk = np.zeros(N, dtype=int)
for d in uds:
    mtr = dtr == d
    if mtr.sum(): tk[dte == d] = int(np.argmax(Ctr[mtr].mean(0)))
a_tp = macro(Cte[np.arange(N), tk])
# ORACLE per-query / per-task-oracle (test-selected)
a_orc = macro(Cte.max(1))
to = np.zeros(N, dtype=int)
for d in uds:
    mte = dte == d
    to[mte] = int(np.argmax(Cte[mte].mean(0)))
a_task_oracle = macro(Cte[np.arange(N), to])

# ROUTER: kNN (k=50) per-model correctness regression on MiniLM (paper protocol)
from sklearn.neighbors import NearestNeighbors
nn = NearestNeighbors(n_neighbors=50).fit(Etr)
_, idx = nn.kneighbors(Ete)
P = Ctr[idx].mean(1)                      # (N, M) predicted per-model correctness
rp = P.argmax(1)
a_rtr = macro(Cte[np.arange(N), rp])

# task-mean projection of the router's own scores (true task)
Pproj = np.zeros_like(P)
for d in uds:
    m = dte == d
    Pproj[m] = P[m].mean(0)
pp = Pproj.argmax(1)
a_proj = macro(Cte[np.arange(N), pp])

gain = a_rtr - a_bs
between = a_tp - a_bs
within = a_rtr - a_tp
print("===== LLMRouterBench PERFORMANCE pool (20x ~7B, 15 datasets, lambda=0) =====")
print(f"models={M}  test N={N}  datasets={len(uds)}")
print(f"BS (train-selected, {models[bs_j]}): {a_bs:.1f}")
print(f"TASKPOL (train per-task)           : {a_tp:.1f}   between-task = {between:+.1f}pp")
print(f"ROUTER  (kNN-50 on MiniLM)         : {a_rtr:.1f}   within-task residual (RTR-TASKPOL) = {within:+.1f}pp")
print(f"  router gain over BS              : {gain:+.1f}pp  -> between-task share = {between/gain*100 if gain else float('nan'):.0f}%")
print(f"TASK-ORACLE (test-selected)        : {a_task_oracle:.1f}")
print(f"ORACLE (per-query)                 : {a_orc:.1f}   oracle within-task room (ORC-TASKORC) = {a_orc-a_task_oracle:+.1f}pp")
print(f"Task-mean ablation: RTR - PROJ-T   : {a_rtr-a_proj:+.2f}pp   (PROJ-T = {a_proj:.1f})")
# dataset-clustered bootstrap on share and residual
rng = np.random.default_rng(42); B = 2000
sh, res = [], []
for _ in range(B):
    sel = [uds[i] for i in rng.integers(0, len(uds), len(uds))]
    ab = np.mean([Cte[dte == d, bs_j].mean() for d in sel]) * 100
    at = np.mean([Cte[dte == d][:, tk[dte == d][0]].mean() if (dte==d).sum() else 0 for d in sel]) * 100
    ar = np.mean([Cte[dte == d][np.arange((dte==d).sum()), rp[dte == d]].mean() for d in sel]) * 100
    g = ar - ab
    if abs(g) > 0.5: sh.append((at - ab) / g * 100)
    res.append(ar - at)
sh, res = np.array(sh), np.array(res)
print(f"bootstrap (dataset-clustered, B=2000): share CI [{np.percentile(sh,2.5):.0f},{np.percentile(sh,97.5):.0f}]%  "
      f"residual {np.median(res):+.1f}pp CI [{np.percentile(res,2.5):+.1f},{np.percentile(res,97.5):+.1f}]")
