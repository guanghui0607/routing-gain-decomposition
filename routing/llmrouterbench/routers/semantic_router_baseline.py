#!/usr/bin/env python3
"""Off-the-shelf industrial router as a two-stage baseline: does
aurelio-labs/semantic-router (query -> route by embedding similarity)
+ a per-route model policy match the learned LLM routers?

Thesis check: our decomposition says the recoverable part of routing is the
coarse query->task/tier decision (task identity 83-92% recoverable), not the
within-task model choice (0-2%). An industrial "semantic routing" layer
implements exactly that coarse decision in production form. If composing it
with a train-selected per-task best model lands inside the learned-router
band, the finding transfers to deployed tooling: the off-the-shelf intent
router already captures the recoverable value.

Setup (canonical ruler): LRB seed-42 split, lambda=0, macro AvgAcc.
  - one Route per LRB dataset; utterances = UTT_PER_ROUTE random train
    queries from that dataset (seed 42)
  - encoder: semantic-router's default HuggingFaceEncoder
    (sentence-transformers/all-MiniLM-L6-v2 -- the paper's embedding class)
  - decision: route(query) -> predicted dataset -> that dataset's
    train-selected best model; unroutable queries (below threshold / None)
    fall back to the global best-single model
Reported next to: best-single, our own two-stage (logistic task classifier
-> per-task best; apx:twostage), and the per-task-oracle TASK policy.

Requires: pip install semantic-router (tested v0.1.12). Run with the env
that has it, e.g. ~/miniconda/bin/python3.
"""
import sys, numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(H))
from pareto_macro import _score_tables, _load_jsonl

UTT_PER_ROUTE = 50
SEED = 42
BASE = H / "baselines/AvengersPro/data/seed42_split0.7"

rng = np.random.RandomState(SEED)
tr = _load_jsonl(BASE / "train.jsonl"); te = _load_jsonl(BASE / "test.jsonl")
z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
models = [str(m) for m in z['models']]; M = len(models)
strs, _, trds = _score_tables(tr, models); tes, tec, teds = _score_tables(te, models)
Ctr = np.nan_to_num(strs, nan=0.0); Cte = np.nan_to_num(tes, nan=0.0)
trds = np.array(trds); teds = np.array(teds)
N = len(te); uds = sorted(set(trds))


def qtext(r):
    q = r.get('query') or r.get('prompt') or r.get('question') or ''
    return str(q)


def macro_from_pick(pick):
    # official ruler: FRACTIONAL scores, macro over datasets (no binarization)
    v = Cte[np.arange(N), pick]
    return np.mean([v[teds == d].mean() for d in sorted(set(teds))]) * 100


# per-task best model (train-selected) + global best single
task_best = {}
for d in uds:
    m = trds == d
    task_best[d] = int(np.argmax([Ctr[m, j].mean() for j in range(M)]))
bs_j = int(np.argmax([np.mean([Ctr[trds == d, j].mean() for d in uds]) for j in range(M)]))

# ---------- semantic-router two-stage ----------
from semantic_router import Route
from semantic_router.routers import SemanticRouter
from semantic_router.encoders import HuggingFaceEncoder

routes = []
for d in uds:
    idx = np.where(trds == d)[0]
    take = rng.choice(idx, size=min(UTT_PER_ROUTE, len(idx)), replace=False)
    utts = [qtext(tr[i])[:2000] for i in take]  # cap length for the encoder
    # score_threshold=0: always route to the nearest route (pure task
    # classifier); the library default (~0.5) abstains on ~70% of queries
    routes.append(Route(name=d, utterances=utts, score_threshold=0.0))

encoder = HuggingFaceEncoder()  # all-MiniLM-L6-v2
sr = SemanticRouter(encoder=encoder, routes=routes, auto_sync="local")

pick = np.zeros(N, dtype=int)
route_hits = 0; correct_route = 0
for i in range(N):
    res = sr(qtext(te[i])[:2000])
    name = getattr(res, 'name', None)
    if name is None:
        pick[i] = bs_j                     # unroutable -> global best single
    else:
        route_hits += 1
        correct_route += int(name == teds[i])
        pick[i] = task_best.get(name, bs_j)

acc_sr = macro_from_pick(pick)

# ---------- references on the same ruler ----------
bs = macro_from_pick(np.full(N, bs_j))
tpol = macro_from_pick(np.array([task_best[d] for d in teds]))
orc = np.mean([Cte.max(1)[teds == d].mean() for d in sorted(set(teds))]) * 100

print(f"LRB seed-42, lambda=0, macro AvgAcc. semantic-router v0.1.x, "
      f"{UTT_PER_ROUTE} utterances/route, MiniLM-L6-v2 encoder\n")
print(f"  routed {route_hits}/{N} ({route_hits/N:.1%}); "
      f"route accuracy on routed = {correct_route/max(route_hits,1):.1%}")
print(f"  best-single                      : {bs:.1f}")
print(f"  semantic-router -> per-task best : {acc_sr:.1f}")
print(f"  true-task policy (TASK)          : {tpol:.1f}")
print(f"  per-query oracle                 : {orc:.1f}")
print(f"\n  (learned-router band on this ruler: 60.6 - 68.6; "
      f"our logistic two-stage: ~66)")
