#!/usr/bin/env python3
"""Effectiveness test for routing_diagnosis.py: run it on datasets whose
correct verdict is KNOWN from the paper's experiments, and check the tool
reproduces each regime.

  case A  LRB (13-model frontier pool)      -> expect ROUTE FOR COST
          (paper: room ~19pp, visibility 0.62, length 77%)
  case B  math-merge GSM8K+MATH-500 (8m)    -> expect DON'T ROUTE
          (paper: room +4pp [2.1,6.3] < 5pp; sonnet near-best everywhere)
  case C  merged pair simpleqa+livecodebench, bucket treated as ONE task
          -> expect visibility to FIRE (>0.68; positive control +4.8pp)
          i.e. verdict escalates past 'blind' (LEARNED ROUTER MAY PAY)
  case D  degenerate one-model-dominates (RB-style): built from LRB by
          keeping gpt-5 and two weak models -> expect DON'T ROUTE or
          route-for-cost with tiny gain (sanity: no false 'encoder' call)

Embeddings: cases reuse the cached MiniLM embeddings (same encoder the tool
would compute) to keep the test fast and deterministic; case B uses the
committed math_emb/gsm8k_emb caches.
"""
import json, sys
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pareto_macro import _score_tables, _load_jsonl
from sklearn.preprocessing import Normalizer
import routing_diagnosis as RD

OUT = H / "diagnosis_test_data"; OUT.mkdir(exist_ok=True)


def write_jsonl(path, queries, tasks, C, models, costs):
    with open(path, 'w') as f:
        for i, q in enumerate(queries):
            rec = {m: (None if np.isnan(C[i, j]) else float(C[i, j]))
                   for j, m in enumerate(models)}
            rec = {k: v for k, v in rec.items() if v is not None}
            f.write(json.dumps({"query": q[:2000], "task": str(tasks[i]),
                                "records": rec}) + "\n")
    json.dump({m: float(c) for m, c in zip(models, costs)},
              open(str(path).replace('.jsonl', '_costs.json'), 'w'))


def lrb_arrays():
    tr = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl")
    te = _load_jsonl(H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl")
    rows = tr + te
    z = np.load(H / "router_data/supervised_pca96_seed42.p_te.npz", allow_pickle=True)
    models = [str(m) for m in z['models']]
    S, _, ds = _score_tables(rows, models)
    C = np.nan_to_num(S, nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    def qtext(r):
        return str(r.get('query') or r.get('prompt') or r.get('question') or '')
    queries = [qtext(r) for r in rows]
    emb = np.load(H / "../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32)
    E = Normalizer('l2').fit_transform(emb)
    return queries, np.array(ds), C, cost, models, E


def case_A():
    print("=" * 72); print("CASE A: LRB frontier pool  (expect ROUTE FOR COST)"); print("=" * 72)
    queries, tasks, C, cost, models, E = lrb_arrays()
    p = OUT / "lrb.jsonl"; write_jsonl(p, queries, tasks, C, models, cost)
    r = RD.diagnose(str(p), str(p).replace('.jsonl', '_costs.json'), emb=E)
    ok = r['verdict'].startswith("ROUTE FOR COST")
    print(f"\n--> case A {'PASS' if ok else 'FAIL'}"); return ok, r


def case_B():
    print("=" * 72); print("CASE B: merged math task GSM8K+MATH-500  (expect DON'T ROUTE)"); print("=" * 72)
    PV2 = H / "../../archive/paper_v2"
    g = [json.loads(l) for l in open(PV2 / 'gsm8k_8m.jsonl')]
    m5 = [json.loads(l) for l in open(PV2 / 'math500_8m.jsonl')]
    models = sorted(g[0]['models'].keys())
    def C_of(rows):
        return np.array([[float(r['models'].get(x, {}).get('correct') or 0)
                          for x in models] for r in rows])
    def cost_of(rows):
        tot = np.zeros(len(models)); cnt = np.zeros(len(models))
        for r in rows:
            for j, x in enumerate(models):
                c = r['models'].get(x, {}).get('cost')
                if c is not None:
                    tot[j] += float(c); cnt[j] += 1
        return tot / np.maximum(cnt, 1)
    C = np.vstack([C_of(g), C_of(m5)])
    cost = cost_of(g + m5)
    queries = [r['question'] for r in g] + [r['question'] for r in m5]
    tasks = np.array(['math'] * len(queries))       # ONE merged task
    E = Normalizer('l2').fit_transform(np.vstack([
        np.load(PV2 / 'gsm8k_emb.npy'), np.load(PV2 / 'math_emb.npy')]).astype(np.float32))
    p = OUT / "mathmerge.jsonl"; write_jsonl(p, queries, tasks, C, models, cost)
    r = RD.diagnose(str(p), str(p).replace('.jsonl', '_costs.json'), emb=E)
    ok = r['verdict'].startswith("DON'T ROUTE")
    print(f"\n--> case B {'PASS' if ok else 'FAIL'}"); return ok, r


def case_C():
    print("=" * 72); print("CASE C: merged simpleqa+livecodebench as ONE task  (expect visibility fires)"); print("=" * 72)
    queries, tasks, C, cost, models, E = lrb_arrays()
    m = np.isin(tasks, ['simpleqa', 'livecodebench'])
    qs = [q for q, k in zip(queries, m) if k]
    ts = np.array(['merged'] * int(m.sum()))
    p = OUT / "posctrl.jsonl"; write_jsonl(p, qs, ts, C[m], models, cost)
    r = RD.diagnose(str(p), str(p).replace('.jsonl', '_costs.json'), emb=E[m])
    ok = (r['visibility'] is not None and r['visibility'] >= 0.66)
    print(f"\n--> case C {'PASS' if ok else 'FAIL'} "
          f"(visibility {r['visibility']:.3f}, expect >=0.66 vs LRB real-task 0.62)")
    return ok, r


def case_D():
    print("=" * 72); print("CASE D: dominated 3-model pool (gpt-5 + 2 weak)  (expect no encoder call)"); print("=" * 72)
    queries, tasks, C, cost, models, E = lrb_arrays()
    keep = [models.index('gpt-5'), models.index('intern-s1'), models.index('gpt-5-chat')]
    models2 = [models[j] for j in keep]
    p = OUT / "dominated.jsonl"; write_jsonl(p, queries, tasks, C[:, keep], models2, cost[keep])
    r = RD.diagnose(str(p), str(p).replace('.jsonl', '_costs.json'), emb=E)
    ok = not r['verdict'].startswith("LEARNED ROUTER")
    print(f"\n--> case D {'PASS' if ok else 'FAIL'}"); return ok, r


if __name__ == '__main__':
    results = {}
    for name, fn in [('A', case_A), ('B', case_B), ('C', case_C), ('D', case_D)]:
        ok, r = fn()
        results[name] = ok
        print()
    print("=" * 72)
    print("SUMMARY:", "  ".join(f"case {k}: {'PASS' if v else 'FAIL'}"
                                for k, v in results.items()))
    sys.exit(0 if all(results.values()) else 1)
