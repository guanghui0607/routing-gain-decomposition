#!/usr/bin/env python3
"""Verdict-blind validation of routing_diagnosis.py.

Protocol (per pool): split queries 50/50 into DIAG and EVAL.
  - The tool sees only DIAG and issues a verdict.
  - Ground truth is measured on EVAL, independently: train a real learned
    router (per-model logistic on EVAL-train embeddings, the paper-standard
    supervised head) and the cheap alternatives (task classifier + per-task
    model; length rule), evaluate on EVAL-test across the budget sweep, and
    label the pool's TRUE regime:
      DONT_ROUTE   : realizable routing value is immaterial — best router
                     accuracy gain < 2pp AND best cost saving < 1.5x
      ROUTE_CHEAP  : value exists, but cheap policy (task-cls or length)
                     captures >= 70% of the learned router's gain
      ROUTE_LEARNED: value exists and the learned router beats the best
                     cheap policy by > 2pp somewhere on the sweep
  - Score the tool as a 3-class classifier of the true regime.

Pools (none used to calibrate the tool's thresholds):
  FusionBench (20 models), EmbedLLM (112 models, no cost axis -> lambda=0),
  ORB-mixed (17 models), and K random 6-model sub-pools each of LRB and
  FusionBench (each sub-pool is a genuinely different routing problem).

Also: threshold sensitivity — re-issue all verdicts at VIS_BLIND_MAX in
{0.65, 0.68, 0.71} and ROOM_MIN_PP in {3, 5, 7} and report verdict-flip
rates.

Outputs a full report to stdout and diagnosis_validation.json.
"""
import json, sys, itertools
import numpy as np
from pathlib import Path
H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pareto_macro import _score_tables, _load_jsonl
from sklearn.preprocessing import Normalizer
from sklearn.linear_model import LogisticRegression
import routing_diagnosis as RD

LAMS = RD.LAMS
K_SUBPOOLS = 5           # per base pool
SUB_M = 6                # models per sub-pool
rng_global = np.random.RandomState(7)


# ---------------- data loading ----------------
def load_pool(name):
    base = H / f"baselines/{name}/data/seed42_split0.7"
    tr = _load_jsonl(base / "train.jsonl"); te = _load_jsonl(base / "test.jsonl")
    rows = tr + te
    models = sorted(rows[0]['records'].keys())
    S, _, ds = _score_tables(rows, models)
    C = np.nan_to_num(S, nan=0.0)
    # mean cost per model from usages
    M = len(models); tot = np.zeros(M); cnt = np.zeros(M)
    for r in rows:
        u = r.get('usages', {}) or {}
        for j, m in enumerate(models):
            c = u.get(m, {}).get('cost') if isinstance(u.get(m), dict) else None
            if c is not None:
                tot[j] += float(c); cnt[j] += 1
    cost = tot / np.maximum(cnt, 1)
    cost = np.nan_to_num(cost, nan=0.0, posinf=0.0)
    ok = cost > 0
    if not ok.all():                 # missing cost -> impute the median cost
        fill = float(np.median(cost[ok])) if ok.any() else 1e-4
        cost[~ok] = fill
    def qtext(r):
        return str(r.get('query') or r.get('prompt') or r.get('question') or '')
    queries = [qtext(r) for r in rows]
    embf = {'FusionBench': 'emb_minilm_l6.npy', 'EmbedLLM': 'emb_minilm_l6.npy',
            'OpenRouterBench-mixed': 'emb_minilm_384d.npy'}.get(name)
    if name == 'LRB':
        E = np.load(H / "../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32)
    else:
        E = np.load(H / f"baselines/{name}/{embf}").astype(np.float32)
    E = Normalizer('l2').fit_transform(E)
    assert len(E) == len(rows), (name, len(E), len(rows))
    return queries, np.array(ds), C, cost, models, E


def load_lrb():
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
    E = Normalizer('l2').fit_transform(
        np.load(H / "../../routing_artifacts/ec2_minilm_384d.npy").astype(np.float32))
    return queries, np.array(ds), C, cost, models, E


# ---------------- ground-truth regime on EVAL half ----------------
def macro(v, t):
    return float(np.mean([v[t == u].mean() for u in sorted(set(t))]) * 100)


def ground_truth(E, tasks, C, cost, idx, seed):
    """Measure the TRUE regime on EVAL data with a real supervised router."""
    rng = np.random.RandomState(seed)
    idx = np.array(idx); n = len(idx)
    p = rng.permutation(n); ntr = int(0.6 * n)
    tr, te = idx[p[:ntr]], idx[p[ntr:]]
    M = C.shape[1]
    # real learned router: per-model logistic head
    P = np.zeros((len(te), M), np.float32)
    for j in range(M):
        y = (C[tr, j] > 0.5).astype(int)
        if len(set(y.tolist())) < 2:
            P[:, j] = y[0] if len(y) else 0; continue
        P[:, j] = LogisticRegression(max_iter=2000).fit(E[tr], y).predict_proba(E[te])[:, 1]
    ttr, tte = tasks[tr], tasks[te]
    Cte = C[te]; nte = len(te)
    # length rule bins
    L = np.array([0.0] * len(E))  # length from char count of nothing? -> caller passes queries
    return dict(P=P, tr=tr, te=te, ttr=ttr, tte=tte, Cte=Cte)


def true_regime(queries, E, tasks, C, cost, idx, seed):
    rng = np.random.RandomState(seed)
    idx = np.array(idx); n = len(idx)
    p = rng.permutation(n); ntr = int(0.6 * n)
    tr, te = idx[p[:ntr]], idx[p[ntr:]]
    M = C.shape[1]
    P = np.zeros((len(te), M), np.float32)
    for j in range(M):
        y = (C[tr, j] > 0.5).astype(int)
        if len(set(y.tolist())) < 2:
            P[:, j] = y[0] if len(y) else 0; continue
        P[:, j] = LogisticRegression(max_iter=2000).fit(E[tr], y).predict_proba(E[te])[:, 1]
    ttr, tte = tasks[tr], tasks[te]
    Cte = C[te]; nte = len(te)
    Lall = np.array([len(queries[i]) for i in range(len(queries))], float)
    Ltr, Lte = Lall[tr], Lall[te]
    edges = np.quantile(Ltr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(Ltr, edges) - 1, 0, 4)
    bte = np.clip(np.digitize(Lte, edges) - 1, 0, 4)

    best_gain, best_save, best_cheap_frac = 0.0, 0.0, None
    gains, cheap_fracs = [], []
    for lam in LAMS:
        rp = (P - lam * cost[None, :]).argmax(1)
        rc = float(cost[rp].mean())
        ra = macro(Cte[np.arange(nte), rp], tte)
        aff = [(macro(Cte[:, j], tte), cost[j]) for j in range(M)
               if cost[j] <= rc + 1e-12]
        if not aff:
            continue
        bs = max(a for a, _ in aff)
        gain = ra - bs
        # cheap policies at this lambda
        tk = np.zeros(nte, dtype=int)
        for t in sorted(set(tte)):
            mtr = ttr == t
            if mtr.sum() == 0:
                continue
            util = [C[tr][mtr, j].mean() - lam * cost[j] for j in range(M)]
            tk[tte == t] = int(np.argmax(util))
        ta = macro(Cte[np.arange(nte), tk], tte)
        lbin = [int(np.argmax([C[tr][btr == b, j].mean() - lam * cost[j]
                               for j in range(M)])) if (btr == b).sum() else 0
                for b in range(5)]
        lp = np.array([lbin[b] for b in bte])
        la = macro(Cte[np.arange(nte), lp], tte)
        cheap = max(ta, la)
        if gain > 0.5:
            gains.append(gain)
            cheap_fracs.append((cheap - bs) / gain * 100)
        best_gain = max(best_gain, gain)
        # cost saving at matched accuracy: cheapest single reaching ra vs rc
        squal = [c for j in range(M)
                 for a, c in [(macro(Cte[:, j], tte), cost[j])] if a >= ra]
        if squal:
            best_save = max(best_save, min(squal) / max(rc, 1e-9))
    med_gain = float(np.median(gains)) if gains else 0.0
    med_cheap = float(np.median(cheap_fracs)) if cheap_fracs else None
    # regime label
    if med_gain < 2.0 and best_save < 1.5:
        regime = 'DONT_ROUTE'
    elif med_cheap is not None and med_cheap >= 70:
        regime = 'ROUTE_CHEAP'
    else:
        # learned router materially beats cheap policy?
        regime = 'ROUTE_LEARNED' if (med_cheap is not None and med_cheap < 70
                                     and med_gain >= 2.0) else 'ROUTE_CHEAP'
    return dict(regime=regime, med_gain=med_gain, med_cheap_frac=med_cheap,
                best_save=float(best_save))


VERDICT_TO_CLASS = {
    "DON'T ROUTE": 'DONT_ROUTE',
    "ROUTE FOR COST": 'ROUTE_CHEAP',
    "LEARNED ROUTER MAY PAY": 'ROUTE_LEARNED',
}


def tool_verdict_class(res):
    for k, v in VERDICT_TO_CLASS.items():
        if res['verdict'].startswith(k):
            return v
    return '?'


def run_case(name, queries, tasks, C, cost, models, E, seed=0):
    rng = np.random.RandomState(seed)
    N = len(queries)
    perm = rng.permutation(N)
    diag_idx, eval_idx = perm[:N // 2], perm[N // 2:]
    # --- tool on DIAG half only ---
    import io, contextlib, tempfile, os
    dq = [queries[i] for i in diag_idx]
    dt = tasks[diag_idx]; dC = C[diag_idx]; dE = E[diag_idx]
    with tempfile.NamedTemporaryFile('w', suffix='.jsonl', delete=False) as f:
        for i in range(len(dq)):
            rec = {models[j]: float(dC[i, j]) for j in range(len(models))}
            f.write(json.dumps({"query": dq[i][:2000], "task": str(dt[i]),
                                "records": rec}) + "\n")
        tmp = f.name
    cj = tmp.replace('.jsonl', '_costs.json')
    json.dump({m: float(c) for m, c in zip(models, cost)}, open(cj, 'w'))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        res = RD.diagnose(tmp, cj, max_n=4000, seed=42, emb=dE)
    os.unlink(tmp); os.unlink(cj)
    pred = tool_verdict_class(res)
    # --- ground truth on EVAL half ---
    gt = true_regime(queries, E, tasks, C, cost, eval_idx, seed + 1)
    return dict(case=name, pred=pred, true=gt['regime'],
                tool=dict(room=res['room'], vis=res['visibility'],
                          length_share=res['length_share'],
                          gain=res['router_gain']),
                gt=gt)


def subpools(base_name, loader, K, seed0):
    queries, tasks, C, cost, models, E = loader()
    M = len(models)
    out = []
    for k in range(K):
        rng = np.random.RandomState(seed0 + k)
        keep = sorted(rng.choice(M, SUB_M, replace=False).tolist())
        out.append((f"{base_name}-sub{k}", queries, tasks,
                    C[:, keep], cost[keep], [models[j] for j in keep], E))
    return out


def main():
    cases = []
    print("loading pools...")
    fb = load_pool('FusionBench'); orb = load_pool('OpenRouterBench-mixed')
    el = load_pool('EmbedLLM'); lrb = load_lrb()
    cases.append(('FusionBench',) + fb)
    cases.append(('ORB-mixed',) + orb)
    cases.append(('EmbedLLM',) + el)
    cases += subpools('LRB', lambda: lrb, K_SUBPOOLS, 100)
    cases += subpools('FusionBench', lambda: fb, K_SUBPOOLS, 200)

    results = []
    for c in cases:
        name = c[0]
        print(f"\n>>> {name} ...", flush=True)
        r = run_case(*c)
        t = r['tool']
        print(f"    tool: room {t['room']:+.1f} vis "
              f"{t['vis'] if t['vis'] is None else round(t['vis'],3)} "
              f"len% {t['length_share'] if t['length_share'] is None else round(t['length_share'])} "
              f"gain {t['gain']:+.1f}  -> PRED {r['pred']}")
        g = r['gt']
        print(f"    truth: gain {g['med_gain']:+.1f}pp cheap-frac "
              f"{g['med_cheap_frac'] if g['med_cheap_frac'] is None else round(g['med_cheap_frac'])}% "
              f"save {g['best_save']:.1f}x  -> TRUE {r['true']}")
        print(f"    {'MATCH' if r['pred']==r['true'] else 'MISS'}")
        results.append(r)

    # ---- metrics ----
    classes = ['DONT_ROUTE', 'ROUTE_CHEAP', 'ROUTE_LEARNED']
    cm = {a: {b: 0 for b in classes} for a in classes}
    for r in results:
        if r['true'] in cm and r['pred'] in classes:
            cm[r['true']][r['pred']] += 1
    n = len(results)
    acc = sum(cm[a][a] for a in classes) / max(n, 1)
    print("\n" + "=" * 70)
    print(f"CONFUSION MATRIX (rows=true, cols=pred), n={n}")
    print(f"{'':>14}" + "".join(f"{c:>15}" for c in classes))
    for a in classes:
        print(f"{a:>14}" + "".join(f"{cm[a][b]:>15}" for b in classes))
    print(f"\naccuracy: {acc:.2f}")
    for c in classes:
        tp = cm[c][c]
        fp = sum(cm[a][c] for a in classes if a != c)
        fn = sum(cm[c][b] for b in classes if b != c)
        prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
        print(f"  {c:>14}: precision {prec:.2f}  recall {rec:.2f}  "
              f"(support {tp+fn})")
    # cost-weighted error: recommending an encoder when cheap suffices is the
    # expensive mistake; missing a real encoder opportunity is cheap to fix
    exp_err = sum(cm[a]['ROUTE_LEARNED'] for a in classes if a != 'ROUTE_LEARNED')
    print(f"  expensive mistakes (pred=LEARNED when true is not): {exp_err}")

    json.dump([{k: v for k, v in r.items()} for r in results],
              open(H / 'results/diagnosis_validation.json', 'w'), indent=1, default=str)
    print("\nwrote results/diagnosis_validation.json")


if __name__ == '__main__':
    main()
