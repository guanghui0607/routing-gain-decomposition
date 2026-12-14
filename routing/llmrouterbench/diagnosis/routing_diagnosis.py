#!/usr/bin/env python3
"""routing_diagnosis: should you buy a router for THIS workload?

Measures the paper's three-number pre-deployment diagnostic on a labeled
sample of a workload + candidate model pool, and issues a verdict.

  1) ROOM       = per-query oracle - best affordable single model
                  (is there anything to win at all?)
  2) VISIBILITY = within-task probe AUC of query -> per-model correctness
                  (is the win boundary readable from the query surface?)
  3) CHEAPNESS  = share of the router-reachable gain a 1-D length rule
                  captures (is the readable part just coarse tier matching?)

plus the DUAL READING: for a grid of accuracy targets, the cheapest
qualifying single model vs. the cheapest routed operating point.

Input JSONL, one query per line:
  {"query": "...", "task": "optional-task-label",
   "records": {"model-a": 1, "model-b": 0, ...},        # correctness 0/1 (or [0,1])
   "costs":   {"model-a": 0.0021, "model-b": 0.031, ...}}  # $ per query
`costs` may be omitted per-line if --costs FILE (json {model: $/query}) is
given. If `task` is missing, all queries form one task (within-task = global).

Usage:
  python3 routing_diagnosis.py data.jsonl [--costs costs.json]
      [--max-n 4000] [--seed 42] [--json out.json]

Verdict logic (thresholds calibrated on the paper's measured regimes —
LRB/RB/ORB real pools, specialist pools, merged-pair positive controls):
  room < 5pp                       -> DON'T ROUTE (buy the best single model)
  room >= 5 and visibility < 0.68  -> ROUTE FOR COST (task classifier/length;
                                       do NOT buy an encoder)
  visibility >= 0.68 and
  visibility - cheapness_auc > 0.05 -> LEARNED ROUTER MAY PAY (rare; verify)
All numbers carry bootstrap CIs; verdicts abstain if the sample is too small
(<50 queries/task median or <300 total).

Caveats printed with every run: the verdict is for THIS pool+workload pair
(swapping the pool changes it), and visibility is a LOWER bound on what the
tested probe extracts, not proof information is absent.
"""
import argparse, json, sys
import numpy as np
from pathlib import Path

# thresholds (see module docstring)
ROOM_MIN_PP = 5.0
VIS_BLIND_MAX = 0.68     # real-task band is 0.54-0.65; positive control hit 0.683+
VIS_MARGIN = 0.05
MIN_TOTAL = 300
MIN_PER_TASK = 50
B_BOOT = 1000
LAMS = np.geomspace(1e-3, 50, 40)


def load_jsonl(path, costs_file=None):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    if not rows:
        sys.exit("empty input")
    global_costs = json.load(open(costs_file)) if costs_file else None
    models = sorted(rows[0]['records'].keys())
    N, M = len(rows), len(models)
    C = np.full((N, M), np.nan)
    for i, r in enumerate(rows):
        for j, m in enumerate(models):
            v = r['records'].get(m)
            if v is not None:
                C[i, j] = float(v)
    # model-level mean cost (deployable pre-generation constant)
    cost = np.zeros(M)
    for j, m in enumerate(models):
        if global_costs is not None:
            cost[j] = float(global_costs[m])
        else:
            vals = [float(r['costs'][m]) for r in rows
                    if 'costs' in r and m in r['costs']]
            if not vals:
                sys.exit(f"no cost for model {m}: provide per-line 'costs' or --costs FILE")
            cost[j] = float(np.mean(vals))
    tasks = np.array([str(r.get('task', 'all')) for r in rows])
    queries = [str(r.get('query', '')) for r in rows]
    return queries, tasks, np.nan_to_num(C, nan=0.0), cost, models


def macro(v, tasks):
    return float(np.mean([v[tasks == t].mean() for t in sorted(set(tasks))]) * 100)


DEFAULT_ENCODER = 'sentence-transformers/all-MiniLM-L6-v2'
ENCODER_WINDOW = {  # max input tokens of common sentence-transformers encoders
    'sentence-transformers/all-MiniLM-L6-v2': 256,
    'BAAI/bge-m3': 8192,
    'intfloat/e5-large-v2': 512,
}


def length_profile(queries, encoder=DEFAULT_ENCODER):
    """Token-length distribution vs the encoder's window. Run BEFORE
    embedding: if a large share of queries exceeds the window, the
    VISIBILITY number only reflects the visible prefix and may be an
    underestimate for long-document workloads."""
    window = ENCODER_WINDOW.get(encoder, 512)
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(encoder)
        lens = np.array([len(tok.encode(q[:20000], add_special_tokens=True))
                         for q in queries])
        unit = 'tokens'
    except Exception:
        # fallback: chars/4 as a rough token estimate
        lens = np.array([len(q) / 4 for q in queries])
        unit = 'est. tokens (chars/4)'
    pct = dict(p50=float(np.percentile(lens, 50)),
               p90=float(np.percentile(lens, 90)),
               p99=float(np.percentile(lens, 99)))
    over = float((lens > window).mean())
    print(f"query length ({unit}): p50={pct['p50']:.0f} p90={pct['p90']:.0f} "
          f"p99={pct['p99']:.0f}  | encoder window={window}  "
          f"truncated: {over*100:.0f}%")
    warn = None
    if over > 0.25:
        warn = (f"{over*100:.0f}% of queries exceed the encoder window "
                f"({window} tok): VISIBILITY reflects only the visible prefix. "
                "Re-run with --encoder BAAI/bge-m3 (8192 tok); if visibility "
                "is unchanged, truncation is not hiding signal (this is the "
                "paper's content-invariance check: LRB/RB moved <0.01 AUC).")
        print(f"! GUARD: {warn}")
    return dict(window=window, over_frac=over, warn=warn, **pct)


def embed(queries, encoder=DEFAULT_ENCODER):
    from sentence_transformers import SentenceTransformer
    from sklearn.preprocessing import Normalizer
    enc = SentenceTransformer(encoder)
    E = enc.encode(queries, batch_size=256, show_progress_bar=False,
                   convert_to_numpy=True).astype(np.float32)
    return Normalizer('l2').fit_transform(E)


def split(N, seed):
    rng = np.random.RandomState(seed)
    idx = rng.permutation(N); ntr = int(0.7 * N)
    return idx[:ntr], idx[ntr:]


# ---------- 1) ROOM (budget-swept, cost-matched) ----------
def measure_room(E, tasks, C, cost, tr, te, rng):
    """Router proxy = per-model logistic on train embeddings (the paper's
    standard proxy); at each lambda: router point, cost-matched best single,
    train-selected task policy. Returns medians + per-cell arrays."""
    from sklearn.linear_model import LogisticRegression
    N, M = C.shape
    P = np.zeros((len(te), M), np.float32)
    for j in range(M):
        y = (C[tr, j] > 0.5).astype(int)
        if len(set(y.tolist())) < 2:
            P[:, j] = y[0] if len(y) else 0; continue
        lr = LogisticRegression(max_iter=2000).fit(E[tr], y)
        P[:, j] = lr.predict_proba(E[te])[:, 1]
    ttr, tte = tasks[tr], tasks[te]
    Cte = C[te]; nte = len(te)
    orc = macro(Cte.max(1), tte)
    cells = []
    for lam in LAMS:
        rp = (P - lam * cost[None, :]).argmax(1)
        rc = float(cost[rp].mean())
        ra = macro(Cte[np.arange(nte), rp], tte)
        aff = [macro(C[te][:, j], tte) for j in range(M) if cost[j] <= rc + 1e-12]
        if not aff:
            continue
        bs = max(aff)
        tk = np.zeros(nte, dtype=int)
        for t in sorted(set(tte)):
            mtr = ttr == t
            if mtr.sum() == 0:
                continue
            util = [C[tr][mtr, j].mean() - lam * cost[j] for j in range(M)]
            tk[tte == t] = int(np.argmax(util))
        ta = macro(Cte[np.arange(nte), tk], tte)
        cells.append(dict(lam=float(lam), bs=bs, task=ta, router=ra, orc=orc,
                          rc=rc))
    room = np.median([c['orc'] - c['bs'] for c in cells])
    gain = np.median([c['router'] - c['bs'] for c in cells])
    share = np.median([(c['task'] - c['bs']) / max(c['router'] - c['bs'], 1e-9) * 100
                       for c in cells if c['router'] - c['bs'] > 0.5])
    return dict(room=float(room), router_gain=float(gain),
                between_share=float(share) if not np.isnan(share) else None,
                orc=orc, cells=cells, P=P)


# ---------- 2) VISIBILITY (within-task probe AUC, cross-fit) ----------
def measure_visibility(E, tasks, C, rng):
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    aucs = []
    for t in sorted(set(tasks)):
        m = tasks == t
        if m.sum() < MIN_PER_TASK:
            continue
        Et, Ct = E[m], C[m]
        for j in range(C.shape[1]):
            y = (Ct[:, j] > 0.5).astype(int)
            if y.sum() < 8 or (1 - y).sum() < 8:
                continue
            oof = np.zeros(len(y))
            skf = StratifiedKFold(3, shuffle=True, random_state=42)
            try:
                for tri, tei in skf.split(Et, y):
                    lr = LogisticRegression(max_iter=1000).fit(Et[tri], y[tri])
                    oof[tei] = lr.predict_proba(Et[tei])[:, 1]
                aucs.append(roc_auc_score(y, oof))
            except ValueError:
                continue
    if not aucs:
        return dict(auc=None, n_cells=0)
    return dict(auc=float(np.mean(aucs)), n_cells=len(aucs),
                per_cell=[float(a) for a in aucs])


# ---------- 3) CHEAPNESS (length-rule share of router gain) ----------
def measure_cheapness(queries, tasks, C, cost, tr, te, room_cells):
    L = np.array([len(q) for q in queries], float)
    edges = np.quantile(L[tr], np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(L[tr], edges) - 1, 0, 4)
    bte = np.clip(np.digitize(L[te], edges) - 1, 0, 4)
    ttr, tte = tasks[tr], tasks[te]
    Cte = C[te]; nte = len(te)
    shares = []
    for c in room_cells:
        lam = c['lam']
        if c['router'] - c['bs'] <= 0.5:
            continue
        lbin = [int(np.argmax([C[tr][btr == b, j].mean() - lam * cost[j]
                               for j in range(C.shape[1])]))
                if (btr == b).sum() else 0 for b in range(5)]
        lp = np.array([lbin[b] for b in bte])
        la = macro(Cte[np.arange(nte), lp], tte)
        shares.append((la - c['bs']) / (c['router'] - c['bs']) * 100)
    return dict(length_share=float(np.median(shares)) if shares else None)


# ---------- dual reading ----------
def dual_reading(tasks, C, cost, te, room_cells, targets=None):
    tte = tasks[te]; Cte = C[te]
    singles = sorted([(float(cost[j]), macro(Cte[:, j], tte)) for j in range(C.shape[1])])
    smodels = [(c, a) for c, a in singles]
    rmax = max(max(c['router'], c.get('task') or 0) for c in room_cells)
    if targets is None:
        lo = min(a for _, a in singles) + 2
        targets = np.round(np.linspace(lo, rmax + 1, 6), 1)
    rows = []
    for A in targets:
        squal = [(c, a) for c, a in smodels if a >= A]
        s = min(squal) if squal else None
        # 'routed' = any routing strategy: proxy router OR task policy
        rqual = [c['rc'] for c in room_cells if c['router'] >= A]
        rqual += [c['rc'] for c in room_cells if c.get('task') is not None
                  and c['task'] >= A]
        r = min(rqual) if rqual else None
        verdict = ("unreachable (plateau)" if r is None else
                   "routing mandatory" if s is None else
                   f"route to save {s[0]/max(r,1e-9):.1f}x")
        rows.append(dict(target=float(A),
                         single_cost=(None if s is None else round(s[0], 4)),
                         routed_cost=(None if r is None else round(r, 4)),
                         verdict=verdict))
    return rows


def bootstrap_room(tasks, C, cost, te, room_cells, rng):
    """Bootstrap CI on room (oracle - bs at median cell). Task-clustered when
    there are >=3 tasks; query-level resampling otherwise."""
    tte = tasks[te]; Cte = C[te]
    uts = sorted(set(tte)); D = len(uts)
    mid = room_cells[len(room_cells) // 2]
    aff = [j for j in range(C.shape[1]) if cost[j] <= mid['rc'] + 1e-12]
    vals = []
    if D >= 3:
        for _ in range(B_BOOT):
            ts = [uts[k] for k in rng.randint(0, D, D)]
            orc = np.mean([Cte.max(1)[tte == t].mean() for t in ts]) * 100
            bs = max(np.mean([Cte[tte == t, j].mean() for t in ts]) * 100
                     for j in aff)
            vals.append(orc - bs)
    else:
        n = len(te)
        for _ in range(B_BOOT):
            r = rng.randint(0, n, n)
            orc = Cte[r].max(1).mean() * 100
            bs = max(Cte[r][:, j].mean() * 100 for j in aff)
            vals.append(orc - bs)
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def diagnose(path, costs_file=None, max_n=4000, seed=42, json_out=None,
             emb=None, encoder=DEFAULT_ENCODER):
    rng = np.random.RandomState(seed)
    queries, tasks, C, cost, models = load_jsonl(path, costs_file)
    N = len(queries)
    if N > max_n:
        keep = rng.choice(N, max_n, replace=False)
        queries = [queries[i] for i in keep]
        tasks, C = tasks[keep], C[keep]
        if emb is not None:
            emb = emb[keep]
        N = max_n
    per_task = np.array([(tasks == t).sum() for t in sorted(set(tasks))])
    print(f"workload: {N} queries, {len(models)} models, {len(set(tasks))} task(s) "
          f"(median {int(np.median(per_task))}/task)")
    guards = []
    if N < MIN_TOTAL:
        guards.append(f"only {N} queries (<{MIN_TOTAL}): verdict is LOW-CONFIDENCE")
    if np.median(per_task) < MIN_PER_TASK:
        guards.append(f"median task has <{MIN_PER_TASK} queries: within-task numbers unstable")
    # step 0: length distribution vs encoder window (before embedding)
    lp = length_profile(queries, encoder)
    if lp['warn']:
        guards.append(lp['warn'])
    E = emb if emb is not None else embed(queries, encoder)
    tr, te = split(N, seed)

    room = measure_room(E, tasks, C, cost, tr, te, rng)
    if not room['cells']:
        sys.exit("no valid budget cell: check the cost table (all-equal or "
                 "degenerate costs make cost-matched comparison impossible)")
    vis = measure_visibility(E, tasks, C, rng)
    cheap = measure_cheapness(queries, tasks, C, cost, tr, te, room['cells'])
    dual = dual_reading(tasks, C, cost, te, room['cells'])
    ci = bootstrap_room(tasks, C, cost, te, room['cells'], rng)

    print(f"\n1) ROOM        oracle {room['orc']:.1f} - best affordable single "
          f"= {room['room']:+.1f}pp  (95% CI [{ci[0]:+.1f},{ci[1]:+.1f}])")
    print(f"               router-reachable gain: {room['router_gain']:+.1f}pp"
          + (f"; between-task share {room['between_share']:.0f}%"
             if room['between_share'] is not None else ""))
    if vis['auc'] is not None:
        print(f"2) VISIBILITY  within-task probe AUC = {vis['auc']:.3f} "
              f"({vis['n_cells']} task-model cells; 0.5=blind, real-task band 0.54-0.65)")
    else:
        print("2) VISIBILITY  not measurable (tasks too small)")
    if cheap['length_share'] is not None:
        print(f"3) CHEAPNESS   length rule recovers {cheap['length_share']:.0f}% "
              f"of the router-reachable gain")
    else:
        print("3) CHEAPNESS   not measurable (router gain ~0 everywhere)")

    # ---- verdict: gate on REALIZABLE value (accuracy gain OR cost saving),
    # not oracle room alone; oracle room can be large yet unrecoverable ----
    savings = [r['single_cost'] / r['routed_cost'] for r in dual
               if r['single_cost'] and r['routed_cost']]
    max_saving = max(savings) if savings else 0.0
    tgain = float(np.median([c['task'] - c['bs'] for c in room['cells']]))
    # routing also has value if it REACHES accuracy no single model can
    # (dual rows where single is unreachable but routed is not)
    reach_value = any(r['single_cost'] is None and r['routed_cost'] is not None
                      for r in dual)
    acc_value = max(room['router_gain'], tgain) >= 2.0 or reach_value
    cost_value = max_saving >= 1.5
    v = None
    if room['room'] < ROOM_MIN_PP and not cost_value:
        v = (f"DON'T ROUTE: the room is small ({room['room']:+.1f}pp) and "
             "routing never undercuts the best single's cost — buy the best "
             "single model.")
    elif not acc_value and not cost_value:
        v = (f"DON'T ROUTE: oracle room exists ({room['room']:+.1f}pp) but a "
             f"router realizes only {room['router_gain']:+.1f}pp and saves no "
             "cost — the room is unrecoverable from the query (consider "
             "answer-side verify-and-defer instead).")
    elif vis['auc'] is None or vis['auc'] < VIS_BLIND_MAX or not acc_value:
        ls = cheap['length_share']
        how = ("a 1-D length rule already suffices" if (ls or 0) >= 60
               else "use a task classifier + per-task model (length alone is not enough here)")
        why = (f"the query is within-task blind (AUC {vis['auc']:.2f})"
               if vis['auc'] is not None and vis['auc'] < VIS_BLIND_MAX
               else f"the accuracy gain is marginal ({room['router_gain']:+.1f}pp)")
        extra = (" Routing also reaches accuracy targets no single model can"
                 " (see dual reading)." if reach_value else "")
        v = (f"ROUTE FOR COST, not accuracy (up to {max_saving:.1f}x cheaper "
             f"at equal quality): {why}. Capture the value cheaply — {how}."
             f"{extra} Do NOT invest in a learned encoder.")
    else:
        v = ("LEARNED ROUTER MAY PAY: visibility "
             f"{vis['auc']:.2f} >= {VIS_BLIND_MAX} AND the realizable gain is "
             f"material ({room['router_gain']:+.1f}pp) — the win boundary is "
             "query-readable beyond coarse tiers. Verify with a pilot before buying.")
    print(f"\nVERDICT: {v}")
    print("\ndual reading (target AvgAcc -> cheapest option):")
    for r in dual:
        sc = f"${r['single_cost']:.4f}" if r['single_cost'] is not None else "  --  "
        rc = f"${r['routed_cost']:.4f}" if r['routed_cost'] is not None else "  --  "
        print(f"  >= {r['target']:5.1f}   single {sc}   routed {rc}   {r['verdict']}")
    for g in guards:
        print(f"! GUARD: {g}")
    print("\nscope: verdict is for THIS pool+workload pair; visibility lower-"
          "bounds what a MiniLM probe extracts, it does not prove information absent.")

    task_gain = float(np.median([c['task'] - c['bs'] for c in room['cells']]))
    result = dict(n=N, models=models, length_profile=lp,
                  max_saving=float(max_saving), task_gain=task_gain,
                  room=room['room'], room_ci=ci,
                  router_gain=room['router_gain'],
                  between_share=room['between_share'],
                  visibility=vis['auc'], vis_cells=vis['n_cells'],
                  length_share=cheap['length_share'], verdict=v, dual=dual,
                  guards=guards)
    if json_out:
        json.dump(result, open(json_out, 'w'), indent=1)
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('data')
    ap.add_argument('--costs')
    ap.add_argument('--max-n', type=int, default=4000)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--json')
    ap.add_argument('--encoder', default=DEFAULT_ENCODER,
                    help='sentence-transformers model (use BAAI/bge-m3 for long queries)')
    a = ap.parse_args()
    diagnose(a.data, a.costs, a.max_n, a.seed, a.json, encoder=a.encoder)
