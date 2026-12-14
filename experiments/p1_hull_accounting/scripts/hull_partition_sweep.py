#!/usr/bin/env python3
"""Five-partition sweep on the HULL accounting (panel-5 R2 W2).

App. U's partition sweep, App. B's bracket sweep and App. V's homogeneous
slice are all computed on the REALIZED-cost accounting, while the abstract and
Table 3 headline the hull accounting. This script re-runs the partition axis on
the hull accounting so the robustness claim is about the estimand the paper
actually headlines.

Partitions of the same test stream (identical to decomp/partition_sweep_full.py):
  dataset labels (default) | coarse 4-way domain map | length quintiles |
  dataset x length quintile | K-means on MiniLM with K = dataset count

For each partition and pool: median over non-trivial budgets of
  between share = (TASKPOL - BS)/(RTR - BS),  residual = RTR - TASKPOL,
  room = ORC - TASKORC,  slack = RTR - TASKORC  (the accounting invariant),
plus the count of budgets where slack < 0.

Also verifies that the default partition reproduces the published
results/hull_rows_{lrb,rb}.json point estimates.
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
H = ROOT / "routing" / "llmrouterbench"
sys.path.insert(0, str(HERE))
from hullcore import POOLS, load_pool, decompose

DOMAIN = {
 'aime': 'math', 'math': 'math', 'gsm8k': 'math', 'gpqa': 'knowledge', 'mmlu': 'knowledge',
 'mmlu_pro': 'knowledge', 'arc': 'knowledge', 'simpleqa': 'knowledge', 'humaneval': 'code',
 'mbpp': 'code', 'livecodebench': 'code', 'bbh': 'logic', 'knights': 'logic', 'zebra': 'logic',
 'ifeval': 'chat', 'arena': 'chat', 'alpaca': 'chat', 'winogrande': 'logic', 'hellaswag': 'knowledge',
}


def to_domain(d):
    dl = d.lower()
    for k, v in DOMAIN.items():
        if k in dl:
            return v
    return 'other'


def qtext(r):
    return str(r.get('query') or r.get('prompt') or '')


def summarize(rows):
    a = {k: np.array([r[k] for r in rows]) for k in
         ('share_pct', 'residual', 'room', 'slack_vs_taskorc', 'gain', 'between')}
    return {
        "n_points": len(rows),
        "share_pct_median": float(np.median(a['share_pct'])),
        "share_pct_range": [float(a['share_pct'].min()), float(a['share_pct'].max())],
        "residual_median": float(np.median(a['residual'])),
        "residual_range": [float(a['residual'].min()), float(a['residual'].max())],
        "room_median": float(np.median(a['room'])),
        "room_range": [float(a['room'].min()), float(a['room'].max())],
        "slack_median": float(np.median(a['slack_vs_taskorc'])),
        "slack_max": float(a['slack_vs_taskorc'].max()),
        "n_slack_negative": int((a['slack_vs_taskorc'] < 0).sum()),
        "gain_median": float(np.median(a['gain'])),
        "between_median": float(np.median(a['between'])),
    }


OUT = {"accounting": "hull (300-point mu sweep, cost-matched at the router's realized cost)",
       "gain_min_pp": 1.0, "pools": {}}

for name, trf, tef, bcef in POOLS:
    d = load_pool(H, trf, tef, bcef)
    tr, te, ds, dtr = d['tr'], d['te'], d['ds'], d['dtr']
    Ltr = np.array([len(qtext(r)) for r in tr])
    Lte = np.array([len(qtext(r)) for r in te])
    edges = np.quantile(Ltr, np.linspace(0, 1, 6)); edges[0] = -1; edges[-1] = 1e18
    btr = np.clip(np.digitize(Ltr, edges) - 1, 0, 4).astype(str)
    bte = np.clip(np.digitize(Lte, edges) - 1, 0, 4).astype(str)

    parts = {
        'dataset (default)': (dtr, ds),
        'coarse 5-domain': (np.array([to_domain(x) for x in dtr]),
                            np.array([to_domain(x) for x in ds])),
        'length quintiles': (btr, bte),
        'dataset x length': (np.char.add(dtr, btr), np.char.add(ds, bte)),
    }
    try:
        from sentence_transformers import SentenceTransformer
        from sklearn.cluster import KMeans
        enc = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        Etr = enc.encode([qtext(r) for r in tr], batch_size=256, show_progress_bar=False)
        Ete = enc.encode([qtext(r) for r in te], batch_size=256, show_progress_bar=False)
        K = len(set(ds))
        km = KMeans(K, n_init=5, random_state=42).fit(Etr)
        parts['K-means (K=%d)' % K] = (km.labels_.astype(str), km.predict(Ete).astype(str))
    except Exception as e:
        print('  [kmeans skipped]', e)

    print(f"\n===== {name}: five-partition sweep, HULL accounting =====")
    print(f"{'partition':22s} {'cells':>5} {'pts':>4} {'share%':>7} {'resid':>7} "
          f"{'room':>7} {'slack':>7} {'slack<0':>8}")
    OUT["pools"][name] = {}
    for pname, (ptr, pte) in parts.items():
        rows = decompose(d['C'], d['Ctr'], d['P'], d['cost'], ptr, pte)
        if not rows:
            print(f"  {pname:20s}: (no non-trivial budgets)")
            OUT["pools"][name][pname] = {"n_points": 0}
            continue
        s = summarize(rows); s["n_cells"] = int(len(set(pte)))
        OUT["pools"][name][pname] = s
        print(f"  {pname:20s} {s['n_cells']:5d} {s['n_points']:4d} "
              f"{s['share_pct_median']:7.1f} {s['residual_median']:+7.2f} "
              f"{s['room_median']:+7.2f} {s['slack_median']:+7.2f} "
              f"{s['n_slack_negative']:4d}/{s['n_points']:<3d}")
        if pname == 'dataset (default)':
            pub = json.loads((H / "results" / f"hull_rows_{name.lower()}.json").read_text())
            m = pub["median"]
            print(f"    parity vs published hull_rows_{name.lower()}.json: "
                  f"share {m['share_pct']:.2f} vs {s['share_pct_median']:.2f} | "
                  f"resid {m['residual']:+.3f} vs {s['residual_median']:+.3f} | "
                  f"room {m['room']:+.2f} vs {s['room_median']:+.2f} | n {pub['n_points']} vs {s['n_points']}")
            OUT["pools"][name]["_parity_published"] = {
                "published": {k: m[k] for k in ('share_pct', 'residual', 'room', 'gain', 'between')},
                "recomputed": {"share_pct": s['share_pct_median'], "residual": s['residual_median'],
                               "room": s['room_median'], "gain": s['gain_median'],
                               "between": s['between_median']},
                "n_points_published": pub['n_points'], "n_points_recomputed": s['n_points']}

dst = HERE.parent / "results" / "hull_partition_sweep.json"
dst.write_text(json.dumps(OUT, indent=2))
print(f"\nwrote {dst}")
