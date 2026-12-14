#!/usr/bin/env python3
"""RB binarization-threshold sensitivity for the cost-aware decomposition
(reviewer questions R1-Q6 / R2-Q8).

Background: our RouterBench split files (baselines/RouterBench/data/
seed42_split0.7/{train,test}.jsonl) were built by scripts/prepare_routerbench.py,
which binarized the original fractional RouterBench scores at 0.5
(records[m] = 1 if s >= 0.5 else 0). The original withmartian/routerbench
0-shot pkl has fractional scores on two of our 67 datasets
(grade-school-math: 99.2% of cells fractional; consensus_summary: 71.7%),
with values restricted to {0.25, 0.5, 0.75}.

This script re-derives the per-(query, model) correctness labels from the
ORIGINAL pkl at thresholds {0.3, 0.4, 0.5, 0.6, 0.7} and reruns the
decomposition logic of cost_aware_decomp.py (realized-cost accounting,
40-lambda geomspace sweep, gain>1pp filter, medians) at each threshold.

DESIGN CHOICE (stated per the post-review plan): the supervised router in
router_data/routerbench/supervised_seed42.p_te.npz was trained on the
0.5-binarized labels; we keep the ROUTER FIXED (its predictions p_te do not
change) and vary only the EVALUATION labels -- both the test-side correctness
C and the train-side correctness used to select the task-level policy and
best-single baselines (those selections are part of the evaluation metric,
not of the router). This isolates the metric-sensitivity question the
reviewers asked: "do the reported shares depend on where you cut 0.5?"

Alignment: we replicate prepare_routerbench.py's filter (>=100 queries per
eval_name) and stratified 70/30 split (RandomState(42), per-dataset shuffle)
and then VERIFY row-by-row that (a) prompts match the jsonl queries and
(b) the 0.5-binarized scores match the npz te_score exactly. The script
aborts if either check fails.

The dataset iteration ORDER matters and is not recoverable from
value_counts(): ten of the 67 kept eval_names have exactly 100 queries, and
pandas orders such ties differently across versions. Since the per-dataset
shuffles draw from one RandomState in sequence, a different tie order sends
those ten datasets' rows to the other side of the split (300 test rows move).
We therefore recover the original order from the committed train.jsonl
(first appearance of each dataset), which is what prepare_routerbench.py
actually wrote, rather than trusting the local pandas tie-break. With this
order all four alignment checks pass exactly on both splits, which also
confirms the committed jsonl is a faithful 0.5-binarization of the pkl.
"""
import json
import os
import pickle
import sys
from pathlib import Path

import numpy as np

H = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H))
from pareto_macro import _load_jsonl, _score_tables  # noqa: E402

MODELS = [
    'WizardLM/WizardLM-13B-V1.2', 'claude-instant-v1', 'claude-v1', 'claude-v2',
    'gpt-3.5-turbo-1106', 'gpt-4-1106-preview', 'meta/code-llama-instruct-34b-chat',
    'meta/llama-2-70b-chat', 'mistralai/mistral-7b-chat',
    'mistralai/mixtral-8x7b-chat', 'zero-one-ai/Yi-34B-Chat',
]
PKL = os.environ.get(
    "ROUTERBENCH_PKL",
    str(Path.home() / ".cache/huggingface/hub/datasets--withmartian--routerbench"
        "/snapshots/784021482c3f320c6619ed4b3bb3b41a21424fcb/routerbench_0shot.pkl"),
)
THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7]
MIN_DS_SIZE = 100


def macro(v, ds):
    uds = sorted(set(ds))
    return np.mean([v[ds == d].mean() for d in uds]) * 100


def keep_order(train_rows, keep_set):
    """Dataset order as prepare_routerbench.py iterated it, read back from the
    committed train.jsonl. value_counts() cannot be trusted here: ten kept
    eval_names have exactly 100 queries and pandas breaks that tie
    version-dependently, which permutes the shared RandomState draws."""
    order, seen = [], set()
    for r in train_rows:
        d = r["dataset"]
        if d not in seen:
            seen.add(d)
            order.append(d)
    assert set(order) == keep_set, (
        f"train.jsonl datasets {len(order)} != pkl kept datasets {len(keep_set)}")
    return order


def main():
    # ---- original fractional scores, replicating prepare_routerbench.py ----
    import hashlib
    digest = hashlib.sha256(open(PKL, "rb").read()).hexdigest()
    assert digest == "ba4f77f19517610a707c374e99322d7750c30fc4ae7ff5527888595a1e65d36d", (
        "unexpected RouterBench file: expected routerbench_0shot.pkl of withmartian/routerbench at "
        "revision 784021482c3f320c6619ed4b3bb3b41a21424fcb, got sha256 " + digest)
    df = pickle.load(open(PKL, "rb"))
    counts = df['eval_name'].value_counts()
    keep_set = set(counts[counts >= MIN_DS_SIZE].index.tolist())
    df = df[df['eval_name'].isin(keep_set)].reset_index(drop=True)
    keep = keep_order(
        _load_jsonl(H / "baselines/RouterBench/data/seed42_split0.7/train.jsonl"),
        keep_set)
    rng = np.random.RandomState(42)
    train_idx, test_idx = [], []
    for d in keep:
        idx = df.index[(df['eval_name'] == d)].to_numpy().copy()
        rng.shuffle(idx)
        cut = int(0.7 * len(idx))
        train_idx.extend(idx[:cut].tolist())
        test_idx.extend(idx[cut:].tolist())
    dtr_raw = df.iloc[train_idx]
    dte_raw = df.iloc[test_idx]
    Sraw_tr = dtr_raw[MODELS].astype(float).to_numpy()   # fractional train scores
    Sraw_te = dte_raw[MODELS].astype(float).to_numpy()   # fractional test scores

    # ---- pipeline artifacts (router predictions + jsonl split) ----
    tr = _load_jsonl(H / "baselines/RouterBench/data/seed42_split0.7/train.jsonl")
    te = _load_jsonl(H / "baselines/RouterBench/data/seed42_split0.7/test.jsonl")
    z = np.load(H / "router_data/routerbench/supervised_seed42.p_te.npz", allow_pickle=True)
    models = [str(m) for m in z['models']]
    assert models == MODELS, "model order mismatch"
    C05 = np.nan_to_num(z['te_score'], nan=0.0)
    P = np.nan_to_num(z['p_te'], nan=0.0)
    cost = np.nan_to_num(z['cost_by_m'], nan=0.0)
    _, _, ds = _score_tables(te, models); ds = np.array(ds)
    str_, _, dtr = _score_tables(tr, models); dtr = np.array(dtr)
    N, M = C05.shape

    # ---- verify alignment ----
    assert len(dte_raw) == N and len(dtr_raw) == len(tr), "split size mismatch"
    q_jsonl = [r['query'] for r in te]
    q_pkl = dte_raw['prompt'].tolist()
    mism = sum(1 for a, b in zip(q_jsonl, q_pkl) if str(a) != str(b))
    assert mism == 0, f"{mism} test prompt mismatches between pkl split and jsonl"
    mism_tr = sum(1 for a, b in zip([r['query'] for r in tr],
                                    dtr_raw['prompt'].tolist()) if str(a) != str(b))
    assert mism_tr == 0, f"{mism_tr} train prompt mismatches between pkl split and jsonl"
    assert np.array_equal((Sraw_te >= 0.5).astype(float), C05), \
        "0.5-binarized pkl scores != npz te_score"
    assert np.array_equal(np.array(dte_raw['eval_name']), ds), "dataset order mismatch"
    print(f"[+] alignment verified: {N} test rows, {len(tr)} train rows, {M} models")

    frac_cell = ~np.isin(Sraw_te, [0.0, 1.0])
    print(f"[+] fractional test cells: {frac_cell.mean()*100:.2f}% "
          f"(values {sorted(np.unique(np.round(Sraw_te[frac_cell], 3)))})")
    fds = sorted(set(ds[frac_cell.any(1)]))
    print(f"[+] datasets with fractional scores: {fds}")

    Cq = np.tile(cost, (N, 1))
    uds = sorted(set(ds))

    print(f"\n{'thr':>4} {'flip%':>6} {'n_lam':>5} {'gain(med)':>9} {'btw(med)':>8} "
          f"{'share%':>6} {'resid(med)':>10} {'resid%':>6} {'best-single':>28} {'BSmacro':>7} {'oracle':>7}")
    results = []
    for t in THRESHOLDS:
        C = (Sraw_te >= t).astype(float)          # evaluation labels, test
        Ctr = (Sraw_tr >= t).astype(float)        # evaluation labels, train (policy selection)
        flip = (C != C05).mean() * 100

        # cost-blind best-single identity + oracle at this threshold
        bs_j = int(np.argmax([macro(C[:, j], ds) for j in range(M)]))
        bs_macro = macro(C[:, bs_j], ds)
        orc = macro(C.max(1), ds)

        rows = []
        for lam in np.geomspace(1e-3, 50, 40):
            rp = (P - lam * Cq).argmax(1)                       # ROUTER FIXED across thresholds
            rc = Cq[np.arange(N), rp].mean()
            ra = macro(C[np.arange(N), rp], ds)
            cand = [macro(C[:, j], ds) for j in range(M) if Cq[:, j].mean() <= rc + 1e-12]
            if not cand:
                continue
            bsa = max(cand)
            gain = ra - bsa
            if gain < 1.0:
                continue
            tk = np.zeros(N, dtype=int)
            for d in uds:
                mtr = dtr == d; mte = ds == d
                if mtr.sum() == 0:
                    continue
                # 2026-07 audit (reviewer round 3): per-task cost priced at
                # lam*(D*n_d/N), matching cost_aware_decomp.py's objective.
                w = len(uds) * mte.sum() / N
                util = [Ctr[mtr, j].mean() - lam * w * cost[j] for j in range(M)]
                tk[mte] = int(np.argmax(util))
            ta = macro(C[np.arange(N), tk], ds)
            rows.append((gain, ta - bsa, ra - ta))
        rows = np.array(rows)
        if len(rows) == 0:
            print(f"{t:>4.1f} {flip:>6.2f} {0:>5}  -- no budgets with gain>1pp --")
            results.append(dict(thr=t, flip=flip, n=0))
            continue
        g_med = np.median(rows[:, 0])
        b_med = np.median(rows[:, 1]); b_share = np.median(rows[:, 1] / rows[:, 0]) * 100
        r_med = np.median(rows[:, 2]); r_share = np.median(rows[:, 2] / rows[:, 0]) * 100
        print(f"{t:>4.1f} {flip:>6.2f} {len(rows):>5} {g_med:>+9.1f} {b_med:>+8.1f} "
              f"{b_share:>6.0f} {r_med:>+10.1f} {r_share:>6.0f} {MODELS[bs_j]:>28} "
              f"{bs_macro:>7.1f} {orc:>7.1f}")
        results.append(dict(thr=t, flip=flip, n=len(rows), gain=g_med, btw=b_med,
                            btw_share=b_share, resid=r_med, resid_share=r_share,
                            best_single=MODELS[bs_j], bs_macro=bs_macro, oracle=orc))

    out = H / "decomp/rb_threshold_sensitivity.json"
    with open(out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n[+] wrote {out}")


if __name__ == "__main__":
    main()
