"""Does query length measure task difficulty, or task identity?

Answers the Q&A objection "the length rule is just a task classifier — and
could there be short queries that are hard?" with three measurements on the
committed benchmark splits (difficulty = fraction of pool models that FAIL
the query):

  (a) corr(length, difficulty): pooled, between-task (task means), and
      within-task (per-task Spearman, summarized)
  (b) length-quintile -> task-ID accuracy (5-fold CV, majority task per bin)
      vs majority-class chance
  (c) the composition of each length-quintile bin (which tasks it holds and
      which model is per-bin best on train)

Expected result (results/length_difficulty_results.txt): length is ~useless
for difficulty (pooled r ~ -0.1, i.e. slightly ANTI-correlated) but recovers
task identity at 1.8x chance on LRB — the length rule works by task/format
recognition, not by difficulty estimation. On RB all three are ~0 (one model
dominates; degenerate case, matching the paper).
"""
import json
import numpy as np
from pathlib import Path
from scipy.stats import spearmanr
from sklearn.model_selection import StratifiedKFold

H = Path(__file__).resolve().parents[1]
OUT = []


def p(s=""):
    print(s)
    OUT.append(s)


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    tasks = np.array([r['dataset'] for r in rows])
    length = np.array([len(r['query']) for r in rows])
    diff = np.array([1 - np.mean([float(v) for v in r['records'].values()]) for r in rows])
    return rows, tasks, length, diff


def correlations(name, path):
    rows, tasks, length, diff = load(path)
    pooled = spearmanr(length, diff).statistic
    wt = []
    for t in np.unique(tasks):
        m = tasks == t
        if m.sum() < 30:
            continue
        r = spearmanr(length[m], diff[m]).statistic
        if not np.isnan(r):
            wt.append((t, int(m.sum()), r))
    tl = [length[tasks == t].mean() for t, _, _ in wt]
    td = [diff[tasks == t].mean() for t, _, _ in wt]
    bt = spearmanr(tl, td).statistic if len(wt) > 2 else float('nan')
    wtr = [r for _, _, r in wt]
    p(f"== {name}: N={len(rows)}, tasks with n>=30: {len(wt)}")
    p(f"  (a) corr(length, difficulty)")
    p(f"      pooled                = {pooled:+.3f}")
    p(f"      between-task (means)  = {bt:+.3f}")
    p(f"      within-task           = mean {np.mean(wtr):+.3f}  median {np.median(wtr):+.3f}  range [{min(wtr):+.2f}, {max(wtr):+.2f}]")
    for t, n, r in sorted(wt, key=lambda x: -abs(x[2]))[:3]:
        p(f"        |r| largest: {t[:40]:40s} n={n:5d} r={r:+.3f}")


def taskid_from_length(name, path):
    rows, tasks, length, _ = load(path)
    idx = np.arange(len(rows))
    correct = 0
    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    for tr, te in skf.split(idx, tasks):
        qs = np.quantile(length[tr], [0.2, 0.4, 0.6, 0.8])
        btr = np.digitize(length[tr], qs)
        bte = np.digitize(length[te], qs)
        for b in range(5):
            m = btr == b
            if not m.any():
                continue
            vals, cnt = np.unique(tasks[tr][m], return_counts=True)
            correct += (tasks[te][bte == b] == vals[cnt.argmax()]).sum()
    chance = max(np.bincount(np.unique(tasks, return_inverse=True)[1])) / len(rows)
    p(f"  (b) length-quintile -> task-ID: {correct/len(rows):.1%}  (majority-class chance {chance:.1%}, {len(set(tasks))} tasks)")


def bin_composition(name, path):
    rows, tasks, length, _ = load(path)
    models = list(rows[0]['records'].keys())
    C = np.array([[float(r['records'][m]) for m in models] for r in rows])
    qs = np.quantile(length, [0.2, 0.4, 0.6, 0.8])
    bins = np.digitize(length, qs)
    p(f"  (c) length-quintile bin composition (train split):")
    for b in range(5):
        m = bins == b
        vals, cnt = np.unique(tasks[m], return_counts=True)
        top = sorted(zip(vals, cnt), key=lambda x: -x[1])[:2]
        comp = ", ".join(f"{t} {c/m.sum():.0%}" for t, c in top)
        best = models[C[m].mean(0).argmax()]
        p(f"      bin {b}: n={m.sum():5d}  [{comp:<42s}]  best={best[:35]}")


for name, test, train in [
    ("LRB", H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl"),
    ("RB",  H / "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
            H / "baselines/RouterBench/data/seed42_split0.7/train.jsonl"),
]:
    correlations(name, test)
    taskid_from_length(name, test)
    bin_composition(name, train)
    p()

(H / "results/length_difficulty_results.txt").write_text("\n".join(OUT) + "\n")
print("wrote results/length_difficulty_results.txt")


# ---- (d) per-task length distributions + bin-collision analysis ----
# Why LRB is length-separable and RB is not, and when bin collisions hurt:
# a length bin is harmless iff the tasks sharing it share a best model.

def length_distributions(name, test_path, train_path):
    rows, tasks, length, _ = load(test_path)
    qs = np.quantile(length, [0.2, 0.4, 0.6, 0.8])
    p(f"== {name} (d) per-task length (chars), global quintile edges {[int(x) for x in qs]}")
    stats = []
    for t in np.unique(tasks):
        m = tasks == t
        p10, p50, p90 = np.percentile(length[m], [10, 50, 90])
        bins = np.digitize(length[m], qs)
        bc = np.bincount(bins, minlength=5)
        stats.append((t, int(m.sum()), int(p10), int(p50), int(p90), int(bc.argmax()), bc.max() / m.sum()))
    stats.sort(key=lambda x: x[3])
    for t, n, p10, p50, p90, db, sh in stats if len(stats) <= 12 else stats[:6] + stats[-6:]:
        p(f"    {t[:32]:32s} n={n:5d} p50={p50:6d} p90={p90:7d}  bin{db} ({sh:.0%})")
    p(f"    mean dominant-bin share = {np.mean([s[-1] for s in stats]):.2f}")

    # collision harm: fraction of queries whose task-best == their bin-best model
    trows, ttasks, tlength, _ = load(train_path)
    models = list(trows[0]['records'].keys())
    C = np.array([[float(r['records'][m]) for m in models] for r in trows])
    tqs = np.quantile(tlength, [0.2, 0.4, 0.6, 0.8])
    tbins = np.digitize(tlength, tqs)
    tb = {t: C[ttasks == t].mean(0).argmax() for t in np.unique(ttasks)}
    agree = 0
    for b in range(5):
        m = tbins == b
        bb = C[m].mean(0).argmax()
        agree += sum(tb[t] == bb for t in ttasks[m])
    p(f"    task-best == bin-best: {agree/len(trows):.0%} of queries "
      f"(collisions are harmless iff co-binned tasks share a best model)")
    p()


for name, test, train in [
    ("LRB", H / "baselines/AvengersPro/data/seed42_split0.7/test.jsonl",
            H / "baselines/AvengersPro/data/seed42_split0.7/train.jsonl"),
    ("RB",  H / "baselines/RouterBench/data/seed42_split0.7/test.jsonl",
            H / "baselines/RouterBench/data/seed42_split0.7/train.jsonl"),
]:
    length_distributions(name, test, train)

(H / "results/length_difficulty_results.txt").write_text("\n".join(OUT) + "\n")
print("wrote results/length_difficulty_results.txt (with section d)")
