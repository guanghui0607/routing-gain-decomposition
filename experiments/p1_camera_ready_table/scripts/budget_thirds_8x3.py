"""Reconstruct the camera-ready budget table from the saved 8 x 3 runs."""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'experiments'
ROUTING = ROOT / 'routing/llmrouterbench'
sys.path.extend(map(str, [ROUTING, ROUTING / 'decomp', EXP / 'p1_dollar_weighted/scripts']))
from pareto_macro import _load_jsonl, _score_tables
from exact_hull_decomp import LAMS, upper_hull, hull_at
from dollar_weighted_hull import sweep_w
from partition_fixed_weights_8x3 import groups_for, oracle_groups


def summarize(cells, test_train_ratio):
    # A row contains cost, gain over the mix, gain over the task policy and room.
    by_band = {band: defaultdict(list) for band in ('all', 'low', 'middle', 'high')}
    for (split, head), rows in cells.items():
        rows = np.asarray(sorted(rows), dtype=float)
        if len(rows) < 3 or not np.isfinite(rows).all():
            raise ValueError(f'Invalid budget rows for split {split}, head {head}')
        thirds = np.split(rows, [len(rows) // 3, 2 * len(rows) // 3])
        for band, group in zip(by_band, [rows, *thirds]):
            by_band[band][split].append(np.median(group, axis=0))
    out = {}
    for band, splits in by_band.items():
        if len(splits) != 8 or any(len(heads) != 3 for heads in splits.values()):
            raise ValueError('Expected eight splits and three heads per split')
        means = np.array([np.mean(heads, axis=0) for heads in splits.values()])
        cost, gain, delta, room = means.mean(axis=0)
        half = t.ppf(.975, 7) * means[:, 2].std(ddof=1) * np.sqrt(1 / 8 + test_train_ratio)
        out[band] = dict(cost=cost, gain=gain, delta=delta, ci=[delta-half, delta+half], room=room)
    return out


def budget_rows(pool, scores, labels, test, predictions, prices):
    train = np.setdiff1d(np.arange(len(scores)), test)
    c, ds = scores[test], labels[test]
    tasks = sorted(set(ds))
    weights = np.full(len(tasks), 1 / len(tasks))
    sizes = {d: int(sum(ds == d)) for d in tasks}
    def macro(v):
        return float(sum(w * v[ds == d].mean() for w, d in zip(weights, tasks)) * 100)
    single = [(p, macro(c[:, j])) for j, p in enumerate(prices)]
    mix = upper_hull([*single, (0, 0)])
    group_args = (c, scores[train], ds, labels[train], None, None, tasks, weights, sizes, len(test))
    selectors = [groups_for(*group_args, test_selected=False), groups_for(*group_args, test_selected=True),
                 oracle_groups(c, ds, tasks, weights, sizes, len(test))]
    task, task_oracle, query_oracle = [upper_hull(sweep_w(groups, prices, tasks, weights, sizes, len(test)) + single)
                                      for groups in selectors]
    points = []
    for lam in LAMS:
        pick = (predictions - lam * prices).argmax(axis=1)
        points.append((float(prices[pick].mean()), macro(c[np.arange(len(c)), pick])))
    router = upper_hull(points)
    seen = set()
    for cost, raw in points:
        decimals = (6, 3) if pool == 'FUSION' else (4, 2)
        key = (round(cost, decimals[0]), round(raw, decimals[1]))
        baseline = hull_at(mix, cost)
        if key in seen or raw - baseline < 1:
            continue
        seen.add(key)
        r = max(raw, hull_at(router, cost))
        yield (cost, r - baseline, r - hull_at(task, cost), hull_at(query_oracle, cost) - hull_at(task_oracle, cost))


def pool_table(pool):
    if pool == 'SPROUT':
        path = EXP / 'p1_seed_split_hull/results_ec2/SPROUT/SPROUT_seed_split_exact_hull.json'
        data = json.loads(path.read_text())
        cells = {(c['split_seed'], c['head_seed']): [(r['cost'], r['gain'], r['resid'], r['room']) for r in c['budget_rows']]
                 for c in data['features']['raw_minilm384']['redraw_cells']}
        f = data['protocol']['train_fraction']
        return summarize(cells, (1-f) / f)
    dataset = {'LRB': 'AvengersPro', 'RB': 'RouterBench', 'FUSION': 'FusionBench'}[pool]
    folder = ROUTING / 'baselines' / dataset / 'data/seed42_split0.7'
    if pool == 'LRB':
        pred_dir = EXP / 'p1_trainfit_multiview/results_ec2/FULL/predictions/LRB/trainfit_multiview_pca96'
    else:
        pred_dir = EXP / f'p1_seed_split_hull/results_ec2/{pool}/predictions/{pool}/raw_minilm384'
    files = sorted(pred_dir.glob('split_*_head_*.npz'))
    with np.load(files[0], allow_pickle=False) as z:
        models = z['model_names'].tolist()
    records = _load_jsonl(folder / 'train.jsonl') + _load_jsonl(folder / 'test.jsonl')
    scores, costs, labels = _score_tables(records, models)
    scores = np.nan_to_num(scores, nan=0.0)
    cells = {}
    for file in files:
        _, split, _, head = file.stem.split('_')
        with np.load(file, allow_pickle=False) as z:
            assert models == z['model_names'].tolist()
            test = z['test_indices']
            prices = z['model_costs'].astype(float)
            if pool == 'FUSION':  # This audit prices each model on the current split's training rows.
                train = np.setdiff1d(np.arange(len(scores)), test)
                prices = np.nanmean(costs[train].astype(float), axis=0)
            predictions = np.nan_to_num(z['predictions'], nan=0.0)
            cells[split, head] = list(budget_rows(pool, scores, np.asarray(labels), test, predictions, prices))
    return summarize(cells, .3 / .7)


if __name__ == '__main__':
    table = {pool: pool_table(pool) for pool in ('LRB', 'RB', 'FUSION', 'SPROUT')}
    for pool in ('LRB', 'RB', 'FUSION'):
        path = EXP / 'p1_dollar_weighted/results'
        if pool == 'FUSION':
            expected = json.loads((path / 'fusion_pricing_8x3.json').read_text())['summary']['model_mean']['resid_rhull_ge1']
        else:
            expected = json.loads((path / f'majority_variance_8x3_{pool}.json').read_text())['summary']['resid_rhull']
        np.testing.assert_allclose([table[pool]['all']['delta'], *table[pool]['all']['ci']], [expected['mean'], *expected['nb95']], atol=.005)
    dest = Path(__file__).resolve().parents[1] / 'results' / 'budget_thirds_8x3.json'
    dest.parent.mkdir(exist_ok=True)
    dest.write_text(json.dumps(table, indent=2, allow_nan=False) + '\n')
    print(dest)
