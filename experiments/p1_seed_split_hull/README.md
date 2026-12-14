# Exact-hull seed × split headline

This experiment estimates the paper's headline residual while integrating over
both train/test redraws and router-head training seeds.

## Protocol

- Eight 70/30 splits stratified by native dataset.
- Three independent MLP head seeds within each split.
- Exact randomized mixing-hull accounting (`hull=True`).
- Head seeds are averaged within split; confidence intervals use the eight
  split means as the independent observations.
- Per-query predictions and every retained budget row are saved.

The LRB shipped PCA-96 representation is explicitly marked
`transductive_under_redraw`: its preprocessing was fitted on the committed
split. The raw encoder representations are leak-free but correspond to weaker
routers. Reproducing the exact shipped seven-view router without this
limitation requires regenerating the missing raw multiview parent and fitting
standardization/PCA within each split.

## Commands

Smoke test:

```bash
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool RB --draws 1 --head-seeds 1 --include-committed \
  --out-dir /tmp/p1_seed_split_hull_smoke
```

Full RB run:

```bash
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool RB --draws 8 --head-seeds 3 --include-committed
```

FusionBench third-pool run (14 native tasks, train-mean model-cost accounting):

```bash
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool FUSION --draws 8 --head-seeds 3 --include-committed
```

SPROUT run (19 native tasks, official split and per-query prices):

```bash
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool SPROUT --draws 8 --head-seeds 3 --include-committed
```

Available LRB evidence:

```bash
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool LRB --features raw_minilm384 shipped_pca96 \
  --draws 8 --head-seeds 3 --include-committed
```

Outputs are written under `results/`, including compressed predictions for
each split/head cell and a JSON record containing the exact-hull budget rows.

## Completed EC2 results

All full runs used eight fresh splits and three independent head seeds per
split. Heads are averaged within split; intervals bootstrap the eight split
means.

| pool / features | residual | split 95% CI | negative splits | mean room |
|---|---:|---:|---:|---:|
| LRB shipped PCA-96 (transductive under redraw) | -0.05 | [-0.49, +0.41] | 5/8 | 16.7 |
| LRB raw MiniLM-384 (leak-free, weaker router) | -0.74 | [-1.24, -0.23] | 7/8 | 16.8 |
| RB raw MiniLM-384 | -0.25 | [-0.41, -0.09] | 6/8 | 13.6 |
| FusionBench raw MiniLM-384 | -2.97 | [-3.18, -2.76] | 8/8 | 19.8 |
| SPROUT raw MiniLM-384 | -1.05 | [-1.51, -0.60] | 8/8 | 10.0 |

Canonical cross-pool numbers are in `results_ec2/summary.json`; complete JSON,
predictions, and logs are retained under each pool directory.

The remaining unavailable experiment is a leak-free reconstruction of the
exact LRB seven-view PCA-96 router. The repository retains only projections,
not the raw 9,088-dimensional parent. Reconstructing it requires re-encoding
all queries with the original seven encoders and fitting preprocessing inside
each split.
