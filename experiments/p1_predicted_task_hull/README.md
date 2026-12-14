# Predicted-task exact-hull audit

This experiment tests whether the paper's train-selected per-task comparator
depends on receiving a gold task label at deployment.

For each of eight native-task-stratified redraws, a logistic stage-1 classifier
is trained only on that redraw's training queries. The true-task and
predicted-task policies are both represented as exact randomized mixing hulls
and read at the same realized budgets as a separately trained query router.
Three router-head seeds are averaged within each split; intervals use the eight
split means as the independent observations.

## Smoke tests

```bash
python experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py \
  --pool FUSION --draws 1 --head-seeds 1 \
  --bootstrap-repetitions 200 \
  --out-dir /tmp/p1_predicted_task_hull_fusion_smoke

python experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py \
  --pool SPROUT --draws 1 --head-seeds 1 \
  --bootstrap-repetitions 200 \
  --out-dir /tmp/p1_predicted_task_hull_sprout_smoke
```

## Full runs

```bash
python experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py \
  --pool FUSION --draws 8 --head-seeds 3

python experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py \
  --pool SPROUT --draws 8 --head-seeds 3
```

To pair the audit exactly with an existing seed/split router artifact, reuse
its saved predictions:

```bash
python experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py \
  --pool FUSION --draws 8 --head-seeds 3 \
  --prediction-root \
    experiments/p1_seed_split_hull/results_ec2/FUSION/predictions/FUSION/raw_minilm384
```

The same command supports LRB and RB. For LRB, stage 1 uses leak-free raw
MiniLM while the router predictions may come from the shipped multiview
PCA-96 head; the two policy components are deliberately separate. To reproduce
the published LRB task classifier, pass
`--task-feature-path routing_artifacts/ec2_minilm_384d.npy`.

The EC2 wrapper runs one pool per instance and uploads its archive and log:

```bash
bash experiments/p1_predicted_task_hull/scripts/run_ec2.sh FUSION
bash experiments/p1_predicted_task_hull/scripts/run_ec2.sh SPROUT
```

Set `PREDICTED_TASK_ROOT` and `PREDICTED_TASK_PY` when the checkout or virtual
environment lives elsewhere. If AWS CLI is unavailable, the wrapper can upload
the archive through a presigned PUT URL in `PREDICTED_TASK_UPLOAD_URL`; without
either uploader it leaves the archive on the instance and still marks the run
complete.

The JSON artifacts retain every budget row, per-split task-classification
accuracy, and split-level confidence intervals for:

- predicted-task minus true-task accuracy;
- router minus true-task accuracy, for an exact alignment check against the
  seed/split headline audit;
- router minus predicted-task accuracy; and
- the share of the router gain recovered by each task policy.

All summary fields can be regenerated from the retained rows without fitting
another model:

```bash
python experiments/p1_predicted_task_hull/scripts/derive_summary.py \
  experiments/p1_predicted_task_hull/results_ec2/FUSION/predicted_task_hull_FUSION.json
```

## Completed canonical results

The paper uses the saved router predictions from the seed/split audit, so this
experiment changes only task-label access. Point estimates below use every
exact-hull router budget; intervals bootstrap the eight split means after
averaging the three heads within split.

| pool | stage-1 task acc. micro / macro | predicted − true task | router − predicted task | router − true task |
|---|---:|---:|---:|---:|
| LRB | 97.0% / 83.4% | +0.106pp [−0.240, +0.435] | −0.048pp [−0.450, +0.320] | −0.042pp [−0.502, +0.420] |
| RB | 89.9% / 72.4% | −0.048pp [−0.134, +0.036] | −0.167pp [−0.244, −0.091] | −0.214pp [−0.364, −0.072] |
| FusionBench | 91.6% / 91.9% | −0.455pp [−0.593, −0.336] | −2.252pp [−2.584, −1.930] | −2.842pp [−3.094, −2.571] |
| SPROUT | 96.8% / 76.1% | −0.452pp [−0.801, −0.057] | −0.592pp [−0.974, −0.241] | −1.053pp [−1.511, −0.591] |

Alignment gates pass exactly: under FusionBench's canonical
router-gain-≥1pp filter, `router − true task = −2.972668559pp`; on SPROUT's
canonical all-budget read it is `−1.053077034pp`, with every split matching the
seed/split artifact.

Canonical artifacts:

- `results_ec2/FUSION_CANONICAL/predicted_task_hull_FUSION.json`
- `results_ec2/LRB_CANONICAL/predicted_task_hull_LRB.json`
- `results_ec2/RB_CANONICAL/predicted_task_hull_RB.json`
- `results_ec2/SPROUT_CANONICAL/predicted_task_hull_SPROUT.json`
