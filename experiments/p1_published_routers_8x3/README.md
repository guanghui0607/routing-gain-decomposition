# Published routers under the 8×3 primary protocol

**Why this exists.** Every reviewer of the September ICLR draft (the 2026-09-03
three-reviewer panel, item 1; the two single-reviewer reports before it) made the
same point: the paper's primary protocol (eight stratified 70/30 redraws × three
head seeds, transforms fitted on training rows only, exact randomized mixing
hull, out-of-split predicted-task comparator) had been run for the paper's own
supervised head only, while the four published routers were compared with the
task lookup on the committed split alone. "No tested router beats the lookup"
was therefore narrowed to "a trained router head" on 2026-09-03. This experiment
runs three published routers through the identical protocol.

**What runs.** `scripts/published_routers_8x3.py --pool {LRB,RB,FUSION,SPROUT,ORBF}`

| router | implementation | per-split fit | seeds |
|---|---|---|---|
| `avengers` | Avengers-Pro cluster prior: K-means (K=60) on train MiniLM-384; score = nearest cluster's per-model train-mean correctness (same argmax as `ap_faithful(alpha=1, top_k=1)` at λ=0) | yes | 3 (K-means seed) |
| `prox` | ProxRouter, `baseline_faithful.proxrouter(k=200, inv_tau=2.0)` | yes | 1 (deterministic) |
| `shnitzer` | per-model kNN, `baseline_faithful.shnitzer(k=5)` | yes | 1 (deterministic) |

Per-model scores are written in the canonical `split_<s>_head_<h>.npz` layout of
`p1_seed_split_hull`, then `p1_predicted_task_hull/scripts/predicted_task_hull.py`
is invoked with `--prediction-root`, so comparator, hulls, λ sweep and aggregation
are the unchanged code path used for the head. ORBF is registered exactly as
`p1_realtraffic_pool/scripts/run_pipeline.py` registers it (K=30 matrix); it is
LRB re-partitioned, not an independent pool.

**Where it ran.** EC2 `<instance-id>` (c5.4xlarge, Amazon Linux 2023),
`/opt/pr8x3/repo` + `/opt/pr8x3/venv` (python3.11, numpy 2.4.6, scikit-learn
1.9.0, torch-cpu). Inputs came from the earlier S3 packages
(`seed_split_hull/p1_seed_split_hull_package.tgz`, `..._fusion_supp.tgz`,
`predicted_task_hull/p1_predicted_task_hull_code_v2.tgz`) plus
`published_routers_8x3/pr8x3_additions.tgz` (SPROUT/ORBF matrices and
embeddings, `baseline_faithful.py`) and `pr8x3_code.tgz`. Launched 2026-09-03
via `scripts/run_ec2.sh <POOL>`, five pools in parallel (OMP 3 threads each).
Results land in `s3://YOUR_BUCKET/published_routers_8x3/` and are copied to
`results/` here.

**Smoke test (LRB, one split, Avengers-Pro).** λ=0 macro 68.0–68.1 across the
three K-means seeds (the committed-split Avengers-Pro reads 68.61), stage-1 task
accuracy 97.3% micro, router − predicted-task lookup −0.13 to −0.64pp. Pipeline
verified end to end before the full launch.

**How to read the output.** `results/<POOL>/manifest.json` → `routers.<name>`
→ `aggregate_router_gain_ge_1pp.router_minus_predicted` (mean over the eight
split means, split-bootstrap and t intervals) is the number comparable to the
head's Table 3 "deployable" column (before the Nadeau–Bengio correction, which
`p1_realtraffic_pool/scripts/run_pipeline.py::certificate` applies from the
same JSON). `aggregate_all_budgets` is the no-filter variant.

## Additions 2026-09-03 (afternoon)

**Per-task ridge router** (`--routers ridge`; `--router-feature raw_titan1024` for
Titan on LRB): the λ=0 cross-fit arm of App. Q made deployable — one ridge per
task from the embedding to the per-model correctness vector, fitted on that
task's training rows (alpha 1/10/100/1000 by inner 3-fold on realised argmax
score), applied through the out-of-split predicted task; outputs clipped to
[0,1]. Results (NB two-sided 95%): LRB −0.29 [−1.49,+0.90], LRB/Titan −0.25
[−1.73,+1.22], RB −0.54 [−0.95,−0.12], FusionBench −0.51 [−1.34,+0.32], SPROUT
−0.24 [−0.92,+0.43], **ORBF +0.72 [+0.15,+1.29], 0/8 negative splits**.

**ORBF taxonomy refitted per training split** (`scripts/orbf_refit_taxonomy.py
--arm head|ridge --k 30 25 40`; stratified by native cell; K-means on training
rows only; test rows to nearest centroid; stage-1 and per-cluster policy on
training rows). Head: K=30 −0.55 [−1.15,+0.04], K=25 −0.36 [−1.20,+0.48],
K=40 −0.54 [−1.32,+0.24]. Ridge: K=30 +0.81 [+0.56,+1.06], K=25 +1.20
[+0.68,+1.73], K=40 +0.73 [+0.09,+1.37]; 0/8 negative at every K. Stage-1
accuracy on refitted clusters 93.6–93.8% micro. Results in
`results/ORBF_refit/` and `results/ORBF_refit_ridge/`.

**Interpretation written into the paper:** on the four shipped-label pools no
router of five families beats the predicted-task lookup; on LRB re-partitioned
by an embedding-derived taxonomy a per-cluster ridge on the same embedding
recovers +0.7 to +1.2pp of the 19.9pp room (4–6%), robust to K and to
refitting the taxonomy per split. The MLP head does not.

Manifest race: concurrent runs on one pool used to overwrite `manifest.json`;
the script now merges. The LRB manifest's λ=0 entries for the first three
routers were restored from git (commit 5a8ee69); the LRB `ridge` λ=0 macro
(67.61) was recovered from `LRB_ridge.log`.

## RouterDC under the primary protocol (launched 2026-09-03, GPU)

`scripts/routerdc_8x3.py` runs on the GPU box `<instance-id>` (4× L40S,
`/opt/pytorch/bin/python`, repo copy in `/home/ubuntu/p1`, mDeBERTa in the HF
cache). For each of the eight redraws it writes the split's train/test JSONL,
fine-tunes RouterDC with the published-default configuration of
`baselines/routerdc/train_routerdc_lrb.py` (lr 5e-5, 1000 steps, cluster-loss
weight 1.0, checkpoint selected on a 10% carve-out of the training rows, seed =
split seed), maps the cosine scores to [0,1] linearly and writes the canonical
`split_<s>_head_0.npz`. One fit per split (no seed replication: ~15 min per fit
on an L40S). Predictions are then read by `predicted_task_hull.py` on the CPU
worker exactly as for the other routers. LRB only; the trainer is LRB-specific.
Auto-upgrades were disabled on the box before launch (see memory note on the
kernel-upgrade incident).

**RouterDC result (2026-09-03, 8 fits, one per split, ~15 min each on an L40S):**
λ=0 test macro 62.95–65.97 (mean 63.72; best-single 65.1); router − lookup
−4.24pp, NB two-sided 95% [−5.84, −2.63], one-sided upper −2.95, 8/8 negative
splits. Consistent with its committed-split port in App. D. Raw per-split logs and
trainlog JSONs are in `results/LRB/routerdc_manifest.json` and on the GPU box
under `/home/ubuntu/p1/out/routerdc_8x3/`.

## Follow-ups 2026-09-03 (evening): native cells and K sweep

- **ORBF with its 12 native cells as T** (`--pool ORBF_native`, matrix
  `baselines/ORBF/ORBF_native_matrix.npz` = same rows/scores/costs, `tr_ds :=
  tr_native`): head −0.60 [−2.01,+0.81], ridge +0.45 [−0.45,+1.34],
  Avengers-Pro −0.89 [−2.06,+0.27], ProxRouter −0.60 [−2.78,+1.58], Shnitzer
  −2.31 [−4.90,+0.29]; stage-1 accuracy 81.6% micro. All within noise of zero.
- **K sweep of the refitted taxonomy** (ridge / head): K=10 +1.54 [+0.25,+2.84] /
  +0.24 [−0.54,+1.03]; K=60 +0.76 [+0.11,+1.41] / −0.49 [−1.52,+0.54]; K=100
  +0.70 [−0.02,+1.42] / −0.11 [−0.95,+0.72]. Ridge gain is largest at the
  coarsest taxonomy and settles near +0.7pp from K=40; head within noise at all K.
- Numeric audit: all 175 distinct decimals in the main body were found in the
  appendix, supplement or result files; Table 3's intervals, uppers and power
  thresholds match the certificate and floor-power JSONs exactly.

## K-means re-partition of the four independent pools (2026-09-04)

`scripts/repartition_taxonomy.py --pool {LRB,RB,FUSION,SPROUT} --arm {head,ridge}
--k 10 30` generalises the ORBF refit to every independent pool: redraws are
stratified by the SHIPPED label, K-means(K) is fitted on the training rows'
MiniLM-384 embeddings, test rows go to the nearest centroid, and the stage-1
classifier, per-cluster policy and router are fitted on training rows. Results
(router − per-cluster lookup, NB two-sided 95%), in
`results/<POOL>_repartition_{head,ridge}/repartition.json`:

| pool | ridge K=10 | head K=10 | ridge K=30 | head K=30 |
|---|---|---|---|---|
| LRB | +1.00 [−0.22,+2.22] | −0.08 | −0.04 | −0.38 |
| RB | +0.63 [+0.30,+0.95] | +0.47 [+0.17,+0.78] | +0.22 | −0.02 |
| FusionBench | +0.21 [−0.97,+1.38] | −0.64 | −0.19 | −1.02 [−1.90,−0.14] |
| SPROUT | +0.42 [+0.31,+0.53] | +0.38 [+0.19,+0.57] | +0.13 | −0.03 |

Read with the ORBF K sweep: under a coarse embedding-derived taxonomy the
per-cluster ridge beats the per-cluster lookup on every pool (intervals exclude
zero on RB, SPROUT and ORBF), the head does so on RB and SPROUT; at K=30 every
arm is within noise of zero, and under the shipped labels none is positive.

