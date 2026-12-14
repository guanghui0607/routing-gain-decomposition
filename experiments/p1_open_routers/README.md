# p1_open_routers — open-source routers under the primary 8×3 protocol

Plan, rules and amendments: `PLAN.md` (pre-registered 2026-10-30). Driver: `scripts/open_router_8x3.py`. Adapters:
`scripts/adapters/`. NB summary: `scripts/summarize.py` → `results/summary_nb.json`. Runs: CPU worker
<instance-id>, one venv per router (/opt/or_<name>/venv).

## Results (router − out-of-split predicted-task lookup, exact mixing hull, pp; NB-corrected 95%, 8 splits)
Gain ≥ 1pp aggregate. The all-budget aggregate is identical except RB `saverouter_taskonly` (−0.43
[−0.81, −0.04]) and RB `saverouter_dense` (−0.60 [−0.86, −0.34]).

| router | LRB | neg. splits | RB | neg. splits |
|---|---|---|---|---|
| CARROT kNN (official) | −2.16 [−3.43, −0.90] | 8/8 | −0.36 [−0.62, −0.10] | 8/8 |
| SaveRouter, full supervision (official; TF-IDF residual) | **+1.15 [+0.02, +2.27]** | 0/8 | −0.01 [−0.24, +0.23] | 5/8 |
| SaveRouter, dense MiniLM residual (pre-registered ablation) | **+1.15 [+0.52, +1.77]** | 0/8 | −0.59 [−0.79, −0.38] | 8/8 |
| SaveRouter, task-only arm ("w/o query residual") | −0.22 [−0.88, +0.44] | 6/8 | −2.79 [−3.19, −2.39] | 8/8 |

The remaining routers (NB 95%, † = all-budget aggregate, used when < 8 splits have a ≥ 1pp budget) are below.
ORBIT methods are third-party re-implementations (commit 7f3e770; the official EquiRouter and OmniRouter repos
return 404), 1 seed per split, ORBIT defaults.

| router | LRB | RB |
|---|---|---|
| EmbedLLM (LLMRouterBench adaptor) | +0.30 [−1.49, +2.09] | −0.58 [−1.22, +0.07] |
| GraphRouter (LLMRouterBench adaptor; LRB at 2× epochs, see below) | −4.27 [−6.68, −1.86]† | −4.78 [−5.55, −4.02] |
| Causal RM-Softmax (ORBIT) | +0.58 [−1.08, +2.24] | +0.14 [−0.07, +0.34]† |
| OmniRouter (ORBIT) | +0.32 [−1.05, +1.70] | −0.48 [−1.13, +0.16] |
| UniRoute (ORBIT) | −1.21 [−3.50, +1.08] | −0.02 [−0.28, +0.24] |
| EquiRouter (ORBIT) | −4.29 [−6.53, −2.05]† | −1.80 [−3.30, −0.30]† |
| RouteFM (ORBIT, released checkpoint, BGE encoder) | −7.61 [−8.78, −6.44]† | −2.61 [−3.55, −1.68]† |

GraphRouter LRB: the 2× epoch convergence run (`graphrouter_ep2x`, 8/8 splits) replaces the default-epoch −5.06
[−6.14, −3.98]†. RB EmbedLLM / GraphRouter come from `predicted_task_hull_RB.json` under
`results/RB/predicted_task_hull/{embedllm,graphrouter}/` (RB GraphRouter is not yet in `summary_nb.json`; do not
regenerate that file locally, the local ORBIT LRB hull files are partial).

None of these beats the lookup. Of 10 open routers, only SaveRouter does, and only on LRB. MODEL-SAT (LRB only,
below): +0.36 [−0.91, +1.64], 2/8 negative (post-review RESULTS.md §7c).

## SaveRouter audits (pre-registered, PLAN.md amendment 2)
- **Duplicates.** Test queries with an exact normalized-text duplicate in training: 0.013% on LRB, 0.058% on
  RB. The λ = 0 gain of `saverouter` over `saverouter_taskonly` is +0.82pp on LRB, and +0.82pp of that is on
  NON-duplicate rows. So it is not a duplicate effect. (RB: −0.07, also on non-duplicate rows.)
- **Features.** With the residual on dense MiniLM features instead of TF-IDF, the LRB gain is unchanged (+1.15)
  and tighter. The gain is not lexical-specific.

**Reading.** On LRB, SaveRouter's estimator beats the predicted-task lookup by about +1.15pp, which is about 6%
of LRB's 19.6pp within-task room. The pre-registered rule (NB lower bound > 0) is met, robust to the feature
choice, and the effect is not driven by duplicates. On RB it does not beat the lookup.

What differs from our earlier dense routers on the same embeddings is the estimator structure. One example: our
per-task ridge was −0.29 [−1.49, +0.90] on LRB. SaveRouter instead uses:
- shrunk task-group means as the base;
- one residual ridge per model, fitted on (outcome − group mean) and POOLED across all tasks, with α = 200;
- the residual amplified by γ = 2.

This is consistent with ORBF, where a per-cluster ridge recovered +0.7 to +1.5pp. A small, real query-level
gain exists on LRB for a well-regularized pooled residual. It is about 6% of the room, and it is absent on RB.

## MODEL-SAT (DESIGN_20261031.md E1 + Review 1 amendments) — GPU, LRB only, 1 seed per split
Driver: `scripts/modelsat_8x3.py` (GPU side; routerdc_8x3.py precedent). Per split it writes the method's data files (FIT = training
rows minus a stratified 10% carve-out, seed = split seed), runs the pinned LLMRouterBench `baselines/MODEL-SAT/model_sat_train.py`
(commit 0b81ba3) unchanged via `deepspeed --num_gpus 8` with the train.sh hyperparameters, keeps only the best checkpoint by
carve-out macro over tasks of the argmax model's is_correct_sc (their `overall_sc`, recomputed exactly), scores the test rows
with our own loader, and writes `predictions/split_<s>_head_0.npz` (output = P("Yes"), float32 softmax).
- The wrapper only observes: their print (eval blocks, skipped batches, deleting non-best checkpoints), the save call, tqdm.write
  timestamps, and the eval `all_gather_object` (records their per-item P(Yes) for the gate). It changes no numbers.
- Our loader casts the rebuilt CompositeModel with `.bfloat16()`, as DeepSpeed's bf16 engine does. This cast also converts the
  rotary `inv_freq` buffers. Without it, P(Yes) differs by about 0.01. With it, the gate passes bit-exactly (smoke: 392/392 items).
- Truncation (our pre-registered deviation; the method code itself has no limit): a query longer than 2,048 Qwen2.5 tokens keeps
  its first 1,536 + last 512 tokens. This hits 532/12,448 rows (4.27%): swe-bench 98.8%, arenahard 2.5%, hle 0.8%, gpqa 0.5%,
  all other tasks 0%.
- Boxes: `/opt/dlami/nvme/msat` (venv with torch 2.4.0+cu121, transformers 4.46.1, deepspeed 0.15.0, sentence-transformers 4.0.1;
  `queue.sh` claims each split in `s3://YOUR_BUCKET/p1_open_routers/modelsat/claims/`).
- Outputs: `s3://YOUR_BUCKET/p1_open_routers/results/LRB/predictions/modelsat/`, logs under `.../results/LRB/logs/modelsat/`.
- Comparator, on the CPU worker: `predicted_task_hull.py --pool LRB --draws <n> --head-seeds 1 --prediction-root
  results/LRB/predictions/modelsat --out-dir results/LRB/predicted_task_hull/modelsat`, then `summarize.py`.

### MODEL-SAT run log (2026-10-31/11-01)
- Splits 1002, 1003, 1004 (H200) and 1007, 1008 (old-p5 H100 / h200c H200) finished.
- Splits 1001 (old-p5), 1005 (p5new) and 1006 (p5), all on 8×H100 80GB, crashed with CUDA out of memory 20–45 min into
  training. The process was at about 77–78 GB and tried to allocate 2.38 GB more. The smoke test had warned of about 1 GB
  headroom on H100. These crashes produced no output.
- The three splits were re-run on 8×H200 141GB (h200a, h200b, p5en), started 2026-11-01 01:25 UTC.
- Method settings are unchanged; hardware is recorded per split in `modelsat_split_<s>.json`.
- **T10 truncation sensitivity (split 1001, 6,144-token cut, H200):** router − lookup +0.89pp vs +1.34pp at the main 2,048 cut
  (λ = 0 macro 68.08 vs 68.24). The difference is −0.45pp, within run-to-run noise, so the cut does not drive the MODEL-SAT result.
