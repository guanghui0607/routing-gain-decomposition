# p1_ft_scale — fine-tuning at 1.5B and 7B on the matched-budget hull, no truncation

Launched 2026-10-25 for a reviewer ("a single 1.5B full fine-tune and one 7B
LoRA configuration is not much evidence"; "a more thorough fine-tuning sweep required").

## Why

- `p1_ft_hull` placed fine-tuning on the matched-budget hull, but only for MiniLM (22M).
- The 1.5B / 7B ladder (Supp. `tab:ft`) reports λ=0 macro only. Its 1.5B grid
  (`routers/finetune_hparam_sweep.py`) used `MAXLEN = 128`, and the ladder used 512. LRB's
  swe-bench queries have a median of 13.6K Qwen tokens, so both runs truncated the inputs, which
  breaks the project's no-truncation rule.

## Design (`scripts/ft_scale.py`, one process = one cell)

- **No truncation.** Inputs are tokenized at full length. A query longer than `--max-chunk` is
  encoded in consecutive chunks and mean-pooled over all of its tokens (no cross-chunk attention).
  Chunked queries are counted in each cell's `tokenization` block. The gradient through a
  chunked query is exact: a no-grad pass gives the pooled embedding, the loss gradient w.r.t. it
  is taken, and each chunk is then re-forwarded and back-propagated with its share.
  LRB census (`scripts/tokstats.py`, Qwen tokenizer): 12.45M tokens in total, 80% of them from
  swe-bench's 500 queries; p50 = 141, p99 = 25.7K, max = 316K; 71 queries exceed 32K.
- **Estimand** = `ft_hull.py`'s: exact-hull residual (MH.decompose hull=True), probe AUC, λ=0 macro.
  Aggregation uses `ft_hull.aggregate` / `paired_differences` (`scripts/merge_cells.py`).
- **Selection** = min val masked BCE on a 15% stratified carve-out of train. Test predictions are
  stored every epoch and the selected epoch's predictions are scored. The per-epoch test AUC is a
  diagnostic only.

| experiment | backbone | arms | splits | recipe |
|---|---|---|---|---|
| B | Qwen2.5-1.5B | `ft` (full), `frozen` | 0–7 + committed 42 | App. ftsweep's val-selected cell: bb lr 5e-6, wd 1e-2, AdamW8bit, head lr 1e-3, 10% warmup + linear decay, ≤4 epochs, patience 1; max-chunk and token budget 8,192 (A10G 24 GB; 337 queries chunked) |
| A | Qwen2.5-7B | `lora` grid lr {5e-5, 1e-4, 2e-4} × r {8, 32} (α = 2r, all linear layers), `frozen` | committed 42, val seed 0 shared by every cell | ≤3 epochs, patience 1; max-chunk 32,768 (L40S 48 GB) |

Smoke tests (worst-case step = the four longest single-chunk queries + the 316K-token query):
1.5B full FT peak 20.5 GiB on A10G; 7B LoRA peak 35.1 GiB on L40S. The first B launch at
16,384 still OOM'd on 4 of 9 boxes after 15–25 min (a full 16K-token micro-batch of
medium-length queries exceeds the smoke's worst case). All 9 B splits were restarted at 8,192,
so every B cell uses the same chunking. The OOM logs are kept in `/root/logs_oom16k` on each box.

## Compute

12 single-GPU boxes (multi-GPU types had no capacity in us-east-1 on 2026-10-25): 9 × g5.4xlarge
(A10G) for B, one split each (the split-42 box also runs the 7B frozen baseline), and 3 ×
g6e (L40S) for A, two LoRA cells each. One A10G came up on an auto-upgraded kernel without
the NVIDIA module. It was fixed with `linux-headers` + `dkms autoinstall` and its split re-run.
Outputs: `s3://YOUR_BUCKET/p1_ft_scale/{out,logs}/`.

## Results

### B: Qwen2.5-1.5B, 9 splits × 3 seeds (`results/merged_3seed.json`)

| arm | residual mean | 95% CI (overlap-corrected) | probe AUC | λ=0 macro |
|---|---:|---:|---:|---:|
| frozen | +0.51 | ≈[−0.72, +1.75] | 0.828 | 68.8 |
| ft | +0.65 | ≈[−0.36, +1.66] | 0.836 | 68.9 |
| **ft − frozen (paired)** | **+0.14** | **[−1.01, +1.28]** | | |

5 of 9 splits favour FT. All 27 FT runs select epoch 0 (4) or 1 (23) on validation.
Full-length inputs raise the *frozen* probe AUC from the truncated runs' 0.80–0.82 to 0.828,
and FT adds 0.008 on top. With seed 0 alone the paired difference read +0.36 [−1.01, +1.73].
Overlap-corrected intervals for the arms were computed from the split sd (n = 9, 0.3/0.7).

### A: Qwen2.5-7B, committed split (single split, no interval)

| cell | val BCE ep0/1/2 | probe AUC | λ=0 macro | residual |
|---|---|---:|---:|---:|
| lr 5e-5, r 8 | 0.498 / 0.479 / 0.480 | 0.836 | 67.8 | +1.12 |
| lr 5e-5, r 32 | 0.494 / 0.4765 / 0.485 | 0.837 | 68.2 | +1.38 |
| **lr 1e-4, r 8** (val-selected) | 0.496 / **0.4762** / 0.483 | 0.836 | 68.4 | +1.69 |
| lr 1e-4, r 32 | 0.490 / 0.488 / 0.491 | 0.837 | 68.2 | +1.01 |
| lr 2e-4, r 8 | 0.494 / 0.482 / 0.493 | 0.838 | 68.0 | +0.80 |
| lr 2e-4, r 32 | 0.498 / 0.489 / 0.494 | 0.836 | 67.7 | −0.23 |
| frozen | — | 0.827 | 66.2 | −0.40 |

Every cell peaks at epoch 1, after which validation loss rises. The val-selected cell has the
highest residual of the six, so the selection does not favour the paper's conclusion. On the committed
split, 1.5B frozen reads +1.90 and 1.5B FT +1.48, so the single-split spread is about ±1pp.
Extra seeds of the selected cell: (pending).

Bookkeeping: the 7B frozen cell first overwrote the 1.5B frozen split-42 file (same tag). It is now
`q7b_frozen_split_42_seed_0`, and the 1.5B cell was re-run (`q1.5b_frozen_split_42_seed_0`,
identical: +1.901 vs +1.9005). Tags now carry the backbone.

---

## post-review runs, 2026-10-27/28 (a reviewer

Pre-registration: `ANALYSIS_PLAN_20261027.md` (estimand, CI, selection and convergence rules, written
before the corresponding test numbers were read; amendments are time-stamped there).
Analysis: `scripts/analyze_20261028.py` → `results/analysis_20261028.json`. Cell JSONs:
`results/postreview_20261027/` (npz predictions on `s3://<bucket>/p1_ft_scale/out/`).

**Common protocol.** LRB pool; stratified 70/30 redraws `--split-seed 0..4` plus the committed split 42;
validation carve-out of train (`--val-seed 0` for every 7B/14B cell); full-length inputs, chunk-pooled
(no truncation); epoch selected by minimum validation BCE. Residual = router minus train-selected task
policy on the fixed-budget hull at the router's raw λ points, median over budgets with gain ≥ 1pp
(`summary.resid`). Arm comparison per split = median over the λ values both arms retain of the
difference of seed-averaged residuals; across splits mean and Nadeau–Bengio 95% CI
(n_test/n_train = 3734/8714, t₅). Within-task AUC = mean AUC over (task, model) cells with ≥ 30 test
queries and ≥ 5 of each class (116 cells on LRB), the definition behind the paper's 0.622.

| exp | what | config | hardware |
|---|---|---|---|
| A | 7B LoRA vs frozen, 3 seeds | Qwen2.5-7B, LoRA r 8, lr 1e-4 (6-cell grid, split-42 validation), ≤3 epochs, patience 1; frozen head ≤20 epochs, patience 4; token budget/max chunk 32,768 | seed 0: L40S; seed 1: L40S; seed 2: H100 (hardware mix disclosed) |
| B | 14B LoRA vs frozen | Qwen2.5-14B, LoRA r 8; lr check {5e-5, 1e-4, 2e-4} on split 42 → 5e-5 by validation BCE (0.47877 < 0.48148 < 0.48364); main runs repeated at 5e-5 | lr 1e-4 runs, grid and split-42 5e-5: A100; splits 0–4 at 5e-5: H100 |
| C | listwise objective | Qwen2.5-1.5B full FT and frozen, `--objective bce_listwise` (BCE + n_models × listwise CE on queries neither all-right nor all-wrong); one untuned weight | A10G / L40S |
| D | query × model-descriptor cross-encoder (`scripts/xenc.py`) | Qwen2.5-1.5B + LoRA r 16, descriptor = name + price rank + $/1K placed before the query, ≤2 epochs; lr grid on split 42 → 1e-4 | H100 |
| E | larger cross-encoder with a capability descriptor (`scripts/xenc_kv.py`, in progress) | query first, one descriptor suffix per model attending to the query's KV cache; descriptor adds the model's per-dataset train accuracy; Qwen2.5-7B and 1.5B | H100/H200 |
| T | trend runs (Q2) | 1.5B full FT ≤6 epochs and 7B LoRA ≤5 epochs on split 42, `--no-early-stop`, per-epoch within-task AUC and residual (selection unchanged) | A10G / H100 |

Software: torch 2.7.0+cu128, transformers 4.57.6, peft 0.21.2 (all A–D, T). peft imports the DLAMI's
transformer_engine, which needs pip's cuDNN on `LD_LIBRARY_PATH` (set in `scripts/ec2/ft_gpuq.sh`).

### Results (pre-registered estimand)

| comparison | paired | unpaired | positive splits |
|---|---|---|---|
| A: 7B LoRA − 7B frozen (3 seeds × 6 splits) | +1.23 [−1.74, +4.20] | +0.81 [−1.73, +3.36] | 5/6 |
| B: 14B LoRA (lr 5e-5) − 14B frozen | +1.24 [−0.90, +3.39] | +1.32 [−1.23, +3.86] | 5/6 |
| (B at lr 1e-4, superseded by the validation-selected lr) | +1.06 [−0.50, +2.61] | +1.25 [−0.30, +2.80] | 6/6 |
| 1.5B full FT − 1.5B frozen (same 6 splits) | +0.05 [−0.83, +0.92] | +0.03 [−1.39, +1.45] | 4/6 |
| C: 1.5B FT listwise − FT bce | −1.68 [−3.33, −0.03] | −1.76 [−3.41, −0.11] | 0/6 |
| C: 1.5B frozen listwise − frozen bce | −1.03 [−2.99, +0.94] | −0.99 [−2.50, +0.51] | 0/6 |

Residual vs the task policy (mean over seeds, 6 splits): 1.5B frozen +0.84, FT +0.88; 7B frozen −0.06,
LoRA +0.75; 14B frozen −0.22, LoRA (lr 5e-5) +1.10. Within-task AUC (test): 7B frozen 0.640 → LoRA 0.671
(+0.027 [+0.013, +0.041], 5 splits); 14B frozen 0.641 → LoRA 0.668 at lr 1e-4 (+0.027 [+0.010, +0.044]),
0.663 at lr 5e-5. Trend (split 42, within-task AUC / validation BCE by epoch): 1.5B FT 0.609/0.503,
**0.637/0.491** (selected), 0.633/0.506, 0.642/0.514, 0.642/0.567, 0.639/0.613; 7B LoRA 0.602/0.507,
**0.643/0.489** (selected), 0.637/0.504, 0.649/0.509, 0.649/0.531.

### Known issues and what was done

- **Convergence rule: added 2026-10-28 ~16:00 HKT, WITHDRAWN ~16:30 HKT** (ANALYSIS_PLAN, "Correction to the
  convergence rule"). The rule said: repeat any run whose selected epoch is the last one allowed, with
  `--max-epochs 6 --patience 1 --tag-suffix _ep6`, and let the repeat replace the cell. It flagged B splits 2 and 4 and
  A split 4 seed 2.
  - It was withdrawn for two reasons.
    - `ft_scale.py` decays the lr linearly to 0, so a last-epoch minimum is the expected annealing effect, not
      evidence of under-training.
    - A 6-epoch repeat changes the whole lr schedule, so it would mix configurations inside A/B.
  - The three `_ep6` repeats were stopped about 20 minutes after launch and produced no cell. Verified 2026-10-31: no
    A/B `_ep6` file exists locally or in `s3://…/p1_ft_scale/out/`.
  - A and B stay on the pre-registered 3-epoch protocol, and the A and B rows above are final.
  - Convergence is assessed by trend runs instead: 7B LoRA and 14B LoRA bottom out at epoch 1. (The earlier line here,
    "Running; A and B rows above will be updated", was stale and is superseded.)
  - G6 (2026-10-30) follows the corrected logic: a separate, all-split re-run with its own pre-registered decision rule,
    not a per-cell replacement.
- **D was flagged as unconverged and is not used.** All 7 D cells (grid and splits) selected their last epoch of a
  2-epoch cap, with validation still falling by 0.02–0.03. By the correction above, this alone does not establish
  under-training. D stays out of the evidence because E supersedes it. The numbers it produced (xenc − frozen
  −1.42 [−3.32, +0.48], 0/4 splits; within-task AUC 0.653) are not used.
- **Hardware mix** inside A and B (L40S / A100 / H100) is disclosed; seeds and splits are not otherwise
  confounded with hardware.
- **Incidents, no effect on reported numbers:** the account's weekly SSM patch association rebooted every
  box on 2026-10-27 15:36–15:50 HKT and killed all running jobs (relaunched from scratch); on SXM boxes
  the patch upgraded `nvidia-fabricmanager` past the driver (CUDA error 802; pinned to 580.126.09); an
  environment clash between the ft stack (transformers 4.x) and the PROTEUS stack (5.16.1) on one box
  (fixed with a venv, `scripts/ec2/venv_check.sh`); jobs launched as un-redirected SSM subshells were
  killed at the 1 h SSM timeout (launchers now detach with `setsid` and full redirection).
