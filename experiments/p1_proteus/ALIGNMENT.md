# PROTEUS source-alignment attempt — 2026-10-26

This is a **new unofficial attempt**, not a successful reproduction. The existing
`scripts/proteus.py`, historical runs, and `results/merged.json` are preserved.
There are no new benchmark accuracy results from this implementation yet.

Source: [PROTEUS v3](https://arxiv.org/html/2601.19402v3), §§2–3.1.
The user-provided LLMRouter repository was checked at
`c65ee0122bc9e84f71d571fcdec4a948481b6e88`; its current main tree/text files contain
no PROTEUS implementation. This does not establish absence of code everywhere.

## Confirmed corrections

| Item | Historical implementation | New attempt |
|---|---|---|
| Eq. 4 cost normalization | Static min–max | Training-only percentile-bound EMA, frozen at evaluation |
| Eq. 2 vs Eq. 4 costs | Same normalized costs in both | Separate routing-cost scale and normalized reward costs; literal-dollar Eq. 2 default |
| Per-model boost b | Fixed train accuracy in the latest script | Trainable parameter; update mechanism explicitly disclosed |
| Initial γ | Comment says 3; −0.4055 yields about 4.4 | Inverse-sigmoid initialization gives exactly 3 |
| Beta concentration | softplus +1 excludes α/β below 1 | softplus +numerical epsilon |
| RB evaluation split | Outer 70/30 with inner validation carve-out | `paper` profile: query-level 70/15/15; original split IDs unavailable |
| SPROUT evaluation split | Official validation discarded, train+test redrawn | `paper` profile: all official train/validation/test rows, prompts joined by key |
| Accuracy targets | Rescaled to various attainable bands | RB [.85,.91], SPROUT [.85,.95] from the paper |
| Encoder training | Frozen after supervised stage | Frozen and joint modes explicitly available, neither asserted as source-confirmed |
| Checkpoint diagnostics | Limited τ→μ inspection | Validation-only checks at λ=1 and training λ, micro SLA and macro accuracy |
| Historical artifacts | Potential filename reuse | New `aligned_<protocol>_<pool>_split_<s>_seed_<h>` directory; refuse overwrite |

PPO defaults documented by the paper: AdamW lr 3e−4, batch 32, 10,000 steps,
gradient norm clip 1, dual rate .4, update every 5 batches, inference λ=1.
Both evaluation profiles retain these defaults and the fixed paper target range.

## Remaining fidelity limits — must accompany any reported result

1. The paper calls b and γ learned but does not specify how they receive gradients
   through deterministic model argmax. This implementation uses an **explicit
   softmax reward surrogate**, inherited in spirit from the first attempt. This
   is not an original-paper claim or a proof of full optimizer equivalence.
2. EMA decay .95, 5th/95th percentiles, initialization on training model costs,
   and updates from selected training costs are choices the source does not give.
3. The text specifies costs in dollars in Eq. 2, and EMA-normalized costs in
   Eq. 4. We default to literal dollars for routing. `train_minmax` and
   `reward_bounds` are explicit scaling sensitivities, not invisible changes.
4. Frozen vs joint encoder optimization is unreported. Joint mode uses a
   supervised BCE auxiliary weight (default 1), encoder lr 2e−5, and dropout-free
   PPO features. These are disclosed choices, not a confirmed training recipe.
5. Gate form, session length 50, PPO epochs 4, entropy/critic coefficients,
   boost initialization at train-mean correctness, stage-1 epochs and pooling,
   and inference at the Beta mean are unreported details. Gradient checkpointing
   is enabled for memory; it is not intended to change the mathematical model.
6. RB original split IDs/preprocessing and the paper's exact accuracy aggregation
   cannot be reconstructed from its description. We save query-average SLA
   accuracy and task-macro accuracy separately. Repeated paper-profile splits
   are not its released original split.
7. The released SPROUT substrate has 13 models, not the paper's described 14.
   o3-mini outcome records cannot be invented. Official validation inputs are
   recovered from the existing parquet files using keys, not positional guesses.
8. Missing outcomes use masked supervised BCE but zero outcome for RL/evaluation,
   matching the old local convention. Missing counts are disclosed by split.
9. Validation checkpoint selection minimizes mean SLA shortfall at λ=1, then
   average cost; original checkpoint selection is not given. All 10K steps still
   execute. Test labels never choose a checkpoint or a target range.

These limits prevent reporting the result as an official PROTEUS head-to-head
without further validation. Aligning described components does not guarantee
the reported near-oracle accuracy.

## Verification and use

Read-only substrate/protocol checks (no encoder or training):

```bash
python3 \
  experiments/p1_proteus/scripts/proteus_aligned.py --pool RB --preflight
python3 \
  experiments/p1_proteus/scripts/proteus_aligned.py --pool SPROUT --preflight
```

Synthetic CPU unit tests (no model download):

```bash
python3 \
  experiments/p1_proteus/scripts/test_proteus_aligned.py
```

Checks executed successfully on 2026-10-26: 10 synthetic unit tests, and both
paper-profile substrate preflights. RB has 25,265 train / 5,414 validation /
5,414 test queries and 11 models. SPROUT restores 30,968 / 6,636 / 6,637 official
queries and 13 released models. Both have zero missing outcome cells in this
substrate. These checks are **not GPU smoke tests or benchmark training results**.

CUDA worker example; **not launched by this change**:

```bash
python experiments/p1_proteus/scripts/proteus_aligned.py \
  --pool RB --protocol paper --split-seed 1001 --seed 0 \
  --encoder-mode joint --routing-cost-scale raw \
  --out-dir /opt/proteus-aligned/results
```

Start with a validation-only pilot checking cost scales, EMA settings and encoder
modes. Require healthy prediction heads and a noncollapsed target response at
λ=1 before expanding. SPROUT's `paper` profile keeps official splits fixed, so
replication there varies training seeds, not `split-seed`. RB paper-like query
splits and the `matched` profiles can vary split seeds. Do not choose
configurations by test accuracy. The `matched` profile uses the historical
decomposition substrate and keeps that analysis distinct from the paper-like split.

## Selection protocol for the v7+ runs (fixed 2026-10-27, before reading v7 test numbers)

Substrate: `RB_PAPER` (original RouterBench 0-shot release, fractional scores; its statistics
match PROTEUS Table 2) with the paper's 70/15/15 split, and SPROUT official splits (13 released
models; the paper's o3-mini is not in the release). Paper τ ranges and hyperparameters.

Unreported details now set explicitly, each found by a failure on a synthetic or real check:
standardized query embedding as policy input (without it a trivial τ-tracking reward is not
learned in 10K steps), τ normalized to [0,1], Eq. 4 EMA bounds over all candidate model costs
(selected-only bounds collapse once the policy concentrates), and the transformers≥5 fp32 cast.

Variants tried at v7: reward signal {predicted p_{m*}(x) (Eq. 3/4 literal), outcomes} × Eq. 2
cost scale {raw dollars, train min-max}. The configuration carried forward is chosen on
**validation only**, by the paper's own adaptability metrics in this order: τ–μ correlation of
the Beta mean, then floor compliance, then mean cost. Every variant tried (v1–v7) is reported.
The carried-forward configuration then runs on 8 RB_PAPER split seeds and 3 SPROUT training seeds,
and is decomposed against the train-selected task policy on the same substrate. A faithful
implementation that cannot meet the paper's floors is a reportable outcome, not a reason to
change the target range after the fact.

### v7 outcome and amendment (2026-10-27 ~16:00 HKT, before any v8 number)

On RB_PAPER split 1001 every v7 variant failed the validation criteria (τ–μ correlation ≈ −0.99
with μ range ≤ 0.03; floor compliance 0). Diagnostic on the same cached stage-1 head (test):
argmax-p routing 78.3% = best single 78.2%; head + cost sweep at ≤ $0.40/1K 69.0%; the
reachable-set bound (per query, the best true outcome among models any μ ∈ [0,1] can select under
the learned b, γ) is 80.7–85.2% across the four variants, below the paper's τ floor of 0.85 and
its reported 90.1% at $0.33/1K. Mean predicted p of the chosen model exceeds its true accuracy by
only ~4–5pp (82.1 vs 78.3), so reporting predicted accuracy would not explain 90.1%.
Interpretation: the paper's τ range is infeasible for this head; the dual then saturates for
every τ and the policy maximizes accuracy everywhere, which is the observed collapse.

Amendment: v8 keeps every v7 setting but uses the feasible, train/validation-derived τ range
(`--tau-range auto`), the only change that lets the method's τ-conditioning operate on this
substrate. Same validation selection order as above. This is a disclosed deviation from the paper.

### v8 outcome and v9 amendment (2026-10-28 ~10:30 HKT, before any v9 number)

v8 (feasible τ range) on validation: μ now varies with τ (range 0.16–0.81) but accuracy and cost
barely move (≈68%, ≈$0.2/1K) because the learned boost absorbed cost preference: b is strongly
negative for the expensive models (claude-v1/v2, GPT-4) and positive for cheap ones, so no μ can
select an expensive model (the failure first seen on the synthetic check). The paper defines b as a
quality boost ("certain models have consistent quality advantages that should be weighted when μ
favors quality"). v9 therefore tests (i) b fixed at per-model training accuracy (`--boost-mode
fixed_train_acc`) and (ii) b learned from the quality term only (`--boost-objective quality`),
keeping every v8 setting. Same validation selection order.

### Head sensitivity (fixed 2026-10-28 ~10:50 HKT, before any number): `scripts/head_sensitivity.py`
Variants of the unreported stage-1 recipe on RB_PAPER split 1001: baseline; first-512-token
truncation (labeled); encoder lr 5e-5; 1e-4; 6 epochs patience 2; DeBERTa-v3-base; CLS pooling.
The "head cannot support 90.1%" reading stands if every variant's test argmax-p accuracy stays
≲ 80% and every reachable-set bound stays < 90.1%; otherwise PROTEUS is redone on the best head.

### Paper-faithful configuration (fixed 2026-10-28 ~11:30 HKT, before any number from it)

v8/v9 departed from the paper (feasible τ range, fixed boost) to probe why the policy fails. The
reported head-to-head instead uses the paper's settings wherever the paper states them:
RB_PAPER (original RouterBench 0-shot, fractional scores, 70/15/15) and SPROUT official splits
(13 released models; o3-mini outcomes are not public, the one unavoidable data difference); the
paper's τ ranges; learned b and γ; Eq. 2 costs in dollars; λ injected raw, λ = 1 at inference;
η = 0.4 every 5 batches; batch 32; 10K steps; AdamW 3e-4; session-sampled τ. Encoder trained
jointly during RL (`--encoder-mode joint`): the paper's "10K steps, roughly 4 hours per dataset on
one A100" is only consistent with per-step encoder updates. Eq. 4 is ambiguous between the head's
predicted p_{m*}(x) and the observed outcome; both readings are run and both reported (no selection
on test). Unspecified details keep the earlier choices (standardized z input, normalized τ input,
candidate-cost EMA). Runs: RB_PAPER split seeds 1001–1008 × 2 readings; SPROUT training seeds 0–2 × 2.
Per run, on test: accuracy and cost per τ, floor compliance, τ–μ correlation, and the matched-budget
residual against the train-selected task policy on the same substrate.

### Leakage diagnostic runs (fixed 2026-10-29 ~17:22 HKT, before any number from them)

**What had been seen.** The CPU replay already reproduces Table 2's range: with P := Y, Eq. 2 gives 90.7–91.2%
at $0.18–0.36/1K.

**Question.** Does our full PROTEUS pipeline reproduce the paper's whole pattern when Eq. 2 is scored with
the true outcomes? The paper reports τ–μ correlation 0.973, 100% floor compliance, and tiers of
88.8/90.4/91.3% at $0.20/0.29/0.50.

**Runs.** `proteus_aligned.py --score-with outcomes` (tag suffix _scoreY_LEAK).
- Same arguments as the paper-faithful set, with one change: `--encoder-mode frozen`. The diagnostic
  replaces the head's predictions in Eq. 2, so joint training is moot.
- RB_PAPER split seeds 1001, 1002, 1003 × reward readings {predicted, outcome}, seed 0.

**Reported for every run.** Test per-τ accuracy and cost, floor compliance, and the τ–μ correlation.

**Interpretation, fixed now.** If these runs match the paper's pattern while the predicted-p runs collapse,
the paper's RouterBench numbers are consistent with outcome labels used at inference. They are never
reported as a router result.

### In-sample hypothesis test (fixed 2026-10-30 ~10:23 HKT, before any number from it)

**What had been seen.** Outcome-scored Eq. 2 reproduces the paper's accuracy/cost range but gives a NEGATIVE
τ–μ correlation; the paper reports +0.973.

**Alternative explanation.** The paper evaluated in-sample: a split overlap, or test equal to train.
Predicted-p routing then keeps the honest sign (μ↑ → quality↑) and can reach high accuracy on rows the head
was fit on.

**Test.**
- Retrain the paper-faithful stage-1 head on RB_PAPER split 1001 and cache its predictions for all rows.
- Then, on train rows vs test rows:
  - argmax-p accuracy;
  - Eq. 2 with PREDICTED p: b = train accuracy, γ = 3, min-max cost, μ swept 0..1. Report accuracy, cost
    and the sign of d(accuracy)/dμ.

**Interpretation, fixed now.**
- If train rows reach ≈ 88–91% at ≈ $0.2–0.5/1K with accuracy rising in μ, in-sample evaluation explains
  both the level and the sign.
- If train rows stay ≲ 82%, in-sample evaluation is ruled out.

### Overfit-head hypothesis test (fixed 2026-10-30 ~11:10 HKT, before any number from it)

**Hypothesis.** The paper's head was trained without early stopping, memorised its training rows, and was
evaluated on them. That could give both ~90% and the paper's positive τ–μ sign under predicted-p scoring.

**Test.**
- The same stage-1 head as the paper-faithful one, but `--stage1-no-early-stop --stage1-epochs 20` (last
  state kept). RB_PAPER split 1001.
- Then the same replay as the in-sample test (`diagnostics/insample_replay.py`) on train rows and test rows.

**Interpretation, fixed now.**
- If train rows reach ≈ 88–91% at ≈ $0.2–0.5/1K with corr(μ, accuracy) > 0, the paper's numbers are
  consistent with evaluating an overfit head on its training data.
- If not, this route is ruled out too.

**Result (2026-10-30).** Train rows 87.3–88.4% at $0.22–0.41/1K, corr(μ, accuracy) +0.771 → consistent with
the hypothesis at the low edge of "≈ 88–91%". Test rows 62–67% at the same cost. One split; see README.

### Learned τ-policy on training rows (fixed 2026-10-30, before any number from it)

**Question.** Does the LEARNED τ-conditioned policy of the overfit-head run (RB_PAPER split 1001, 20-epoch
stage 1 with no early stop) reproduce the paper's full pattern when evaluated on its own training rows? On test
rows it gives corr(τ, μ) −0.986 and 71–72% accuracy.

**Test.** `scripts/diagnostics/train_tau_replay.py`.
- Load the saved policy and cost normalizer (`checkpoint.pt`) and the stage-1 cache (Z, logits). Run the
  pipeline's own `evaluate()` over the same 13 τ values, at the run's inference λ.
- Reproduction gate: the test rows must reproduce the saved `test_per_tau` (micro, cost and μ_mean to 1e-4),
  or nothing is reported.

**Interpretation, fixed now.**
- If train rows give corr(τ, μ) > 0 AND ≈ 88–91% accuracy at ≈ $0.2–0.5/1K with the floor met on most τ, the
  paper's full pattern (level, cost, sign, floor) is consistent with evaluating an overfit head's policy on its
  training data.
- If corr(τ, μ) ≤ 0, the paper's τ–μ sign is reproduced by no mechanism we tested.
- Anything in between is reported as partial, criterion by criterion.

**Result (2026-10-30).** Gate passed (test rows reproduce the saved test_per_tau, max abs diff 0). Train rows
(n = 25,548): accuracy 89.23–89.25% (meets the level), cost $1.10–1.32/1K (misses $0.2–0.5), floor met on 9/13 τ
(partial), corr(τ, μ) −0.988 (misses). By the rule: the paper's τ–μ sign is reproduced by no mechanism we tested.

**RETRACTED (2026-10-30).** The result above came from a stage 2 trained for 50 PPO steps (the launch used
`--steps 50`; the paper uses 10,000), so it does not test a learned policy. Withdrawn. The same pre-registered test
is re-run on a 10,000-step stage 2 trained from the same cached head; the rule above applies unchanged.

**10,000-step re-run (2026-10-30), same pre-registered test.** Gate passed (diff 0). Train rows: 87.7–88.0%
(meets the level, low edge), $0.33–0.36/1K (meets the cost), floor met on 6/13 τ (misses "most"), corr(τ, μ)
−1.000 (misses). Test rows: 66.5–66.8% at the same cost, 0/13. By the rule: PARTIAL. In-sample evaluation of an
overfit head gives the paper's level and cost, but not its sign or floor compliance.

### Reward-optimal μ*(τ) under Eq. 4 (fixed 2026-10-30, before any number from it)

**Question.** Is the negative τ–μ slope a property of the paper's objective, or a PPO / implementation failure?

**Test.** `scripts/diagnostics/mu_star.py`. No policy is involved.
- For each of the 13 τ, grid μ ∈ {0, 0.01, …, 1} applied to every query. Score with Eq. 2 using the 10K run's
  learned b, γ and the raw-dollar scoring costs. Compute the mean Eq. 4 reward with the run's reward normalizer.
- μ*(τ) = the argmax of that mean reward.
- Variants: reward on predicted p (as trained) and on true outcomes; λ ∈ {0, 1 (inference), final training λ};
  train rows and test rows.

**Interpretation, fixed now.**
- If μ*(τ) increases with τ (corr > 0) in the as-trained variant (predicted p, train rows) while the learned policy
  decreases, PPO or our implementation fails to learn the objective. That is a fixable discrepancy on our side,
  and it must be fixed before any PROTEUS claim.
- If μ*(τ) is flat or decreasing, the paper's Eq. 4 as we read it does not imply a positive τ–μ correlation, and
  its +0.973 needs a different objective or reading.

**Result (2026-10-30).** μ*(τ) decreases with τ in all 12 variants (corr −0.46 to −0.99). PPO learned the
objective; the negative sign is a property of the objective as trained, not a training failure. The reason: in
this run, accuracy and cost both FALL with μ (train rows, μ 0 → 1: 89.3% → 87.5%, $0.90 → $0.32/1K), because the
learned boost b moved toward cheap models. μ therefore acts as a cost-saving knob, and τ ↑ → μ ↓ means "stricter
target → more accuracy and more spend", which is the behaviour the paper describes. The sign of corr(τ, μ)
depends on what b learns, which the paper does not specify, so it is NOT a valid replication criterion.

### Replication on splits 1002 and 1003 (fixed 2026-10-30, before any number from them)
Same overfit recipe (20 epochs, no early stop, 10,000 PPO steps), then `train_tau_replay.py` and `mu_star.py`.

Criteria on TRAIN rows. The behavioural ones (c) and (d) are POST HOC: they were added after split 1001 showed
that the sign of μ depends on b.
- (a) 88–91% accuracy.
- (b) $0.2–0.5/1K.
- (c) corr(τ, accuracy) > 0.
- (d) corr(τ, cost) > 0.
- (e) floor met on most τ.

Reported per split, criterion by criterion, together with test-row accuracy.

### b fixed to training accuracy (fixed 2026-10-30, before any number from it)
Split 1001 with the same cached overfit head and 10,000 PPO steps, but `--boost-mode fixed_train_acc`, so that b
keeps its meaning as each model's training accuracy. Prediction from the "sign depends on b" explanation: with b
accuracy-like, a higher μ raises accuracy and cost, and corr(τ, μ) > 0. If corr(τ, μ) ≤ 0 with fixed b, the
explanation is wrong.

**Result (2026-10-30).** With b fixed to training accuracy, the policy collapses to μ ≈ 0.005–0.009 at every τ
(train rows 89.25–89.26%, $0.95–0.97/1K, floor 9/13). The reward-optimal μ* is 0 for every τ. With raw-dollar
scoring costs the cost term of Eq. 2 is negligible, so any μ > 0 only adds the prior boost, which lowers
in-sample accuracy. corr(τ, μ) −0.966 on near-zero μ. **By the rule, the "sign depends on b" explanation is
REJECTED.** The paper's positive τ–μ correlation is reproduced by no variant we ran. The one fact that stands from
the learned-b run is behavioural: there, a stricter τ bought more accuracy for more money.

### Joint-encoder overfit run (fixed 2026-10-30, before any number from it)
The paper's setting is a joint encoder (encoder updated during stage 2); our overfit tests so far used a frozen
encoder. Run: RB_PAPER split 1001, the paper-faithful joint arguments (reward on predicted p), plus
`--stage1-epochs 20 --stage1-no-early-stop` and `--eval-train-rows`. The final policy is evaluated with the
pipeline's `evaluate()` on both test and TRAINING rows.

Criteria on training rows, the same as before: (a) 88–91% accuracy, (b) $0.2–0.5/1K, (c) corr(τ, μ) > 0 (the
paper's own statistic), (d) floor met (micro) on most τ. Also reported: corr(τ, accuracy), corr(τ, cost) and
test-row accuracy. If (c) holds together with (a, b), the joint-encoder in-sample setting reproduces the
paper's pattern; otherwise each criterion is reported as is.

### Normalized Eq. 2 costs with the overfit head (fixed 2026-10-30, before any number from it)
**Diagnosis.** RB_PAPER per-query costs are $0.00005–0.0033. With raw-dollar Eq. 2 costs, the term (1−μ)^γ·c is
≤ ~0.003 against p ∈ [0, 1], so μ has no cost lever and acts only through the boost μb. That explains every sign
seen so far: learned b drifted toward cheap models, so μ ↑ → cheaper; with fixed b, μ* = 0. The paper's positive
τ–μ slope needs μ to be a real cost knob, which requires normalized Eq. 2 costs.

**Test.** The cached frozen overfit head, split 1001, 10,000 PPO steps, learned b, reward on predicted p, with
`--routing-cost-scale train_minmax` and, separately, `reward_bounds`. Evaluate with train_tau_replay.py.

**Criteria on training rows**, as before: (a) 88–91% accuracy; (b) $0.2–0.5/1K; (c) corr(τ, μ) > 0; (d) micro
floor met on most τ. If (a)–(d) all hold for either scale, the paper's full reported pattern is reproduced by an
overfit head evaluated on its training rows with normalized Eq. 2 costs. Otherwise, each criterion is reported
as is.

**Result (2026-10-30).** The diagnosis is confirmed at the level of the objective. With normalized Eq. 2 costs,
the reward-optimal μ*(τ) INCREASES with τ: corr +0.76 to +0.93 over all 6 train-row variants and both scales.
With raw dollars it decreased in all 12 variants. So the sign of the objective is set by the Eq. 2 cost scaling.

The learned policy does not reach that optimum. μ* = 0–0.02, while the learned μ is 0.11–0.21. Train rows, by
criterion:
- (a) accuracy 87.4–88.1% (train_minmax) and 88.1–88.3% (reward_bounds): the low edge.
- (b) cost $1.08–1.10 and $0.91–1.11/1K: missed.
- (c) corr(τ, μ) −0.944 and −0.771: missed.
- (d) floor met 7/13: partial.

Test rows reach 62–66%. Not reproduced.

**Replication result (2026-10-30; splits 1001–1003, 10,000-step overfit runs).** Train rows, per split:

| split | (a) accuracy | (b) cost /1K | (c) corr(τ, acc) | (d) corr(τ, cost) | (e) floor | corr(τ, μ) | test accuracy |
|---|---|---|---|---|---|---|---|
| 1001 | 87.66–87.96% | $0.33–0.36 | +0.97 | +0.97 | 6/13 | −1.000 | 66.5–66.8% |
| 1002 | 87.26–88.05% | $0.30–0.43 | +0.97 | +0.94 | 5/13 | −1.000 | 66.3–67.1% |
| 1003 | 87.09–87.20% | $0.35–0.36 | +0.97 | +0.99 | 5/13 | −1.000 | 66.1–66.2% |

By criterion:
- (a) Just below the 88–91% band on all three splits (87.1–88.1%).
- (b) Met on all three.
- (c) and (d) (post hoc, behavioural) met on all three.
- (e) Missed (5–6/13).
- Reward-optimal μ*(τ) decreases on 1002 (−0.85) and 1003 (−0.94), as on 1001.

The pattern replicates. In-sample, an overfit head gets close to the paper's level and matches its cost and its
behavioural τ-response. It does not reach full floor compliance or the τ–μ sign. Held out, it is below GPT-4.

**Joint-encoder overfit result (2026-10-30).** Train rows: 77.81% at $2.60/1K, μ 0.97–1.00, floor 0/13,
corr(τ, μ) −0.93. Test rows: 77.7% at $2.62/1K. All criteria missed. The joint policy collapses to the
expensive-model point even in-sample, like every earlier paper-faithful joint run. So in-sample evaluation does
not reproduce the paper in the paper's own (joint) setting. (The g6e1 instance was gone afterwards; results had been
uploaded at 14:15Z.)

### PPO convergence check for the normalized-cost runs (2026-10-31, before any number from it)
Both normalized-cost runs (train_minmax, reward_bounds) selected their LAST validation check (step 10,000), so they
may not have converged. They are re-run with `--steps 20000`, all else identical, on the same cached overfit head.
**Reading (fixed now).** If the selected step is < 20,000 and the training-row results (accuracy, cost, floor,
corr(τ, μ)) are within the 10K run's range, the 10K results stand. Otherwise the 20K results replace them and the
change is reported. Also reported: the 10K overfit runs selected step 250 (their first check); that is the
pipeline's pre-set validation rule and is disclosed, not changed.

**Result of the 20K PPO check (2026-10-31).** Both runs selected a checkpoint before the end, so they are converged by the
rule: train_minmax at step 18,500, reward_bounds at step 12,250. The results are outside the 10K range, so **the 20K
results replace the 10K ones** (pre-registered).

Train rows:

| run | accuracy | cost /1K | floor | corr(τ, μ) |
|---|---|---|---|---|
| train_minmax | 85.1–85.4% | $0.69–0.86 | 1/13 | **+0.977** |
| reward_bounds | 87.2–87.8% | $0.39–0.73 | 5/13 | **+0.995** |

The τ–μ sign now MATCHES the paper (+0.973). The earlier negative sign with normalized costs was under-trained PPO. The
closest configuration to the paper is: overfit head, in-sample evaluation, normalized Eq. 2 costs (reward_bounds), 20K
PPO. It matches the paper's sign and overlaps its cost range, with accuracy about 1–3pp below and the floor met on 5/13 τ
(paper 13/13).

### Held-out sign check (fixed 2026-10-31, before any number from it)
Does the positive sign also appear with the PAPER-FAITHFUL (early-stopped) head on held-out rows? Run: RB_PAPER split
1001, stage 1 with early stopping (default), `--routing-cost-scale reward_bounds --steps 20000`, evaluated on test rows
(and training rows via `--eval-train-rows`).
**Reading.**
- If test corr(τ, μ) > 0: the sign is explained by cost normalization plus training length, and does not need in-sample
  evaluation.
- If ≤ 0: the positive sign needs the overfit head.

Accuracy and cost are reported either way.

**Held-out sign check result (2026-10-31).** Early-stopped head, reward_bounds, 20K: validation selected step 250 (the
first check). Test rows 68.8% at $0.19/1K, corr(τ, μ) −0.990, floor 0/13; training rows the same. By the rule, the positive
sign "needs the overfit head". BUT the evaluated policy is the step-250 one, because the selection rule (shortfall,
then cost) picks the cheapest early policy when all checkpoints miss the floor. So this does not show the sign of the
20K-trained policy held out.

### POST-HOC follow-up (2026-10-31, labelled post hoc; before any number from it)
Same run with `PROTEUS_SELECT_LAST=1` (the last checkpoint, step 20,000, instead of the validation-selected one). It is
reported as post hoc and does not replace the pre-registered reading above. It answers what the trained policy's
held-out sign is with the paper-faithful head.

**Post-hoc follow-up result (2026-10-31).** Early-stopped head, reward_bounds, 20K, last checkpoint (step 20,000): test rows
67.5% at $0.20/1K, corr(τ, μ) −0.996, μ ≈ 0.01, floor 0/13; training rows the same.

**Synthesis of the τ–μ sign** (all on split 1001):

| head | Eq. 2 costs | PPO | sign |
|---|---|---|---|
| overfit | dollar | any | negative (−1.000) |
| overfit | normalized | 10K | negative |
| overfit | normalized | 20K | **positive** on training AND test rows (+0.98 to +1.00) |
| paper-faithful early-stopped | normalized | 20K | **negative** (−0.99 at the validation-selected step 250, −0.996 at step 20,000; μ collapses to about 0) |

So the paper's positive τ–μ sign appears only when the head's predictions are overfit and the costs are normalized and PPO
is long enough. With an honest early-stopped head it does not appear. Every configuration that gives the paper's sign
also has held-out accuracy of 63–68%, below GPT-4's 78%.
