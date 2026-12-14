# p1_proteus — unofficial PROTEUS attempts and component analyses

**Current status (2026-10-26):** the historical full-policy attempts below did
not reproduce the reported behavior. A new source-alignment implementation is
available at `scripts/proteus_aligned.py`; see [ALIGNMENT.md](ALIGNMENT.md) for
the corrected cost normalization, learned boosts, gamma initialization, Beta
parameters, splits, tests, and remaining fidelity limits. No new benchmark
training/results from that implementation are available yet. Historical
scripts and saved estimates remain unchanged.

Run 2026-10-26 for a reviewer ("a head-to-head comparison against a strong query-only
router like PROTEUS under the paper's own decomposition … required"). We did not
locate an official implementation in the checked sources; this does not establish
that no code exists elsewhere. This is an **unofficial reimplementation from the
paper's Sec. 2–3.1**, with consequential differences detailed in `ALIGNMENT.md`.

## What was run

`scripts/proteus.py`, one process per pool × split. RB and SPROUT (the paper's pools; our SPROUT has 13
models, the paper's 14 include o3-mini). Splits 1001–1008 are the `p1_seed_split_hull` splits, with
train fraction n_train/n (RB 0.699, SPROUT 0.824). Stage 1: DeBERTa-v3-small → 2-layer MLP → 256-d z →
linear sigmoid performance head p_i(x), masked BCE, encoder lr 2e-5, early stop on a 15% val carve. No
truncation: queries are split into 512-token chunks and token-mean pooled (RB 145, SPROUT more chunked
queries). Stage 2 is the paper's τ-conditioned Beta policy, eq. 2 scoring, eq. 3 dual (η = 0.4, every 5
batches), eq. 4 reward, PPO, 10K steps, batch 32, lr 3e-4, λ = 1 at inference. Prompts for SPROUT:
`data/sprout_prompts.jsonl` (key-aligned to `sprout_matrix.npz`, train then test).

## The RL policy did not reproduce

Three attempts, each on RB split 1001 or on all 16 cells:

| version | τ range | outcome |
|---|---|---|
| v1 (all 16 cells, `s3://…/out_v1_collapsed/`) | [cheapest model, oracle] | b learned as a second cost term (−2 to −3.3); μ ≈ 0.43 constant → 1 operating point, max macro 65.7 on RB (best single 79.4) |
| v2 (b fixed to train accuracy) | [cheapest, best single] | cheap routing met most targets, λ = 0, μ ≈ 0.05 constant |
| v3 | attainable band (val acc at μ = 0 / μ = 1) | λ rose to ~17 during training; μ tracked λ, not τ; at the paper's inference λ = 1, μ ≈ 0.10 constant |

So the τ → μ mapping (per-query budget allocation) could not be reproduced from the description. That
component is **untested**. The paper's λ-gating details and the learning of b, γ are underspecified.

## What can be scored: PROTEUS's signal and scoring rule (`scripts/merge_proteus.py`, `results/merged.json`)

Using the stage-1 performance head p(x) saved by every v1 cell (stage 1 is identical across versions):

- `global_mu`: eq. 2, s_i = p_i + μ b_i − (1−μ)^γ ĉ_i with one μ for all queries swept over [0, 1]
  (b_i = train accuracy, γ = 3, the paper's fixed-γ variant). 50–78 retained points per RB split.
- `perf_only`: argmax(p − λc) over the exact_hull_decomp λ grid.
- Comparators on the same splits: the paper's MLP head on raw MiniLM-384 (RB) and Avengers-Pro (both).

All are scored with the same exact-hull decomposition (gain ≥ 1pp over BS). Intervals are Nadeau–Bengio
corrected over 8 splits.

| pool | global_mu | perf_only | MiniLM head | Avengers-Pro |
|---|---:|---:|---:|---:|
| RB | **−1.53 [−1.99, −1.07]** | −0.78 [−2.87, +1.32] | −0.14 [−0.52, +0.24] | −0.32 [−0.63, −0.01] |
| SPROUT | **−0.33 [−1.68, +1.02]** | −0.17 [−1.15, +0.82] | — (predictions not saved) | −0.62 [−1.77, +0.53] |

Paired on RB, global_mu − MiniLM head is −1.39 [−2.10, −0.68], 0 of 8 splits positive. The stage-1 head's
argmax gives macro 78.8 on RB split 1001 (best single 78.7; mean per-model AUC 0.734), so the head is
healthy and the deficit comes from the scoring under budget, not from a broken encoder.

Reading: the implemented component variants have the point estimates above;
they do not determine PROTEUS's full-system within-task value. Global mu removes
its query-conditioned allocation and fixes other learned quantities. Its
reported 90.1% on RB (oracle 91.4) is not approached by the historical full-policy
attempt on our substrate/metric, but that attempt is not sufficiently aligned
to diagnose the published result. The 7-split SPROUT performance-only symmetric
residual is also positive (+0.14pp, wide interval); do not characterize every
variant as a demonstrated absence of within-task gain.

---

## Reproduction attempts, 2026-10-27/28 (status: NOT reproduced; implementation problems not excluded)

Decision log and pre-registered selection rules: `ALIGNMENT.md` (sections from "Selection protocol for
the v7+ runs" on). Compact per-run summary of all 58 runs: `results/runs_summary_20261028.json`
(`scripts/summarize_runs.py`; full result.json files on `s3://<bucket>/p1_proteus/out_aligned/` and
`out_pf_pool/`). Head sensitivity: `results/head_sensitivity/`. Diagnostics: `scripts/diagnostics/`.

**Data.** `--pool RB_PAPER` loads the original RouterBench 0-shot release (`withmartian/routerbench`,
`routerbench_0shot.pkl`, fractional scores, 36,497 queries, 11 models, 86 tasks). Its statistics match
PROTEUS Table 2: cheapest model 30.6% at $0.046/1K (paper 30.4%, $0.05), GPT-4 78.1% at $3.29/1K
(77.9%, $3.3), random 52.1% (52.4%), oracle 91.2% (91.4%). The LLMRouterBench-converted RouterBench used
by our paper is binarized (GPT-4 84.8%, oracle 96.5%) and does not match. The paper describes MATH and
HumanEval among RouterBench's tasks; the release contains neither (GSM8K and MBPP are present). SPROUT:
the official release has 13 models; the paper's 14th (o3-mini, its best fixed model) is not public.

**Implementation fixes found by failure, each disclosed in ALIGNMENT.md.** transformers ≥ 5 loads
DeBERTa-v3 in fp16 (AdamW then NaNs every backbone parameter after step 1; cast to fp32); a trivial
τ-tracking reward is not learned in 10K steps unless the 256-d embedding is standardized (`--z-input
standardized`); Eq. 4 EMA bounds over selected costs collapse once the policy concentrates
(`--cost-ema-source candidates`); learned boosts can absorb cost preference so that no μ selects an
expensive model (v8; `--boost-mode`, `--boost-objective` probe this).

**Run families** (all RB_PAPER split 1001 unless stated): v5 pilots (matched substrate), v6 reward
signal × cost scale, v7 paper τ range × reward × cost scale, v8 feasible τ range, v9 fixed / quality-only
boost, and the paper-faithful set: joint encoder (the paper's "10K steps, ~4 h per dataset on an A100"
implies per-step encoder updates), paper τ ranges, learned b and γ, dollar costs in Eq. 2, both Eq. 4
readings; RB_PAPER split seeds 1001–1008 × {predicted, outcome} and SPROUT training seeds 0–2 × both.

**What the paper-faithful runs show.** Every run collapses to one operating point: μ varies by ≤ 0.022
across τ, floor compliance 0, accuracy 77.4–78.4% at $3.2–3.3/1K (GPT-4) or 66.5–72.4% at $0.2–2.5/1K,
against the paper's τ–μ correlation 0.973, 100% floor compliance and 88.8–91.3% at $0.20–0.50/1K.

**Why, as far as we can tell.** On this data the performance head routes no better than GPT-4: argmax-p
accuracy 78.3% vs best single 78.2%; at ≤ $0.40/1K the head + cost sweep reaches 69.0%; an oracle choice
of μ under Eq. 2 with the learned b, γ is bounded by 80.7–85.2%. The paper's τ ∈ [0.85, 0.91] is then
infeasible, the dual saturates for every τ and the policy maximizes accuracy everywhere. Seven stage-1
recipes (baseline; first-512-token truncation; encoder lr 5e-5, 1e-4; 6 epochs patience 2; DeBERTa-v3-base;
CLS pooling) all give test argmax-p accuracy 77.8–78.4% and bounds ≤ ~85%, so the head recipe is not the
explanation we can find. The head matches the paper's own KNN and MLP baselines (77.2%, 76.7%).
Unresolved: undisclosed implementation details, a different split or evaluation, or a head trained in a
way none of the seven recipes covers. Without the authors' code we cannot tell these apart.

`data/sprout_prompts.jsonl` (32 MB) is not committed. Regenerate it from the official SPROUT parquet files
(`CARROT-LLM-Routing/SPROUT`, train/validation/test) with the key-aligned join in
`scripts/proteus_aligned.py::keyed_prompts`.

**Data-version check (2026-10-29).** `withmartian/routerbench` contains three data files:
- `routerbench_0shot.pkl`: 36,497 rows, 86 evals.
- `routerbench_5shot.pkl`: 36,511 rows, the same 86 evals.
- `routerbench_raw.pkl`: the 0-shot data in long format, 401,467 = 36,497 × 11 rows.

None of the three has MATH (competition math) or HumanEval. The only math-named evals are
grade-school-math, three MMLU math subjects and mtbench-math; the only code eval is mbpp.

The 5-shot statistics do not match the paper. Mistral-7B scores 50.0% at $0.139/1K, against the paper's
30.4% at $0.05/1K; GPT-4 scores 80.5% at $7.94/1K.

The 0-shot file stays the only match. The paper's "MATH and HumanEval" therefore does not correspond to
any public RouterBench file. The inspection log is on the CPU worker at `/opt/pr8x3/rbinspect/out.log`.

**Exact-duplicate leakage check (2026-10-29).** Ruled out. `routerbench_0shot.pkl` has 36,497 rows and
36,481 unique prompts. 16 prompts appear twice, and the most copies of any prompt is 2. Under a 70/15/15
random row split (seed 1001), 0.0% of test rows have their exact prompt in train. Exact-duplicate leakage
therefore cannot explain the reported 90.1%. (Script: `s3://.../p1_proteus/dev/rbdup.py`.)

**Fidelity audit and label-leakage replay (2026-10-29).**

*Audit.* An independent line-by-line audit of v1–v3 against our code found 11 discrepancies. None of
them can explain 78% vs 90%, because each is bounded by the reachable-set bound (≤ 85%). The audit also
found:
- The paper uses p_i both for observed outcomes ("We observe per-model outcomes (model i scores p_i on
  query x)") and for predictions (Eq. 2: "p_i(x) is predicted").
- Table 2 is the mean of the three tier rows.
- The Premium tier reaches oracle accuracy (91.3%) at above-oracle cost.

*Replay.* `scripts/diagnostics/label_leak_replay.py` (CPU worker) scores the paper's Eq. 2 with the TRUE
per-query outcomes, P := Y:
- Inputs: b = per-model train accuracy; cost min-max normalized; γ ∈ {2, 3, 8}; μ swept.
- Result: 90.7–91.2% at $0.18–0.36/1K on 3 random 70/15/15 splits, against the paper's 88.8–91.3% at
  $0.20–0.50/1K.
- The oracle on the same splits is 91.1–91.2% at $0.21–0.22/1K (model-mean cost, cheapest tie-break). The
  paper reports $0.39; it states no tie-break.

Every query-only head we trained (7 recipes, 77.8–78.4% argmax) stays near GPT-4 (78.2%), as do the
paper's own kNN (77.2%) and MLP (76.7%).

*Interpretation.* The reported RouterBench numbers are reproduced by Eq. 2 with outcome labels at
inference and are not reachable by any query-only predictor we can build. This is strong evidence, not
proof; there is no code release.

**Full-pipeline leakage diagnostic (2026-10-29, pre-registered in ALIGNMENT.md).**
`proteus_aligned.py --score-with outcomes`: the paper-faithful arguments with the frozen encoder, and
Eq. 2 scored with true outcomes in training, validation and test. RB_PAPER splits 1001–1003 × both Eq. 4
readings; all 6 runs rc=0. Per run:
- split 1001 reward outcome  : corr(tau,mu) -0.970; acc 87.8-91.2%; cost $0.11-0.24/1K; floor met 100% of 13 taus
- split 1002 reward outcome  : corr(tau,mu) -0.989; acc 87.6-90.8%; cost $0.10-0.19/1K; floor met 92% of 13 taus
- split 1003 reward outcome  : corr(tau,mu) -0.984; acc 88.0-90.7%; cost $0.11-0.18/1K; floor met 92% of 13 taus
- split 1001 reward predicted: corr(tau,mu) -0.969; acc 87.5-91.2%; cost $0.10-0.23/1K; floor met 100% of 13 taus
- split 1002 reward predicted: corr(tau,mu) -0.977; acc 87.9-91.1%; cost $0.11-0.22/1K; floor met 100% of 13 taus
- split 1003 reward predicted: corr(tau,mu) -0.992; acc 88.0-90.8%; cost $0.11-0.20/1K; floor met 85% of 13 taus

With outcome scoring, our unchanged pipeline reproduces the paper's whole pattern: τ-conditioned μ,
near-oracle accuracy at low cost, and floor compliance at or near 100%. Scored with the head's predictions
it collapses to the GPT-4 point.

Our costs are somewhat below the paper's $0.20–0.50/1K, which is consistent with an unstated
tie-break or cost-normalization difference. This is a diagnostic only, never a router result. Results:
`results/leak_diagnostic/`.

**In-sample hypothesis test (2026-10-30, pre-registered in ALIGNMENT.md).** The paper-faithful stage-1 head on
RB_PAPER split 1001 (`scripts/diagnostics/insample_replay.py`), scored with Eq. 2 using PREDICTED p:

| rows | argmax-p accuracy | best accuracy over the μ sweep | corr(μ, accuracy) |
|---|---|---|---|
| TRAIN rows, in-sample (n = 25,548) | 78.7% | 78.7% at $2.99/1K | +0.900 |
| TEST rows (n = 5,475) | 78.2% | 78.5% | +0.903 |

GPT-4 scores 78.2% and the oracle 91.2–91.3%.

Ruled out by the pre-registered rule (train rows ≲ 82%): this early-stopped head does not overfit, and
in-sample evaluation does not explain 90%.

Predicted-p scoring gives the paper's POSITIVE μ–accuracy sign, while outcome scoring gives 90% with the
NEGATIVE sign. No single simple mechanism we tested reproduces both the level and the sign.

**Overfit-head hypothesis test (2026-10-30, pre-registered in ALIGNMENT.md).** Same stage-1 head, trained 20
epochs with no early stopping (last state kept); validation BCE climbs 0.560 (ep1) → 1.328 (ep19). RB_PAPER split
1001, replayed with Eq. 2 on PREDICTED p (`scripts/diagnostics/insample_replay.py`):

| rows | argmax-p accuracy | μ sweep in the paper's $0.2–0.5/1K range | corr(μ, accuracy) |
|---|---|---|---|
| TRAIN rows, in-sample (n = 25,548) | 89.3% | 87.3–88.4% at $0.22–0.41 (μ 0.1–0.4) | +0.771 |
| TEST rows (n = 5,475) | 71.3% | 62.2–67.0% at $0.19–0.41 | +0.955 |

GPT-4 scores 78.2% and the oracle 91.2–91.3%.

By the pre-registered rule this is **consistent** with the hypothesis, at its low edge: about 88% on its own
training rows at the paper's cost, with a positive μ–accuracy sign. The same head is far below GPT-4 on held-out
rows at that cost.

Two different "signs" must not be conflated. The pre-registered criterion was corr(μ, accuracy) over a μ sweep,
which is +0.771 here. The paper's +0.973 is corr(τ, μ) of the LEARNED τ-conditioned policy. For the stage-2
policy trained on this overfit head, evaluated on TEST rows, corr(τ, μ) = −0.986, with accuracy 71.1–72.4% at
$1.23–1.45/1K and no τ floor met (`result.json` test_per_tau). So the paper's τ–μ sign is still reproduced by no
setting we ran; the learned policy on training rows was not evaluated. Caveats: one split and one seed;
"consistent with" is not proof that the paper did this. Raw output:
`results/leak_diagnostic/overfit_head_split1001.txt`.

**Learned τ-policy on training rows (2026-10-30, pre-registered in ALIGNMENT.md).** The overfit-head run's saved
policy, evaluated with the pipeline's own `evaluate()` (`scripts/diagnostics/train_tau_replay.py`; gate: test
rows reproduce the saved `test_per_tau` exactly).

| rows | accuracy | cost /1K | floor met | corr(τ, μ) |
|---|---|---|---|---|
| TRAIN (n = 25,548) | 89.2% | $1.10–1.32 | 9/13 τ | −0.988 |
| TEST (n = 5,475) | 71.1–72.4% | $1.23–1.45 | 0/13 | −0.986 |
| paper | 88.8–91.3% | $0.20–0.50 | 13/13 | +0.973 |

In-sample evaluation of an overfit head reproduces the paper's accuracy level, but not its cost, its full
floor compliance or its τ–μ sign. Summary of every route (§ above):
- An honest held-out evaluation gives ≈ GPT-4 (78%).
- Outcome scoring gives the level and cost, with the opposite sign.
- An overfit head on its training rows gives the level, a higher cost and the opposite sign.

No tested mechanism reproduces all four. Raw output: `results/leak_diagnostic/train_tau_replay_1001.json`.


**RETRACTION (2026-10-30).** The overfit run was launched with `--steps 50` (stage 2 had only 50 PPO steps, the
paper uses 10,000), because the run was meant to produce the stage-1 cache. Every stage-2 / learned-τ-policy number
from it is INVALID and withdrawn: the test-row corr(τ, μ) −0.986 / 71–72%, and the whole "Learned τ-policy on
training rows" table (89.2%, $1.10–1.32, 9/13, −0.988). The μ-sweep table above uses only the stage-1 head and
stands. Stage 2 is being re-run with 10,000 steps from the same cached head.

**10,000-step overfit run, split 1001 (2026-10-30; replaces the retracted 50-step numbers).**

| rows | accuracy | cost /1K | floor met | corr(τ, μ) | as τ rises |
|---|---|---|---|---|---|
| TRAIN (n = 25,548) | 87.7–88.0% | $0.33–0.36 | 6/13 | −1.000 | accuracy ↑ 87.66 → 87.96, cost ↑ 0.329 → 0.356 |
| TEST (n = 5,475) | 66.5–66.8% | $0.32–0.37 | 0/13 | −1.000 | flat |
| paper | 88.8–91.3% | $0.20–0.50 | 13/13 | +0.973 | |

The reward-optimal μ*(τ) (no policy; `scripts/diagnostics/mu_star.py`) also decreases with τ in all 12 variants,
because in this run μ lowers both accuracy and cost: the learned boost b drifted toward cheap models. The sign
of corr(τ, μ) therefore depends on what b learns, and it is not a valid discrepancy. Behaviourally the policy
does what the paper describes: a stricter τ buys more accuracy for more money.

Net: an overfit head evaluated in-sample reproduces the paper's level (low edge), its cost and its direction of
τ-response, but not its full floor compliance. Held out, the same router is at 66.5%, below GPT-4 (78.2%).
Replication on splits 1002 and 1003 is running (pre-registered in ALIGNMENT.md).

**Fixed-b sign test (2026-10-30, pre-registered).** With b fixed to training accuracy, μ collapses to ≈ 0.005–0.009
at every τ; the reward-optimal μ* is 0 for every τ. The "sign of μ depends on what b learns" explanation is
therefore REJECTED (pre-registered rule): with accuracy-like b there is no positive τ–μ slope either. **The
paper's corr(τ, μ) = +0.973 is unexplained by every variant we ran.** What stands: in-sample evaluation of an
overfit head reproduces the paper's accuracy level (low edge) and cost range, while held-out performance is
below GPT-4. The floor-compliance and τ–μ claims are not reproduced.

**Why the τ–μ sign does not match (diagnosis, 2026-10-30).** RB_PAPER per-query costs are $0.00005–0.0033. With
the paper's dollar costs in Eq. 2, (1−μ)^γ·c ≤ ~0.003 against p ∈ [0, 1], so μ has no cost lever: it acts only
through the boost μb, and its sign follows whatever b learns. With normalized Eq. 2 costs (train_minmax or
reward_bounds), the reward-optimal μ*(τ) increases with τ (corr +0.76 to +0.93), matching the paper's sign at
the level of the objective. But the optimum is μ* ≈ 0–0.02, and PPO lands at μ 0.11–0.21 with a negative slope,
cost $0.9–1.1/1K and the floor met on 7/13 τ. No single configuration reproduces level, cost, sign and floor
together.
