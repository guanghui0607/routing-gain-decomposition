# p1_repeat_oracle — repeated-generation, cross-fitted oracle audit (AI reviewer W2)

Pre-registered 2026-10-30, before any generation. Approved by the user. Runs on EC2; the Bedrock calls are
made from the CPU worker.

## Question
How much of the per-query oracle's within-task room over the task-level oracle comes from picking a winner
on the same single draw that is then scored (generation luck)? Once that bias is removed, how much
reproducible within-task opportunity remains?

## Pool (13 Bedrock models, each probed invocable on 2026-10-30)
- Anthropic: Claude Sonnet 4.5, Claude Haiku 4.5.
- OpenAI: GPT-5.4, gpt-oss-120b, gpt-oss-20b.
- DeepSeek: DeepSeek-R1, DeepSeek-V3.2.
- Qwen: Qwen3-235B-A22B-2507, Qwen3-Next-80B-A3B, Qwen3-32B.
- Others: GLM-5, Kimi-K3, Mistral Large 3 (675B).

This is a NEW frontier pool, not LRB's 13 models: only about 3 of those are available on Bedrock in the
original versions. It stands in for "a contemporary 13-model frontier pool".

## Questions (300, sampled with seed 0, frozen before generation)
| task | n | source | grading |
|---|---|---|---|
| MMLU-Pro | 90 | TIGER-Lab/MMLU-Pro test, stratified by category | option letter |
| GPQA-Diamond | 90 | fingertap/GPQA-Diamond (public mirror; options inlined and pre-shuffled in the mirror) | option letter |
| MATH-500 | 90 | HuggingFaceH4/MATH-500, stratified by level | mathematical equivalence of the final answer |
| AIME | 30 | 15 from AIME 2024 (HuggingFaceH4/aime_2024) + 15 from AIME 2025 (math-ai/aime25) | integer |

## Generation
- **Calls.** 10 independent generations per (question, model), each at the model's default temperature.
  One fixed prompt per task asks for reasoning and then a final line "Answer: <X>".
- **Length.** maxTokens = 16,000. stop_reason is recorded for every call, and truncated outputs
  (stop_reason = max_tokens) are counted and reported separately per model and task. They are graded as
  given, since a missing answer is wrong, and they are never silently dropped.
- **Errors.** An API error is retried up to 5 times with backoff; a persistent failure is recorded as missing,
  not as wrong.

## Analysis (fixed now)
**Correctness.** c[q, m, g] ∈ {0, 1}. Halves: A = generations 1–5, B = 6–10.

**Three estimators of opportunity** (within-task room = per-query oracle − task-level oracle):
1. **Same-sample plug-in, the paper's convention.** One draw per (q, m), using generation 1:
   room₁ = mean_q max_m c[q, m, 1] − mean_task max_m mean_{q in task} c[q, m, 1].
2. **Mean plug-in.** The same, with p̂ = the mean over all 10 generations in place of the single draw.
3. **Cross-fitted (primary).** Select on A and score the selected model on B, then swap and average.
   - Per-query oracle: pick argmax_m mean_A c[q, m, ·] and score it by mean_B c[q, pick, ·].
   - Task-level oracle: pick argmax_m mean over q in the task of mean_A, and score it the same way.
   - Ties are broken by the lower model-level mean cost.

**Reported.**
- room₁, the mean plug-in room and the cross-fitted room.
- retention = cross-fitted room / room₁.
- Macro over the 4 tasks and per task.
- 95% CIs from a 2,000-sample bootstrap over questions, stratified by task.

**Costs.** Every policy and both oracles are charged the same pre-generation, model-level mean cost:
mean tokens × list price, from the recorded usage. A matched-cost version (oracles restricted to models
no more expensive than a budget) is secondary.

**Interpretation (fixed now).**
- If the cross-fitted room stays clearly > 0, reproducible within-task model differences exist in this
  pool; its size replaces the single-draw room as the estimate of real opportunity.
- If it shrinks substantially, update the magnitude.
- If it vanishes, the single-draw room is not evidence of real opportunity.

## Pilot (before the full run)
- 20 questions (5 per task) × 13 models × 10 generations.
- Purpose: measure cost per call, latency and truncation rate.
- The full run proceeds only if the projected total is within $300–800; otherwise the user is asked again.
- Pilot questions are a subset of the 300 and are re-used.

## Deviations (recorded during the pilot, before any grading)
- 2026-10-30, during the pilot, before any grading. Pool amended at the user's request to the newest available
  version in each family: Llama-4-Maverick (rejects maxTokens > 8192, so it could not run under the shared
  16,000 cap) is replaced by Mistral Large 3; GLM-4.7 by GLM-5; Kimi-K2-thinking by Kimi-K3. All three were
  probed at maxTokens 16,000. Calls already made to the dropped models stay in the raw log and are excluded from
  grading and analysis.
- 2026-10-30. Some calls return stop_reason = content_filtered (seen for Claude Sonnet 4.5). These are graded
  as given, like truncation, and counted separately per model and task.
- 2026-10-30, pilot grading (pilot is for cost and truncation only, no room is computed on it). The first grader
  mis-read answer formats seen in the pilot (a second 'Answer:' on the marked line, \boxed{Answer: 157},
  \text{east}, a Unicode ∞, answers in a \[ ... \] block on the line after the marker). The extractor was fixed
  before any analysis and checked by listing every remaining wrong MATH-500 answer that ended with end_turn: 3 of
  650 remain (one stray character in the model's own output, one wrong value, one no-answer). The grader is now frozen.
- Pilot cost (2,600 calls, 13 models): $24.79 at us-west-2 on-demand list prices from the AWS Pricing API
  (GPT-5.4 is not listed there; an upper-bound $5 / $20 per 1M tokens is assumed). Projected full run, weighted
  by task: $290 in total, of which $265 is still to spend. Kimi-K3 is 42% of it.
- 2026-10-30, analysis code (`scripts/analyze.py`) checked on synthetic data before the full run, not on the pilot.
  With no true model differences, room₁ = +37.5pp (all generation luck) and the cross-fitted room is +1.08
  [−1.75, +4.94]. With one model per question planted +0.35 better, the cross-fitted room is +13.1 [+8.4, +15.8].
  Prices: `prices.json` (USD per 1M tokens, in / out).
- 2026-10-30, after the full run. POST HOC sensitivity (labelled as such everywhere): the cross-fit with
  per-query ties broken by the model's task-level accuracy on the selection half, instead of by lower cost.
  Added because the pre-registered rule sends 5/5 ties to cheaper models. Bootstrap CIs were added to the
  matched-cost secondary. Results: README.md.
- 2026-10-31, AUDIT of the full run (post hoc; both versions kept). The frozen grader had false negatives on
  MATH-500 forms that did not occur in the pilot: Unicode √ / ½ / ¹⁄₂ / π, mixed numbers ("137 1/2"), inline \( \),
  "/pi", trailing units ("miles"). The normalization was extended (`grade.py`, mixed-number values, unit stripping
  with re-cleaning). The regrade (`results/graded_v2.jsonl`) changes 85 of 39,000 verdicts, all MATH-500 0 → 1, each
  listed and checked as a genuine equivalence; none goes 1 → 0. Analysis re-run (`results/analysis_v2.json`) and
  used as primary; conclusions unchanged (e.g. 12 models: room₁ +10.00, cross-fit −0.22 pre-registered / +3.00
  post hoc).
- 2026-10-31, reconciliation with the paper's own audit (descriptive; fixed before computing). The paper
  (main_aaai_official.tex l.700–707) reports that "87% of the fresh single-draw oracle − task-policy room remains"
  after averaging k = 5 draws (3 models, 300 GPQA/MMLU-Pro queries). On the 3b data we compute that same estimator:
  room of the 5-draw mean (generations 0–4) divided by the room of one fresh draw (generation 5), on GPQA + MMLU-Pro
  and on all 4 tasks, at each matched-cost budget. We report it next to the cross-fitted room, to show how much of the
  gap between "87%" and the cross-fit is estimator bias (max over noisy means) rather than pool difference.
