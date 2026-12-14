# p1_repeat_oracle — repeated-generation, cross-fitted oracle audit (AI reviewer W2)

Plan, pool and every deviation: `PLAN.md` (pre-registered 2026-10-30). Scripts: `scripts/` (build_set, gen,
grade, analyze). Results (primary, regraded 2026-10-31, see PLAN.md): `results/analysis_v2.json`, `results/grade_table_v2.txt`; the first grading is kept as `results/analysis.json`; per-call grades and raw generations on S3 (`s3://YOUR_BUCKET/p1_repeat_oracle/graded.jsonl`, `results.jsonl`).

Run: 300 questions × 13 Bedrock models × 10 generations = 39,000 calls, 0 missing, finished 2026-10-30
05:45Z. Pilot $24.79; projected total ≈ $290 (list prices, `prices.json`).

## Results (macro over 4 tasks, pp; 95% CI from 2,000 task-stratified question bootstraps)

The pool has one dominant model. Kimi-K3 is the most accurate on every task (MMLU-Pro 0.87, GPQA 0.93,
MATH-500 0.998, AIME 0.95) and the most expensive (≈ 40 m$/call, 1.8× DeepSeek-R1). With it in the pool, the
task oracle is Kimi-K3 everywhere and there is little room to begin with. The matched-cost rows (oracles
restricted to models no more expensive than a budget, pre-registered secondary) are therefore the informative
ones.

| budget (models allowed) | room₁, single draw (paper's convention) | mean plug-in (10 draws) | cross-fit, pre-registered (ties → cheaper) | cross-fit, POST HOC (ties → better on the task) |
|---|---|---|---|---|
| 13 models (all) | +3.61 [+1.94, +5.56] | +2.47 | -4.28 [-5.94, -2.67] | +0.94 [+0.06, +1.83] |
| 12 (no Kimi-K3) | +10.00 [+5.28, +10.28] | +7.11 | -0.22 [-2.00, +2.97] | +3.00 [+1.25, +5.86] |
| 9 (≤ 4.1 m$/call) | +9.72 [+5.28, +11.11] | +6.47 | +0.17 [-2.00, +2.67] | +2.72 [+0.94, +5.03] |
| 4 (≤ 1.9 m$/call) | +7.50 [+4.44, +9.44] | +4.50 | -0.56 [-2.50, +1.47] | +2.64 [+1.03, +4.22] |

**Reading.**
- The single-draw room₁ is mostly generation luck. Wherever there is room (budgets of 4–12 models,
  room₁ +7.5 to +10.0pp), the reproducible room is ≈ 0 under the pre-registered estimator (retention −7% to +3%) and +2.6 to
  +3.1pp under the post-hoc tie-break (retention 28–36%, v2 regrade). So roughly two-thirds or more of the
  single-draw room does not reproduce on fresh generations. (An earlier "0–31%, ≥ ~70%" was computed from too few
  rows and is corrected here.)
- The mean plug-in (+4.6 to +7.1pp) is biased upward (max over noisy means). With only 5 draws per half, the
  cross-fit is biased downward (selection noise). The reproducible room lies between them.
- The post-hoc tie-break was added after seeing that the pre-registered one sends 5/5 ties to cheaper, weaker
  models. It changes the cross-fit by ~3pp, so the sign of a small residual depends on it, but under neither
  rule is more than ~36% of room₁ reproducible.
- The residual reproducible room is concentrated in GPQA (cross-fit +4.9 to +8.9pp at 12 models) and
  MMLU-Pro. It is ≈ 0 on MATH-500 and AIME.
- Full pool: the per-query cross-fit is below the task policy (−4.28), because ties at 5/5 go away from the
  near-perfect Kimi-K3. This is a selection-noise effect and is not evidence about routers.

**Scope.** This is a new 2026 Bedrock pool, not LRB/RB, so it does not re-estimate the paper's numbers. It
tests whether single-draw oracle room is a reliable measure of opportunity, and in this pool it is not.
Truncation (16k max tokens): gpt-oss-20b AIME 24%, DeepSeek-R1 AIME 12%, qwen3-next AIME 9%; all others ≤ 7%.
Claude Sonnet 4.5 refused one GPQA question on all 10 generations (content_filtered). Both are graded as given.

## Reconciliation with the paper's "87%" audit (2026-10-31, `scripts/reconcile_paper87.py`, `results/reconcile_paper87.json`)
The paper (main text l.700–707) reports that the room computed on a k = 5 draw mean keeps 87% of the room on a fresh
single draw (3 LRB models, GPQA/MMLU-Pro). Applied to the 3b data on the same two tasks, at 4–12 models:

| estimator | share of the fresh single-draw room kept |
|---|---|
| paper's (5-draw mean, then select and score on the same mean) | **72–82%** |
| cross-fit, post-hoc tie-break | 38–46% |
| cross-fit, pre-registered tie-break | 19–26% |

So the paper's estimator roughly reproduces its 87% on a different pool. Most of the gap to the cross-fit is the
estimator: averaging first and then selecting the best on the same averages still keeps selection luck. The
paper's 87% should be described as "the room that survives averaging", not as "reproducible room".
Over all 4 tasks: paper estimator 65–96%; cross-fit 31–42% (post hoc) / −7% to +4% (pre-registered).
