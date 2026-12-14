# p1_repeat_oracle_lrb — LRB questions, prompts and graders on Bedrock models (sensitivity of `p1_repeat_oracle`)

Design: `PLAN.md` (Amendments 1–3 supersede the first draft; the final version is Bedrock-only, 6 models, a 3b
sensitivity check). Settings per model: `MODEL_SETTINGS.md` on the worker (/opt/t1).
- LRB's sampling (temperature 0.2 + top_p 1.0) was accepted by 4 of 6 models; temperature 0.2 by 5 of 6.
- GPT-5.4 accepts neither and uses reasoning effort medium.
- GLM-4.7 cannot enable thinking on Bedrock.

Generation and grading:
- 469 questions × 6 models × 10 draws = 28,140 calls, 0 missing; graded with LRB's own grader.
- Graded rows: `results_bedrock/graded.jsonl`; summary: `results_bedrock/grade_summary.md`.
- Analysis: `scripts/analyze_bedrock.py` → `results_bedrock/analysis_bedrock.json`.

## Result (macro over aime, livemathbench, gpqa, mmlupro; pp; 95% CI from task-stratified bootstrap)
| models allowed (by cost) | mean single-draw room | cross-fit (primary) | retention | k=5 mean / fresh draw |
|---|---|---|---|---|
| 2 | +5.03 [+3.83, +5.97] | +1.82 [+0.84, +2.88] | 0.36 [0.19, 0.54] | 0.96 |
| 3 | +8.67 [+6.90, +9.89] | +3.38 [+1.89, +4.75] | 0.39 [0.25, 0.52] | 0.90 |
| 4 | +9.60 [+7.67, +10.95] | +3.95 [+2.55, +5.78] | 0.41 [0.30, 0.57] | 0.89 |
| 5 | +10.09 [+7.80, +10.85] | +5.19 [+3.28, +6.43] | 0.51 [0.38, 0.66] | 0.84 |
| 6 (all) | +4.76 [+3.27, +5.70] | +2.09 [+1.03, +3.21] | 0.44 [0.26, 0.64] | 0.92 |

**Reading.**
- Pre-registered sentence: "With LRB's questions, prompts, graders and (where accepted) sampling, on the Bedrock versions
  of 6 of LRB's model families, the cross-fitted room (select on 5 draws, score on 5; per-query ties to the
  higher-task-accuracy model) is 36–51% of the mean single-draw room across budgets (all 6 models: 44% [26%, 64%])."
- So about half to two-thirds of single-draw room is generation luck at LRB's temperature 0.2, compared with about two-thirds or
  more at default temperatures in 3b. Lower temperature mechanically reduces luck, so the higher retention is expected.
- The paper-style estimator (k = 5 mean / fresh draw) gives 0.84–0.96, close to the paper's 87%. It measures room that
  survives averaging, not reproducible room.

**Sensitivities.**
- Cost tie-break: cross-fit +0.16 (all 6), +1.68 to +4.64 elsewhere.
- Leave-one-draw-out cross-fit: +2.30 to +6.21.

**Provider check (exact match, Qwen3-235B-2507).** LRB's stored draw is exchangeable with our 10 draws on all 4 tasks
(permutation p = 1.0, 0.73, 0.095, 0.645; none ≤ 0.05).

**Context only.** Stored-draw room₁ of the 6 corresponding LRB-family models: +3.31 to +7.59. It is never used as a
denominator.

**Per task (all 6 models).** Cross-fit: aime −1.00, livemathbench +3.72, gpqa +2.53, mmlupro +3.11.
