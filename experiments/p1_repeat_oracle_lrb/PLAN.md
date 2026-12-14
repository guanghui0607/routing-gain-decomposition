# p1_repeat_oracle_lrb — repeated-generation, cross-fitted oracle audit on LRB's OWN pool (docx 3b, priority item)

Design written 2026-10-31, before any generation. Requested by the user. The design is reviewed independently before
launch (review log at the end). It differs from `p1_repeat_oracle` (a new Bedrock pool) in that it re-generates with
LRB's own models, prompts, sampling settings and graders, so the result bears directly on the paper's LRB oracle room.

## Question
On LRB's own pool, how much of the per-query − task-level oracle room measured on LRB's stored single draw is generation
luck? How much reproduces on fresh draws?

## Facts this design rests on (pipeline investigation, 2026-10-31)
- **LRB's request.** A single user turn equal to LRB's `query`, no system prompt. temperature 0.2, top_p 1.0, no
  max_tokens (provider default). `reasoning_effort` medium is set for gpt-5 only. Source: LRB
  `config/data_collector_proprietary_model_config.yaml`, `generators/generator.py`.
- **Graders.** LRB's own rule-based graders reproduce its stored scores on 100% of records for aime, gpqa, mmlupro and
  livemathbench (all 13 models). The other six datasets need an o3-mini or DeepSeek-V3 judge, code execution or an agentic
  harness, so they are out of scope.
- **Stored draws.** LRB's release (HF NPULH/LLMRouterBench `bench-release`) stores every response with prompt, score,
  completion tokens and cost. It is persisted at `s3://YOUR_BUCKET/p1_repeat_oracle_lrb/`.
- **Providers.** OpenRouter (several pinned to fp8 providers), private DeepSeek servers, and Intern's official API. The
  observed output caps are provider defaults: glm-4.6 65,536; deepseek-r1 about 32.7K; claude-sonnet-4 32,000;
  kimi-k2 16,384.

## Pool (8 of LRB's 13 models; the 5 not run, and why)
| model | how we run it | precision | max_tokens (= cap observed in LRB's release for that model) |
|---|---|---|---|
| claude-sonnet-4 | Bedrock `global.anthropic.claude-sonnet-4-20250514-v1:0` | provider | 32,000 |
| qwen3-235b-a22b-2507 | Bedrock `qwen.qwen3-235b-a22b-2507-v1:0` | provider | observed cap |
| deepseek-r1-0528 | self-hosted vLLM, `deepseek-ai/DeepSeek-R1-0528`, 8×H200 | FP8 (native) | observed cap (about 32.7K) |
| deepseek-v3-0324 | self-hosted, `deepseek-ai/DeepSeek-V3-0324`, 8×H200 | FP8 (native) | observed cap |
| deepseek-v3.1-terminus | self-hosted, `deepseek-ai/DeepSeek-V3.1-Terminus`, 8×H200 | FP8 (native) | observed cap |
| glm-4.6 | self-hosted, `zai-org/GLM-4.6-FP8`, 8×H100 | FP8 (LRB's provider: siliconflow fp8) | observed cap (65,536) |
| intern-s1 | self-hosted, `internlm/Intern-S1-FP8`, 4×H100 | FP8 | observed cap |
| qwen3-235b-a22b-thinking-2507 | self-hosted, `Qwen/Qwen3-235B-A22B-Thinking-2507-FP8`, 4×H100 | FP8 (LRB's provider: deepinfra fp8) | observed cap |

Not run, with the reason stated in every result:
- gemini-2.5-flash and gemini-2.5-pro: no API key.
- gpt-5 and gpt-5-chat: no API key; not on Bedrock.
- kimi-k2-0905: FP8 weights (about 1 TB) plus KV cache do not fit 8×H200; LRB used deepinfra fp4.

**Provider mismatch** (our vLLM FP8 vs LRB's provider) is checked, not assumed away. The gate below compares our draws
with LRB's stored draw.

## Questions (300, stratified, seed 0, frozen before generation)
All drawn from LRB's own rows. The `query` text is used verbatim, and gold comes from the release's `ground_truth`.

| task | n |
|---|---|
| aime | 60 (all) |
| livemathbench | 60 (of 121, seed 0) |
| gpqa | 90 (of 198, seed 0) |
| mmlupro | 90 (stratified by the subject named in the prompt, seed 0) |

The two orphan rows found by the investigation (arenahard 103, hle 1494) are not in these tasks. LRB's (dataset, index)
duplicates are resolved by keying on the release's exact prompt.

## Generation
- 10 independent draws per (question, model), with LRB's sampling settings above and the per-model max_tokens above.
  No response cache.
- stop_reason / finish_reason and token counts are recorded per call. Truncated outputs are graded as given and counted
  separately.
- API or server errors: up to 5 retries. A persistent failure is recorded as missing, not wrong.
- **LRB-convention secondary:** failures and empty outputs are scored 0, as LRB did, and reported as a sensitivity.

## Grading
LRB's own evaluator code (aime / livemathbench math grader, gpqa A–D regex, mmlupro A–J regex), unchanged, applied to
our outputs.

**Grader gate:** re-grading LRB's stored raw outputs for these 300 × 13 must reproduce LRB's stored scores 100%.

## Estimators (as `p1_repeat_oracle/PLAN.md`; macro over the 4 tasks)
1. **room₁(LRB)**: per-query oracle − task-level oracle on LRB's STORED single draw, for the 8-model sub-pool. This is
   the paper's quantity. It is also reported for all 13 models from the stored data, to show how the sub-pool compares.
2. **room₁(fresh)**: the same on our draw 0.
3. **Mean plug-in** over our 10 draws, and the paper-style k = 5 mean / fresh ratio (the paper's 87% estimator).
4. **Cross-fit (primary).** Select on draws 0–4, score on 5–9, then swap and average.
   - **Tie-break, pre-registered:** the model with higher task-level accuracy on the selection half. This was chosen
     because `p1_repeat_oracle` showed the cost tie-break sends 5/5 ties to cheap weak models.
   - The cost tie-break is reported as a sensitivity.

**Matched cost.** Costs are LRB's own per-model mean costs (from LRB usages), so the cost axis is the paper's. Rooms are
reported at every budget, i.e. oracles restricted to models no more expensive than the budget.

**CIs.** 2,000-sample bootstrap over questions, stratified by task.

**Retention** = cross-fit / room₁(LRB), and cross-fit / room₁(fresh).

## Gates and checks (fixed now)
- **Grader gate.** As above.
- **Provider-consistency check.** Per (model, task), our 10-draw mean accuracy vs LRB's stored-draw accuracy on the same
  questions. A model whose difference exceeds 10pp is flagged, and its results are reported with and without that model.
- **Failure accounting.** Per (model, task): LRB's stored failures and empties vs ours.

## Interpretation (fixed now)
- If the cross-fit room on LRB's pool stays clearly > 0 at the budgets where room₁(LRB) is large, LRB's oracle room is
  partly reproducible. Its size updates the paper's number.
- If it collapses, the paper's oracle room on these tasks is mostly generation luck.
- Scope in every sentence:
  - 4 rule-graded tasks;
  - 8 of 13 models;
  - FP8 self-hosting vs LRB's providers.

## Compute and cost
- **Self-hosted:** 6 models on 5 boxes.
  - H200: h200a, h200b, p5en (one DeepSeek each).
  - H100: p5new (GLM-4.6); p5 (Intern-S1 on GPUs 0–3, Qwen3-thinking on GPUs 4–7; two disjoint GPU sets, one job each).
  - Weights go to local NVMe.
- **Bedrock:** about 3,000 calls per model. Estimated about $100 for Claude Sonnet 4 and a few dollars for Qwen.
- **Pilot:** 20 questions × 8 models × 10 draws, to measure throughput, truncation and cost. The full run proceeds only if
  the projected time fits today. If not, the user is told before cutting draws or questions.

## Review log

### Review 1 (independent agent, 2026-10-31 ~15:00 HKT). All points accepted; this section supersedes the text above where they differ.

**Scope [B1, S2].**
- With 8 of 13 models, this is a SUB-POOL audit. It does not re-estimate the paper's 16.7pp within-task opportunity or
  19.6pp gap, and nothing in the paper is updated from it.
- Also reported:
  - stored-draw room₁ for 8 vs 13 models on these 4 tasks, at every budget;
  - the share of the paper's 10-task within-task room carried by these 4 tasks.
- The only post-review sentence allowed (fixed now): "On 8 of LRB's 13 models and 4 of its 10 tasks, X% of the
  single-draw room reproduces on fresh draws." Never "LRB's oracle room is Y% luck".
- If an OpenRouter key is provided (LRB's own provider for gpt-5, gpt-5-chat, gemini-2.5-pro/flash, kimi-k2-0905), the
  5 models are added under the same design. The 13-model result then becomes primary.

**Estimands [B3].**
- PRIMARY retention, all on our draws: cross-fit / mean over g = 0..9 of the single-draw room₁ on our draws.
- CO-PRIMARY, labelled provider-conditional: the paper's own oracle picks from LRB's stored draw (per-query argmax and
  task argmax) scored on our 10 fresh draws. This is the out-of-sample value of exactly the paper's room.
- room₁(LRB stored) is used only as a consistency check: its percentile within our 10 single-draw rooms.

**Provider consistency [S4].**
- Per (model, task), the stored draw is treated as an 11th draw. Exchangeability test: the stored draw's mean
  log-likelihood under our smoothed p̂[q, m] vs the leave-one-out distribution of our draws, permutation p-value, flag if
  p ≤ 0.05.
- Also reported: the accuracy difference with CI, and the completion-token, truncation and empty-output distributions,
  stored vs ours.
- Handling, fixed now: the primary analysis includes all models; "without flagged" is a sensitivity. If more than 2
  of the 8 models are flagged, the result is reported as provider-confounded and used for nothing.

**Sampling settings [B5].**
- Every request sets temperature 0.2, top_p 1.0, top_k −1, min_p 0, repetition_penalty 1. vLLM is started with
  `--generation-config vllm`, and the effective parameters are logged.
- Claude: if the API rejects temperature together with top_p, temperature only, and this is recorded.

**Thinking mode [B6].**
- Per model, from LRB's stored raw outputs and token counts, decide BEFORE launch whether reasoning was on, whether the
  graded text included it, and whether stored completion tokens include reasoning tokens. Then set the chat-template
  flag and the reasoning parser to match.
- Assert that no template injects a system prompt.
- Recorded in `MODEL_SETTINGS.md` before launch.

**max_tokens [S7].**
- Per model, count stored responses at the observed maximum.
- If the cap was binding (glm 65,536, r1 about 32,768, claude 32,000), use it. Otherwise use the model's documented
  maximum output, bounded by context length minus prompt length.
- vLLM max_model_len ≥ longest prompt + cap. Our truncation rate is reported next to LRB's.

**Estimator details [S8, S9, S10].**
- Tie-break: per-query ties go to the model with higher selection-half task accuracy; the task-level oracle's ties go
  to the cheaper model (as in `analyze.py`). At temperature 0.2, 5/5 ties are common, so this rule largely sets the result.
- Sensitivities: the cost tie-break, and a leave-one-draw-out cross-fit (select on 9 draws, score on 1, rotate).
- Costs are the paper's exact LRB per-model constants (`load_pool("LRB")["costs"]`). Budgets are model-subset budgets
  (8 steps), not the paper's hull budgets.
- The k = 5 "87%" estimator is reported as "room surviving averaging", never next to the cross-fit as comparable.
- If the result contradicts main-text l.700–707, the wording is decided with the user; no supplement argument
  (frozen-main-paper rule).

**Failures [S11].**
- Server/API errors after retries count as missing.
- Empty content, refusals and reasoning that uses up the budget are model behaviour, graded 0 as given.
- From LRB's stored draw, also reported: the share of room₁(LRB) coming from stored failures/empties, and room₁(LRB) with
  those cells excluded.

**Sample [S12].**
- aime all 60, livemathbench all 121, gpqa all 198, mmlupro 90 (stratified by the subject in the prompt, seed 0); 469 questions.
- The question list (key = exact prompt) is frozen and committed before the pilot.
- Gate: for every sampled row, the paper's pool score (AvengersPro JSONL) equals the release's stored score for all 13 models.

**Time rule [S13].**
- Wall-clock budget: generation must finish by 2026-10-31 15:00 UTC. If the pilot projects later, mmlupro n is reduced
  first.
- Models and tasks are never dropped. Never fewer than 8 draws (equal halves).
- Pilot outputs are reused, not analysed before the freeze.
- Boxes are pre-patched. Each launch is confirmed (START line, process, GPU memory).
- Risky throughput: Qwen3-thinking and Intern-S1 FP8 on 4×H100, and GLM at a 65k cap. Their concurrency is measured in the pilot.

**Draw independence [B14].**
- A distinct seed per (question, model, draw) for vLLM. Bedrock without any cache.
- The exact-duplicate rate across draws is reported per model. Above 50% identical on non-trivial tasks, analysis stops
  and this is investigated.

**Bedrock models [S15].**
- The same consistency check applies to Claude and Qwen on Bedrock, whose deployment is undisclosed. Streaming is used
  for long outputs.

**Labelling [N16].** Cross-pool comparisons with `p1_repeat_oracle` (default temperatures) are labelled: temperature 0.2
mechanically reduces luck.

## Deviations recorded during execution
- 2026-10-31 ~07:00 UTC. claude-sonnet-4 (20250514) has reached end of life on Bedrock: every profile and region returns
  ResourceNotFoundException. It is NOT run and not substituted. The run pool is 7 of LRB's 13 models unless an
  OpenRouter or Anthropic key is provided. Scope statements read "7 of 13".
- vLLM servers run with VLLM_USE_DEEP_GEMM=0 (the DeepGEMM kernels need nvcc ≥ 12.9). This is a serving-kernel choice
  and does not change model weights or sampling.
- 2026-10-31. User constraint: only Bedrock model APIs and self-hosted open weights may be used; no external APIs
  (OpenRouter/OpenAI/Google/Anthropic). Final pool = 7 of 13: deepseek-r1-0528, deepseek-v3-0324, deepseek-v3.1-terminus,
  glm-4.6, intern-s1, qwen3-235b-thinking-2507 (self-hosted FP8) and qwen3-235b-a22b-2507 (Bedrock).
  - Not run: gemini-2.5-flash/pro and gpt-5/gpt-5-chat (external APIs only), claude-sonnet-4 (EOL on Bedrock),
    kimi-k2-0905 (does not fit FP8; only an unofficial community 4-bit quantization exists).

## Amendment 2 (2026-10-31 ~07:30 UTC, user decision: Bedrock only, no self-hosting; before any full-run generation)
Self-hosting is dropped. The pool becomes the Bedrock-available versions of LRB's model families:

| LRB model | Bedrock model | match |
|---|---|---|
| qwen3-235b-a22b-2507 | qwen.qwen3-235b-a22b-2507-v1:0 | exact |
| deepseek-r1-0528 | deepseek.r1-v1:0 ("DeepSeek-R1", version not stated) | family |
| deepseek-v3.1-terminus (and v3-0324) | deepseek.v3-v1:0 ("DeepSeek-V3.1") | family |
| glm-4.6 | zai.glm-4.7 | successor |
| kimi-k2-0905 | moonshot.kimi-k2-thinking | family; thinking variant (LRB's is non-thinking) |
| claude-sonnet-4 | us.anthropic.claude-sonnet-4-5-20250929-v1:0 | successor (Sonnet 4 is EOL on Bedrock) |
| gpt-5 | us.openai.gpt-5.4 | successor (LRB used reasoning_effort medium; the same is requested if supported) |

Not available on Bedrock: qwen3-235b-thinking-2507, intern-s1, gemini-2.5-flash/pro, gpt-5-chat.

**What this changes.**
- It is NOT LRB's own pool. It is LRB's questions (the frozen 469), LRB's exact prompts, LRB's sampling (temperature 0.2,
  top_p 1.0 where accepted) and LRB's graders, on Bedrock versions of 7 of LRB's model families. It does not re-estimate
  the paper's LRB room.
- The only post-review sentence allowed: "With LRB's questions, prompts, sampling and graders, on the Bedrock versions of 7 of
  LRB's model families, X% of the single-draw room reproduces on fresh draws."
- **Kept.** The primary all-ours retention (cross-fit / mean of the 10 single-draw rooms), the cost tie-break and
  leave-one-out sensitivities, the k = 5 estimator, draw independence (no cache; distinct requests), the duplicate rate, and
  the failure accounting.
- **Costs.** For the matched-cost axis we use the Bedrock list price × our measured mean tokens (like `p1_repeat_oracle`).
  The LRB constants do not apply to substitute models.
- **Dropped** (they need LRB's stored draw of the same model): the paper-picks co-primary, the exchangeability test, and
  room₁(LRB) percentile checks. Exception: for the one exact match (Qwen3-235B-2507) the exchangeability test and the stored
  vs ours accuracy are still reported, as a provider check.
- **max_tokens.** Each Bedrock model's documented maximum output (or 32,768 if larger; never below LRB's binding cap
  where one existed). Truncation is recorded and reported.
- **Time.** About 469 × 10 × 7 = 32,830 Bedrock calls; the pilot projects the time first. The cut order is unchanged.

## Amendment 3 (2026-10-31, after review of Amendment 2; supersedes it where they differ; before any full-run generation)
- **Framing.** A SENSITIVITY CHECK of `p1_repeat_oracle` (3b), not a second pool. Its one question: does 3b's finding (about
  two-thirds or more of single-draw room is luck) survive LRB's own temperature 0.2, prompts and graders? Lower
  temperature mechanically reduces luck; that is what is tested.
- **Pool: 6 models, 6 families.**
  - Qwen3-235B-2507 (exact), DeepSeek-R1, DeepSeek-V3.1 (one model standing in for LRB's v3-0324 and v3.1-terminus;
    never implied to cover both), GLM-4.7, Claude Sonnet 4.5, GPT-5.4.
  - Kimi-K2-thinking is DROPPED: LRB's Kimi is non-thinking, and no non-thinking Kimi on Bedrock matches it.
- **max_tokens.** cap = min(Bedrock documented maximum output, max(32,768, LRB's binding cap for the family)). The value per
  model is probed and written into `MODEL_SETTINGS.md` before the pilot. Streaming is used for long outputs.
- **Sampling.**
  - Per model, probe and freeze a table of the parameters actually sent and accepted: temperature 0.2, top_p 1.0; Claude
    temperature-only; GPT-5.4 reasoning_effort medium if supported, else default.
  - The post-review says "LRB's sampling where the API accepts it (k of 6 models)".
- **Post-review sentence (fixed now).** "With LRB's questions, prompts, graders and (where accepted) sampling, on the Bedrock
  versions of 6 of LRB's model families, the cross-fitted room (select on 5 draws, score on 5; per-query ties to the
  higher-task-accuracy model) is X% of the mean single-draw room at budget(s) B." LRB's stored-draw room₁ on these 4 tasks is
  reported as context only, never as a denominator.
- **Cost axis.** Bedrock list price × measured mean tokens. GPT-5.4 is not in the AWS Pricing API, so 3b's assumed
  $5 / $20 per 1M tokens is reused and stated, and budget membership depends on it.
