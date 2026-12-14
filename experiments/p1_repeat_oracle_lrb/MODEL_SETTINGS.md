# MODEL_SETTINGS — T1, Bedrock-only design (PLAN.md Amendment 3)

Frozen 2026-10-31 ~07:30 UTC, BEFORE the pilot. Probes: `scripts/probe_bedrock.py` and `scripts/probe_bedrock2.py`, run
from the CPU worker against us-west-2. Raw probe results: `results/probe_bedrock.json`, `results/probe_bedrock2.json`.
An earlier self-hosted design was stopped before any full run, and none of its generations are used.

## Common to every request
- Bedrock Converse **streaming** (`converse_stream`), region us-west-2. Each draw is a single user turn equal to LRB's
  `query`, verbatim. No system message, no cachePoint (no prompt or response caching), and no seed (Converse has none).
  Draws are independent requests.
- top_k / min_p / repetition_penalty are not sendable through Converse, so provider defaults apply. Qwen's
  additionalModelRequestFields rejects `top_k: -1` (it expects u8), so it is not sent.
- Retries: ≤ 5 per (qid, draw), with a 5·attempt-second backoff. Throttling backs off without consuming retries (cap 60
  waits) and is counted per row. A persistent error is recorded as `status=missing`.
- Recorded per row: text, reasoning (when the API streams reasoningContent), stopReason, input/output tokens, latency,
  attempts, throttles, and the exact request parameters (`request`).
- Truncated = stopReason `max_tokens`. Truncated rows are graded as given.

## Per model (params actually sent and accepted)

| our tag | Bedrock modelId | LRB family | temperature | top_p | other | Bedrock max output (probed) | LRB binding cap (family) | **cap = min(doc, max(32768, LRB cap))** | thinking / graded text |
|---|---|---|---|---|---|---|---|---|---|
| qwen3-235b-a22b-2507 | `qwen.qwen3-235b-a22b-2507-v1:0` | exact | 0.2 | 1.0 | — | 262,144 | none (max 14,691, 1 row) | **32,768** | non-thinking (as LRB); graded = text |
| deepseek-r1 | `us.deepseek.r1-v1:0` (inference profile; the bare `deepseek.r1-v1:0` rejects on-demand) | deepseek-r1-0528 (version unstated on Bedrock) | 0.2 | 1.0 | — | 32,768 (32,778 rejected) | 32,778 prompt+completion (binding) | **32,768** | reasoning streamed separately as reasoningContent. LRB's R1 graded text INCLUDED `<think>…</think>`, so **graded = `<think>\n{reasoning}\n</think>\n\n{text}`** (primary). Content-only is graded too, as a sensitivity |
| deepseek-v3.1 | `deepseek.v3-v1:0` ("DeepSeek-V3.1") | v3.1-terminus / v3-0324 (stands in for one; never implied to cover both) | 0.2 | 1.0 | — | 163,840 | none (max 15,335 / 6,714) | **32,768** | non-thinking by default (no reasoningContent; same as LRB's non-thinking V3.x); graded = text |
| glm-4.7 | `zai.glm-4.7` | glm-4.6 (successor) | 0.2 | 1.0 | — | 202,752 | 65,536 (binding; 156 rows) | **65,536** | **thinking cannot be turned on through Bedrock.** No reasoningContent with `thinking:{type:enabled}`, `enable_thinking`, `chat_template_kwargs.enable_thinking` or `reasoning_effort`, and output tokens are about the same as the visible text, so there is no hidden reasoning. Unknown fields are silently accepted, so the toggles are not honoured. LRB's GLM-4.6 ran with thinking ON. **Deviation: GLM-4.7 runs non-thinking.** graded = text |
| claude-sonnet-4.5 | `us.anthropic.claude-sonnet-4-5-20250929-v1:0` | claude-sonnet-4 (successor; Sonnet 4 is EOL on Bedrock) | 0.2 | **not sent** (API: "temperature and top_p cannot both be specified") | — | 64,000 | 32,000 (binding, 1 row) | **32,768** | no extended thinking (as LRB); graded = text |
| gpt-5.4 | `us.openai.gpt-5.4` | gpt-5 (successor) | **not sent** ("doesn't support the temperature field") | **not sent** ("doesn't support the topP field") | `additionalModelRequestFields: {"reasoning": {"effort": "medium"}}`. This form is validated (a bogus value is rejected with the list none/low/medium/high/xhigh/max). The flat `reasoning_effort` field is silently ignored, so it is NOT used | 131,072 | none (max 32,217, 1 row) | **32,768** | reasoning is hidden (not streamed), and output tokens include it. graded = text (as LRB's gpt-5) |

**LRB's sampling (temperature 0.2 + top_p 1.0) is accepted in full by 4 of 6 models** (Qwen, R1, V3.1, GLM-4.7). Claude accepts temperature 0.2 only. GPT-5.4 accepts neither, so it
runs at its fixed default sampling with reasoning effort medium (LRB also set medium for gpt-5). For the post-review:
"LRB's sampling where the API accepts it": temperature 0.2 on 5 of 6 models, top_p 1.0 on 4 of 6.

## Other recorded deviations
- claude-sonnet-4 → claude-sonnet-4.5, gpt-5 → gpt-5.4, glm-4.6 → glm-4.7 (non-thinking), and deepseek-r1-0528 →
  Bedrock "DeepSeek-R1" (version unstated). Only Qwen3-235B-2507 is an exact match.
- The Qwen rows generated before Amendment 3 (stopped run, cap 16,384) are NOT reused, because the cap differs. They are
  regenerated at 32,768 and kept on S3 under `bedrock_qwen3-235b-a22b-2507_stopped/` for the record only.
- Costs: Bedrock list price × measured tokens (Amendment 3). GPT-5.4 uses the assumed $5 / $20 per 1M tokens. The
  analysis computes this; the generation records tokens only.
