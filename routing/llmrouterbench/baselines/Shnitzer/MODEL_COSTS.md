# Synthetic per-token costs for Shnitzer benchmark

Costs assigned proportional to active model size, in USD per 1k tokens
(roughly matching 2024-era TogetherAI / OpenAI pricing tiers):

| Model | Size (B) | Cost ($/1k tok) |
|---|---|---|
| google/flan-t5-xl | 3 | 0.10 |
| prakharz/dial-flant5-xl | 3 | 0.10 |
| google/ul2 | 20 | 0.20 |
| google/flan-ul2 | 20 | 0.20 |
| meta-llama/llama-2-7b | 7 | 0.20 |
| meta-llama/llama-2-7b-chat | 7 | 0.20 |
| ibm/mpt-7b-instruct | 7 | 0.20 |
| togethercomputer/gpt-jt-6b-v1 | 6 | 0.20 |
| google/flan-t5-xxl | 11 | 0.30 |
| bigscience/mt0-xxl | 13 | 0.30 |
| meta-llama/llama-2-13b | 13 | 0.30 |
| meta-llama/llama-2-13b-chat | 13 | 0.30 |
| meta-llama/llama-2-13b-chat-beam | 13 | 0.30 |
| eleutherai/gpt-neox-20b | 20 | 0.40 |
| salesforce/codegen-16b-mono | 16 | 0.40 |
| bigcode/starcoder | 15 | 0.40 |
| tiiuae/falcon-40b | 40 | 0.80 |
| meta-llama/llama-2-70b | 70 | 1.40 |
| meta-llama/llama-2-70b-chat | 70 | 1.40 |

Costs are synthetic, used only to define a budget axis; actual experimentation
uses these as input-token-count-independent per-call costs (for simplicity,
each query costs $cost_m for model m, regardless of length).
