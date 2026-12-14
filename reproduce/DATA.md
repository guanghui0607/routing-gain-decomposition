# Data availability and regeneration

All inputs are derived from **public** benchmarks; nothing here is primary
data we collected (except the OpenRouterBench *slice* definition, which is a
filter over a public HuggingFace dataset). The repository excludes the large
correctness tables, public-source parquet files, and cached embeddings from
version control; this file says where each comes from and how to regenerate it.

## Rebuild in three steps (what `run_headline.sh` needs)

`reproduce/run_headline.sh` exits early if the cached inputs are absent. It
needs exactly three things, and each has a section below:

1. **Correctness + cost tables** for the two headline pools —
   `baselines/AvengersPro/data/seed42_split0.7/{train,test}.jsonl` (LRB) and
   `baselines/RouterBench/data/seed42_split0.7/{train,test}.jsonl` (RB). Both
   have exact builders: `baselines/AvengersPro/convert.py` and
   `scripts/prepare_routerbench.py`. See *Correctness + cost tables* below,
   including the verified rebuild deltas and the one disclosed snapshot drift.
2. **Query embeddings** — the MiniLM caches, via
   `reproduce/make_embeddings.py`. Needed only as input to step 3; the headline
   numbers use MiniLM and are fully regenerable offline. See *Query
   embeddings*.
3. **Router predictions** — `router_data/supervised_pca96_seed42.p_te.npz`
   (LRB) and `router_data/routerbench/supervised_seed42.p_te.npz` (RB),
   produced by training the BCE head on the step-2 embeddings with the
   hyperparameters recorded under *Router predictions* below.

Steps 1–3 are all that the headline estimand depends on. `run_all.sh` covers
the robustness checks and additionally wants the other pools (EmbedLLM,
FusionBench, SPROUT, OpenRouterBench-mixed, Shnitzer), the non-MiniLM encoders, and —
for the answer-level and GPU rows — the Bedrock traces under
`archive/paper_v2/`, which are not part of this release.

## Correctness + cost tables (per benchmark)

Each `routing/llmrouterbench/baselines/<NAME>/data/seed42_split0.7/{train,test}.jsonl`
is a 70/30 seed-42 split of a public benchmark's per-(query, model)
correctness and cost:

| our NAME | public source | citation | builder in this repo |
|---|---|---|---|
| RouterBench | RouterBench (HF: `withmartian/routerbench`, `routerbench_0shot.pkl`) | arXiv:2403.12031 | **`scripts/prepare_routerbench.py`** |
| AvengersPro (= LRB / LLMRouterBench frontier pool) | LLMRouterBench (HF: `NPULH/LLMRouterBench`, `bench-release.tar.gz`) | arXiv:2601.07206 | **`baselines/AvengersPro/convert.py`** |
| EmbedLLM | EmbedLLM (112 models) | arXiv:2410.02223 | — (see recipe below) |
| FusionBench | FusionFactory | arXiv:2507.10540 | — (see recipe below) |
| SPROUT | CARROT-LLM-Routing/SPROUT (Hugging Face) | arXiv:2502.03261 | `baselines/sprout/build_matrix.py` |
| OpenRouterBench-mixed / -small | OpenRouterBench (HF: `NPULH/OpenRouterBench`) | our complete-table slice | `baselines/OpenRouterBench-mixed/convert.py` (exact filter) |
| Shnitzer | Shnitzer et al. open-LLM collection | arXiv:2309.15789 | `baselines/Shnitzer/convert.py` |

Each record is `{query, dataset, records:{model:score}, usages:{model:{cost}}}`.
The two **headline** pools (LRB, RB) have exact builders, listed above and
verified below. For the pools without one, the recipe is: download the source
benchmark, keep per-(query,model) score+cost, and apply a 70/30 split with
`numpy` seed 42 grouped by dataset, following one of the shipped converters.

**SPROUT** uses its official train/validation/test parquet splits rather than a
new 70/30 split. Download the public `CARROT-LLM-Routing/SPROUT` parquet shards
into `baselines/sprout/`, then run `baselines/sprout/build_matrix.py`.
The builder emits `sprout_matrix.npz`, preserves the 13 released model
columns, merges the duplicate `lighteval/MATH/all/test` label into
`lighteval/MATH/all`, and computes per-query dollar costs from CARROT Table 2's
input/output token prices.

### Verified provenance of the two headline pools

Both builders were re-run from the public sources on 2026-07-29 and compared
against the shipped `{train,test}.jsonl`:

**RouterBench** — `ROUTERBENCH_PKL=/path/to/routerbench_0shot.pkl python3
scripts/prepare_routerbench.py` reproduces the committed split **exactly**:
same query set in both halves (25234 / 10852 unique queries; the files carry
25240 / 10853 rows, i.e. a handful of duplicated prompts), **0 cell mismatches
of 793892**. Note `MIN_DS_SIZE = 100` yields **67** datasets, not the "86 -> 32"
in that script's docstring (stale comment; 67 is what the committed data and the
paper use).

**LRB / AvengersPro** — `LRB_SRC=<extracted bench-release> python3
baselines/AvengersPro/convert.py verify` recovers **12446 of 12448** queries
with **6 score and 12 cost mismatches out of 161520** compared (query, model)
cells (0.004% / 0.007%). Effect on headline quantities: per-model macro accuracy
moves at most 0.013pp, best-single +0.007pp, oracle +0.013pp. Source pin:
revision `0e5af1b84bf7`, `bench-release.tar.gz` sha256
`b79f8cde1a6f029c2efa663a3a3b6f7748defb22341fe59f328cebef6648c8f1` (1.28 GB;
the identical tarball is mirrored at `NPULH/OpenRouterBench`).

*Known snapshot drift, disclosed:* the public Dec-2025 tarball is one model-run
short of the snapshot our tables were built from — `tau2/test` has no
`gpt-5-chat` directory, so a rebuild from the public source covers 12 of 13
models on tau2 (278 queries, 2.2% of the pool), and `swe-bench/verified` names
that model's sibling `qwen3-235b-a22b-thinking` without the `-2507` suffix (the
builder maps it). The one large-looking rebuild difference — `gpt-5-chat` macro
47.06 -> 52.30 — is *entirely* tau2 leaving the macro average, not a data
disagreement: `gpt-5-chat` scores 0.00 on tau2 in the shipped table, and 47.06
is the 10-dataset macro versus 52.29 over the other nine.

`convert.py` writes to the shipped path by default; set `LRB_OUT` to rebuild
into a scratch directory and diff instead of overwriting.

## Query embeddings (derived)

`routing_artifacts/*.npy` are sentence-encoder embeddings of the **same public
queries**, in train+test concatenation order:

| file | encoder | dim |
|---|---|---|
| `ec2_minilm_384d.npy` and `minilm_384d.npy` (LRB), `routerbench_minilm_384d.npy` (RB) | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `titan_v2.npy` | Amazon Titan Text Embeddings v2 | 1024 |
| `cohere_v4.npy` | Cohere embed v4 | 1536 |
| `pca_sweep_wide/multiview_pca96.npy` | PCA-96 of the standardised multiview stack (a *fitted* projection, unlike the rows above) | 96 |
| `qwen7b_prefill_acts.npy` | Qwen2.5-7B mean-pooled prefill activations | 3584 |
| `baselines/*/emb_minilm_384d.npy`, `emb_768d.npy` | MiniLM-L6 / a 768-d encoder | 384 / 768 |
| `sprout_minilm_384d.npy` | `sentence-transformers/all-MiniLM-L6-v2` over the official SPROUT train+test order | 384 |

Regenerate the MiniLM embeddings with `reproduce/make_embeddings.py` (Titan/Cohere
need the respective API keys; the paper's headline numbers use MiniLM and are
fully regenerable offline). Verified: a fresh regeneration matches the shipped
`ec2_minilm_384d.npy` at mean cosine $0.97$ (not bitwise-identical across
sentence-transformers/torch versions and hardware, which is expected); the
downstream MI/decomposition numbers are insensitive to this drift. The two LRB
MiniLM caches are two runs of the same encoder on the same queries (mean cosine
$0.969$, the same version/hardware drift); `decomp/leakfree_redraw.py` reads
`minilm_384d.npy`.

Regenerate the SPROUT cache after building `sprout_matrix.npz`:

```bash
python experiments/p1_sprout_gphi/scripts/prepare_sprout_embeddings.py
```

Note the last row is not a per-query encoding: `multiview_pca96.npy` is the
shipped 96-d basis, fit and standardised on the committed train half. That is
what makes it the *leaky* contrast row in the leak-free re-draw table, and why
the other rows there use raw caches only.

## Router predictions

`router_data/*.p_te.npz` hold `p_te` (supervised-head predicted per-model
correctness), `te_score` (true correctness), `cost_by_m`, `models`. Regenerate
by training the BCE head (hyperparameters in paper App. "Faithful baselines":
MLP 256×2, dropout 0.1, lr 2e-4, wd 1e-5, batch 256, 80 epochs, AdamW) on the
train split embeddings.
