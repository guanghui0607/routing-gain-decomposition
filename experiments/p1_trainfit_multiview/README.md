# Train-only seven-view PCA headline

This experiment closes the representation confound in the paper's primary
LLMRouterBench estimate.

The shipped router uses a rich seven-encoder, 9,088-dimensional representation
reduced to PCA-96, but the previously reported leak-free redraw replaced that
representation with raw MiniLM. That changed two things at once: preprocessing
leakage and router strength. Here the seven raw views are regenerated, then
standardization and PCA-96 are fitted independently inside the training side of
each of the eight task-stratified splits. Three router heads are fitted per
split. The exact matched-budget hull and the out-of-split predicted-task
comparator are otherwise unchanged.

## Seven views

| component | model | dimension |
|---|---|---:|
| `e5_mistral` | `intfloat/e5-mistral-7b-instruct` | 4096 |
| `bge_large` | `BAAI/bge-large-en-v1.5` | 1024 |
| `mini_lm` | `sentence-transformers/all-MiniLM-L6-v2` | 384 |
| `mpnet_base` | `sentence-transformers/all-mpnet-base-v2` | 768 |
| `nomic_v1p5` | `nomic-ai/nomic-embed-text-v1.5` | 768 |
| `bge_m3` | `BAAI/bge-m3` | 1024 |
| `ml_e5_large` | `intfloat/multilingual-e5-large-instruct` | 1024 |

Every view is L2-normalized before concatenation. For every redraw, both the
column standardizer and randomized PCA are fitted on that redraw's training
queries only. No test row enters either fitted transform.

## Commands

Generate all raw components on a GPU host:

```bash
python experiments/p1_trainfit_multiview/scripts/embed_components.py \
  --output-dir experiments/p1_trainfit_multiview/results/components
```

Components can be generated independently on parallel hosts:

```bash
python experiments/p1_trainfit_multiview/scripts/embed_components.py \
  --only e5_mistral bge_large \
  --output-dir experiments/p1_trainfit_multiview/results/components
```

Run the full nested audit:

```bash
python experiments/p1_trainfit_multiview/scripts/trainfit_multiview_hull.py \
  --component-dir experiments/p1_trainfit_multiview/results/components \
  --draws 8 --head-seeds 3
```

The JSON output retains every budget row, every split/head prediction, the
train-only PCA diagnostics, the true-task residual, and the deployable
predicted-task residual.

## Independent re-embedding replication

The seven component matrices were independently regenerated on 2026-09-02 on
an NVIDIA L4 host, then passed through the same eight-split by three-head
train-only PCA-96 audit. This run is retained as a version-sensitivity
replication because model snapshots and library versions may differ from the
committed component cache; it does not replace the committed primary result.

For router minus the out-of-split predicted-task policy, the independent run
reports:

- mean: `-0.2308 pp`
- descriptive split-bootstrap 95% interval: `[-0.7209, +0.2717] pp`
- split range: `[-1.2740, +0.8538] pp`
- corrected repeated-holdout one-sided 95% upper bound: `+0.8671 pp`

The mean shifts by `-0.2340 pp` from the committed `+0.0033 pp` result, so the
near-zero magnitude is stable while the sign is not.

Artifacts:

- `results/reproduction_g6_20260902/trainfit_multiview_hull_LRB.json`
- `results/reproduction_g6_20260902/predictions/LRB/trainfit_multiview_pca96/`
- `results/reproduction_g6_20260902_environment.txt`
- `results/component_sha256_g6_20260902.txt`
- `results/components/manifest.json`
