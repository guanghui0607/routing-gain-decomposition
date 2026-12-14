# Retrieval-augmented router (kNN over training queries)

Hypothesis: the supervised 13-head MLP has only ~14% top-1 oracle-match rate because the softmax classifier is a bottleneck on intra-dataset ranking. A kNN-over-train retrieval router transfers the oracle signal directly; each test query sums cosine-weighted votes from its top-K nearest train neighbours' oracle models.

Oracle convention: cheapest-correct per query, with score-argmax fallback when no model is correct (matches `cross_seed_ensemble._oracle_pick`).

## llmrouterbench
- n_train=8710  n_test=3738  n_models=13
- K grid: [3, 5, 10, 20, 50]   w grid: [0.0, 0.3, 0.5, 0.7, 1.0]

| budget | BCE baseline (sup, 5-seed mean +/- std) | retrieval-only (best K, lam) | retrieval+sup fusion (best K, w, lam) |
|---|---|---|---|
| <=$10 | 55.60% +/- 0.79 | 55.00% (K=20, lam=3.0, $8.34) | 58.09% (K=20, w=0.7, lam=5.0, $9.68) |
| <=$20 | 59.91% +/- 0.47 | 55.00% (K=20, lam=3.0, $8.34) | 60.27% (K=3, w=1.0, lam=2.0, $14.20) |
| <=$50 | 61.23% +/- 0.62 | 55.95% (K=3, lam=0.0, $36.68) | 61.23% (K=3, w=1.0, lam=1.5, $33.21) |
| <=$100 | 66.45% +/- 0.73 | 55.95% (K=3, lam=0.0, $36.68) | 67.09% (K=3, w=1.0, lam=0.3, $97.71) |
| unconstrained | 68.02% +/- 0.54 | 55.95% (K=3, lam=0.0, $36.68) | 68.58% (K=3, w=1.0, lam=0.0, $126.19) |

**Top-1 oracle match rate** -- supervised BCE baseline ~= 14.00%; retrieval-only best K=50: 49.49%. Per-K: K=3: 39.33%, K=5: 42.96%, K=10: 46.25%, K=20: 48.58%, K=50: 49.49%.

**Best fusion (unconstrained)**: K=3, w=1.0, lam=0.0, Macro=68.58%, cost=$126.19.

### Per-dataset Macro Acc at unconstrained (supervised seed42 lam=0  vs  best fusion K=3, w=1.0, lam=0.0)

| dataset | BCE (sup seed42) | best fusion | delta (pp) |
|---|---|---|---|
| aime | 83.33% | 83.33% | +0.00 |
| **arenahard** | 77.43% | 77.43% | +0.00 |
| gpqa | 86.67% | 86.67% | +0.00 |
| **hle** | 25.46% | 25.46% | +0.00 |
| livecodebench | 84.23% | 84.23% | +0.00 |
| livemathbench | 72.97% | 72.97% | +0.00 |
| mmlupro | 88.00% | 88.00% | +0.00 |
| **simpleqa** | 59.48% | 59.48% | +0.00 |
| **swe-bench** | 38.00% | 38.00% | +0.00 |
| **tau2** | 70.24% | 70.24% | +0.00 |

### Per-dataset Macro Acc at <=$10 (supervised seed42 lam=0  vs  best fusion K=20, w=0.7, lam=5.0)

| dataset | BCE (sup seed42) | best fusion | delta (pp) |
|---|---|---|---|
| aime | 83.33% | 77.78% | -5.56 |
| **arenahard** | 77.43% | 75.66% | -1.77 |
| gpqa | 86.67% | 71.67% | -15.00 |
| **hle** | 25.46% | 10.19% | -15.28 |
| livecodebench | 84.23% | 63.41% | -20.82 |
| livemathbench | 72.97% | 70.27% | -2.70 |
| mmlupro | 88.00% | 84.78% | -3.22 |
| **simpleqa** | 59.48% | 54.31% | -5.16 |
| **swe-bench** | 38.00% | 24.00% | -14.00 |
| **tau2** | 70.24% | 48.81% | -21.43 |

(Rows in **bold** are hypothesis-target datasets: tau2, simpleqa, swe-bench, hle, arenahard.)

**LLMRouterBench <=$10 vs AP (56.42 +/- 1.09)**: retrieval-only best = 55.00% (delta=-1.42pp), fusion best = 58.09% (delta=+1.67pp, +1.54 sigma).

## routerbench
- n_train=25240  n_test=10853  n_models=11
- K grid: [3, 5, 10, 20, 50]   w grid: [0.0, 0.3, 0.5, 0.7, 1.0]

| budget | BCE baseline (sup, 5-seed mean +/- std) | retrieval-only (best K, lam) | retrieval+sup fusion (best K, w, lam) |
|---|---|---|---|
| <=$1 | 26.12% +/- 0.06 | 46.58% (K=3, lam=0.025, $0.98) | 50.77% (K=3, w=0.3, lam=0.7, $0.99) |
| <=$2 | 63.03% +/- 0.15 | 47.44% (K=3, lam=0.0, $1.21) | 62.29% (K=50, w=0.7, lam=0.3, $1.41) |
| <=$3 | 65.55% +/- 0.25 | 47.44% (K=3, lam=0.0, $1.21) | 65.67% (K=3, w=1.0, lam=5.0, $2.23) |
| <=$5 | 70.13% +/- 0.51 | 47.44% (K=3, lam=0.0, $1.21) | 67.98% (K=3, w=1.0, lam=0.3, $4.02) |
| <=$10 | 71.87% +/- 0.47 | 47.44% (K=3, lam=0.0, $1.21) | 67.98% (K=3, w=1.0, lam=0.3, $4.02) |
| unconstrained | 79.55% +/- 0.06 | 47.44% (K=3, lam=0.0, $1.21) | 79.64% (K=3, w=1.0, lam=0.0, $32.59) |

**Top-1 oracle match rate** -- supervised BCE baseline ~= 14.00%; retrieval-only best K=50: 36.17%. Per-K: K=3: 31.33%, K=5: 32.25%, K=10: 33.89%, K=20: 35.04%, K=50: 36.17%.

**Best fusion (unconstrained)**: K=3, w=1.0, lam=0.0, Macro=79.64%, cost=$32.59.

---

Artifacts:
- `routing/llmrouterbench/router_data/retrieval_router_llmrouterbench.json`
- `routing/llmrouterbench/router_data/retrieval_router_fusion_llmrouterbench.json`
- `routing/llmrouterbench/router_data/retrieval_router_routerbench.json`
- `routing/llmrouterbench/router_data/retrieval_router_fusion_routerbench.json`
- `routing/llmrouterbench/router_data/retrieval_router.report.md`