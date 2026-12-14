# Retrieval-as-features (D) + retrieval-distill (H) sweep report

Benchmark: LLMRouterBench (8710 train, 3738 test, 13 models, PCA-96 multi-view).
Retrieval teacher: K=20 kNN over L2-normed embeddings, cosine-weighted oracle votes.
Sanity check -- argmax(p_ret_te) top-1 oracle match at K=20: 48.58% (matches prior sweep).
                 argmax(p_ret_tr) LOO top-1 oracle match at K=20: 48.75%.

## a) 5-seed per-budget Macro Acc: BCE baseline vs Configs A/B/C/D

| budget | BCE (96-dim) | A (D_only_bce_feat) | B (H_only_a0.3) | C (H_only_a0.5) | D (DplusH_a0.3_feat) |
|---|---|---|---|---|---|
| <=$10 | 55.60 +/- 0.79 | 56.71 +/- 1.38 (+0.70 sigma) | 53.53 +/- 0.63 (-2.04 sigma) | 52.71 +/- 0.79 (-2.57 sigma) | 54.08 +/- 0.47 (-1.65 sigma) |
| <=$20 | 59.91 +/- 0.47 | 60.51 +/- 0.33 (+1.04 sigma) | 53.96 +/- 0.51 (-8.61 sigma) | 52.80 +/- 0.76 (-7.94 sigma) | 54.47 +/- 0.43 (-8.58 sigma) |
| <=$50 | 61.23 +/- 0.62 | 61.05 +/- 0.57 (-0.21 sigma) | 55.21 +/- 0.50 (-7.57 sigma) | 55.21 +/- 0.38 (-8.29 sigma) | 55.78 +/- 0.49 (-6.91 sigma) |
| <=$100 | 66.45 +/- 0.73 | 66.06 +/- 0.50 (-0.44 sigma) | 55.21 +/- 0.50 (-12.73 sigma) | 55.21 +/- 0.38 (-13.69 sigma) | 55.78 +/- 0.49 (-12.17 sigma) |
| unconstrained | 68.02 +/- 0.54 | 67.88 +/- 0.55 (-0.18 sigma) | 55.21 +/- 0.50 (-17.33 sigma) | 55.21 +/- 0.38 (-19.27 sigma) | 55.78 +/- 0.49 (-16.71 sigma) |

(sigma values: (mean_cfg - mean_bce) / sqrt(s_cfg^2 + s_bce^2), classical combined stderr.)

## b) Seed-42 top-1 oracle-match rate (argmax p_te vs cheapest-correct oracle)

| config | top-1 oracle match |
|---|---|
| BCE baseline (prior) | ~14.00% |
| retrieval-only (K=20) | 48.58% |
| A (D_only_bce_feat) | 13.78% |
| B (H_only_a0.3) | 50.45% |
| C (H_only_a0.5) | 50.48% |
| D (DplusH_a0.3_feat) | 50.40% |

## d) Cost at lambda=0 per seed (<$80 mean flagged as collapse)

| config | seed0 | seed1 | seed2 | seed3 | seed42 | mean | flag |
|---|---|---|---|---|---|---|---|
| A (D_only_bce_feat) | $123.02 | $127.56 | $128.64 | $119.79 | $128.25 | $125.45 | ok |
| B (H_only_a0.3) | $29.64 | $30.05 | $28.67 | $30.55 | $29.91 | $29.76 | COLLAPSE |
| C (H_only_a0.5) | $28.85 | $29.99 | $28.88 | $29.49 | $28.87 | $29.22 | COLLAPSE |
| D (DplusH_a0.3_feat) | $29.82 | $28.84 | $29.20 | $29.92 | $29.40 | $29.44 | COLLAPSE |

## Summary: best config by budget

- <=$10: best is **A (D_only_bce_feat)** at 56.71 +/- 1.38  (BCE baseline = 55.60 +/- 0.79)
- <=$20: best is **A (D_only_bce_feat)** at 60.51 +/- 0.33  (BCE baseline = 59.91 +/- 0.47)
- <=$50: best is **A (D_only_bce_feat)** at 61.05 +/- 0.57  (BCE baseline = 61.23 +/- 0.62)
- <=$100: best is **A (D_only_bce_feat)** at 66.06 +/- 0.50  (BCE baseline = 66.45 +/- 0.73)
- unconstrained: best is **A (D_only_bce_feat)** at 67.88 +/- 0.55  (BCE baseline = 68.02 +/- 0.54)

## Key questions

- **<=$10 vs AP (56.42 +/- 1.09)**: best config = **D_only_bce_feat** at 56.71 +/- 1.38 (delta = +0.29pp, +0.17 sigma vs AP).
  Vs retrieval fusion <=$10 (58.09): delta = -1.38pp.
- **<=$50 vs prior distill (63.13 +/- 0.61)**: best config = **D_only_bce_feat** at 61.05 +/- 0.57 (delta = -2.08pp, -2.50 sigma).
- **Unconstrained vs BCE baseline (68.02 +/- 0.54)**: best config = **D_only_bce_feat** at 67.88 +/- 0.55 (delta = -0.14pp, -0.18 sigma).

## Artifacts

- `routing/llmrouterbench/router_data/retrieval_features_k20_llmrouterbench.npz`
- `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat.json`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat_seed0.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat_seed1.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat_seed2.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat_seed3.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_D_only_bce_feat_seed42.p_te.npz`
- `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3.json`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3_seed0.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3_seed1.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3_seed2.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3_seed3.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.3_seed42.p_te.npz`
- `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5.json`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5_seed0.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5_seed1.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5_seed2.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5_seed3.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_H_only_a0.5_seed42.p_te.npz`
- `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat.json`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat_seed0.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat_seed1.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat_seed2.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat_seed3.p_te.npz`
  - `routing/llmrouterbench/router_data/supervised_retrdistill_DplusH_a0.3_feat_seed42.p_te.npz`
- `routing/llmrouterbench/precompute_retrieval_features.py`
- `routing/llmrouterbench/retrieval_distill_sweep.py`
- `routing/llmrouterbench/retrieval_distill_report.py`
- `routing/llmrouterbench/supervised_router.py` (extended with `bce_retrieval_distill` loss and `--retrieval-features-as-input` flag)