# Stacked supervised-head report (LLMRouterBench, 5 seeds)

One-line reproduce command for S1 (main stacked config, seed=42):

```
python routing/llmrouterbench/supervised_router.py --train-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/train.jsonl --test-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/test.jsonl --embedding-cache routing_artifacts/pca_sweep_wide/multiview_pca96.npy --hidden 256 --depth 3 --dropout 0.1 --lr 2e-4 --weight-decay 1e-5 --batch-size 256 --epochs 80 --val-frac 0.15 --loss bce_oracle_distill --distill-alpha 0.3 --distill-beta 0 --distill-temp-target 0.5 --retrieval-features routing/llmrouterbench/router_data/retrieval_features_k20_llmrouterbench.npz --retrieval-features-as-input --seed 42 --output routing/llmrouterbench/router_data/supervised_stack_s1_a0.3_b0_feat_seed42.json
```

## Plumbing check

The retrieval-features concat in `supervised_router.py` is already loss-agnostic (`need_retrieval = args.loss_type == "bce_retrieval_distill" or args.retrieval_features_as_input` at line 685, then the concat at lines 706-713 only checks `args.retrieval_features_as_input`). `bce_oracle_distill` + `--retrieval-features-as-input` therefore runs correctly with 13 extra input dims (emb_dim=109). **No plumbing fix was needed; no file was modified.**

## Table 1 — 5-seed best Macro×100 at each cost budget

| Budget | BCE | distill-only (α=.3,β=0) | retr-feat-only (A) | S1 (α=.3,β=0) | S2 (α=.2,β=0) | S3 (α=.3,β=.1) |
|---|---|---|---|---|---|---|
| <=$10 | 55.60±0.79 | 54.26±0.59 | 56.71±1.54 | 56.03±1.05 | 55.23±0.96 | 55.60±1.23 |
| <=$20 | 59.91±0.47 | 59.97±0.70 | 60.51±0.37 | 60.01±0.68 | 60.01±0.35 | 60.17±0.51 |
| <=$50 | 61.23±0.62 | 63.13±0.68 | 61.05±0.63 | 61.79±0.83 | 62.06±0.47 | 61.91±0.68 |
| <=$100 | 66.45±0.73 | 66.41±1.18 | 66.06±0.56 | 65.79±0.50 | 65.54±0.99 | 65.73±0.88 |
| unconstrained | 68.02±0.54 | 67.30±0.46 | 67.88±0.61 | 67.39±0.27 | 67.06±0.54 | 66.44±0.58 |

BCE baseline above is the task-spec value; internally recomputed from `pareto_macro_5seed.json::sup_sweeps` gives:  <=$10=55.60±0.89  <=$20=59.91±0.52  <=$50=61.23±0.69  <=$100=66.45±0.81  unconstrained=68.02±0.61

## Table 2 — σ_combined vs BCE baseline

σ_combined = (μ_stack − μ_BCE) / √(σ_stack² + σ_BCE²). Positive means stack > BCE.

| Budget | S1 | S2 | S3 |
|---|---|---|---|
| <=$10 | +0.33 | -0.30 | -0.00 |
| <=$20 | +0.12 | +0.18 | +0.38 |
| <=$50 | +0.54 | +1.06 | +0.75 |
| <=$100 | -0.74 | -0.74 | -0.62 |
| unconstrained | -1.05 | -1.25 | -2.00 |

## Table 3 — σ_combined vs prior single-method winners

| Comparison | S1 | S2 | S3 |
|---|---|---|---|
| <=$50 vs distill-only 63.13±0.61 | -1.29 | -1.39 | -1.33 |
| <=$20 vs retr-only 60.51±0.33 | -0.67 | -1.03 | -0.56 |
| <=$10 vs retr-only 56.71±1.38 | -0.39 | -0.88 | -0.60 |

## Table 4 — Seed-42 top-1 oracle match + 5-seed λ=0 cost

| Config | top-1 @ seed42 | 5-seed λ=0 cost ($) | flag |
|---|---|---|---|
| S1 | 13.27% | 126.79±5.17 | ok |
| S2 | 12.44% | 126.37±9.28 | ok |
| S3 | 16.56% | 105.42±2.99 | ok |

## Decision

### Per-config summary
- **S1**: within-0.5σ-of-BCE everywhere=False  (shortfalls: <=$100=-0.74σ, unconstrained=-1.05σ); beats prior winner = NO
- **S2**: within-0.5σ-of-BCE everywhere=False  (shortfalls: <=$100=-0.74σ, unconstrained=-1.25σ); beats prior winner = NO
- **S3**: within-0.5σ-of-BCE everywhere=False  (shortfalls: <=$100=-0.62σ, unconstrained=-2.00σ); beats prior winner = NO

### Best stacked config by 5-seed unconstrained macro: **S1** = 67.39±0.27  (BCE baseline 68.02±0.54, σ_combined = -1.05)

