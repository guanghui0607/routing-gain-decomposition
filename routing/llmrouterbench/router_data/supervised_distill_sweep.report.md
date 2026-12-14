# Oracle soft-label distillation sweep (LLMRouterBench, 5 seeds)

**Training command (one config):**

```
python routing/llmrouterbench/supervised_router.py --train-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/train.jsonl --test-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/test.jsonl --embedding-cache routing_artifacts/pca_sweep_wide/multiview_pca96.npy --hidden 256 --depth 3 --dropout 0.1 --lr 2e-4 --weight-decay 1e-5 --batch-size 256 --epochs 80 --val-frac 0.15 --loss bce_oracle_distill --distill-alpha 0.3 --distill-beta 1.0 --distill-temp-target 0.5 --distill-temp-pred 1.0 --seed 42 --output routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b1_t0.5_seed42.json
```

## (a) 5-seed per-budget best-macro mean ± std (σ_combined vs BCE)

| config | <=$10 | <=$20 | <=$50 | <=$100 | unconstrained |
|---|---|---|---|---|---|
| **BCE baseline** (sup_sweeps) | 55.60 ± 0.79 | 59.91 ± 0.47 | 61.23 ± 0.62 | 66.45 ± 0.73 | 68.02 ± 0.54 |
| oracle_distill β=1 τ=0.5 | 54.62 ± 1.99 (Δ=-0.98, -0.46σ) | 59.12 ± 0.47 (Δ=-0.79, -1.18σ) | 59.12 ± 0.47 (Δ=-2.11, -2.70σ) | 59.12 ± 0.47 (Δ=-7.32, -8.43σ) | 59.12 ± 0.47 (Δ=-8.89, -12.31σ) |
| oracle_distill β=1 τ=0.2 | 53.40 ± 1.96 (Δ=-2.19, -1.04σ) | 59.03 ± 0.85 (Δ=-0.88, -0.91σ) | 59.03 ± 0.85 (Δ=-2.20, -2.10σ) | 59.03 ± 0.85 (Δ=-7.42, -6.65σ) | 59.03 ± 0.85 (Δ=-8.99, -8.93σ) |
| oracle_distill β=2 τ=0.5 | 54.75 ± 1.52 (Δ=-0.84, -0.49σ) | 58.85 ± 0.61 (Δ=-1.07, -1.38σ) | 58.85 ± 0.61 (Δ=-2.38, -2.74σ) | 58.85 ± 0.61 (Δ=-7.60, -8.00σ) | 58.85 ± 0.61 (Δ=-9.17, -11.20σ) |
| oracle_distill β=0.5 τ=0.5 | 54.63 ± 2.35 (Δ=-0.96, -0.39σ) | 59.54 ± 0.85 (Δ=-0.38, -0.39σ) | 60.78 ± 0.77 (Δ=-0.46, -0.46σ) | 60.78 ± 0.77 (Δ=-5.67, -5.37σ) | 60.78 ± 0.77 (Δ=-7.24, -7.70σ) |
| bce+distill α=0.3 β=1 τ=0.5 | 55.30 ± 0.84 (Δ=-0.30, -0.26σ) | 60.63 ± 0.62 (Δ=+0.71, +0.92σ) | 61.86 ± 0.39 (Δ=+0.63, +0.86σ) | 61.86 ± 0.39 (Δ=-4.59, -5.56σ) | 61.86 ± 0.39 (Δ=-6.16, -9.20σ) |
| bce+distill α=0.5 β=1 τ=0.5 | 53.98 ± 0.39 (Δ=-1.61, -1.82σ) | 59.64 ± 0.57 (Δ=-0.27, -0.36σ) | 59.71 ± 0.66 (Δ=-1.53, -1.69σ) | 59.71 ± 0.66 (Δ=-6.74, -6.88σ) | 59.71 ± 0.66 (Δ=-8.31, -9.75σ) |

σ_combined = sqrt(std_distill² + std_BCE²). ✓ = beats BCE by > 1σ_combined.

## (b,d,e) Calibration sanity and top-1 oracle match

| config | p_te mean | p_te std | cost @ λ=0 (5-seed mean) | collapsed? | seed-42 top-1 oracle match |
|---|---|---|---|---|---|
| **BCE baseline** | 0.4703 | 0.3013 | $126.58 ± 1.92 | no | 14.13% (5-seed mean 14.16 ± 0.72) |
| oracle_distill β=1 τ=0.5 | 0.0769 | 0.0284 | $12.10 ± 0.32 | yes | 27.88% |
| oracle_distill β=1 τ=0.2 | 0.0769 | 0.0498 | $11.82 ± 0.52 | yes | 28.44% |
| oracle_distill β=2 τ=0.5 | 0.0769 | 0.0415 | $10.82 ± 0.12 | yes | 29.13% |
| oracle_distill β=0.5 τ=0.5 | 0.0769 | 0.0201 | $34.45 ± 4.65 | yes | 27.13% |
| bce+distill α=0.3 β=1 τ=0.5 | 0.4602 | 0.2848 | $37.79 ± 3.10 | yes | 26.16% |
| bce+distill α=0.5 β=1 τ=0.5 | 0.4734 | 0.2956 | $20.57 ± 1.85 | yes | 26.08% |

Calibration note: oracle_distill standalone uses softmax over 13 models, so row-sums = 1 and per-query dynamic range collapses (mean ≈ 1/13 ≈ 0.077). bce_oracle_distill keeps sigmoid output at inference so dynamic range is preserved.

## Best config summary

- **Unconstrained best (primary):** `bce_oracle_distill_a0.3_b1_t0.5` (bce+distill α=0.3 β=1 τ=0.5) → 61.86 ± 0.39  vs BCE 68.02 ± 0.54  → Δ = -6.16 pp, -9.20σ_combined (**WORSE** than BCE by >1σ).
- **Best at ≤\$20:** `bce_oracle_distill_a0.3_b1_t0.5` (bce+distill α=0.3 β=1 τ=0.5) → 60.63 ± 0.62  vs BCE 59.91 ± 0.47.
- **Best at ≤\$10:** `bce_oracle_distill_a0.3_b1_t0.5` (bce+distill α=0.3 β=1 τ=0.5) → 55.30 ± 0.84  vs BCE 55.60 ± 0.79.

## Artifacts

Aggregates (per config, 5 seeds):
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b1_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b1_t0.2.json`
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b2_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b0.5_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b1_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.5_b1_t0.5.json`

Per-seed p_te caches (30 files):
- `routing/llmrouterbench/router_data/supervised_distill_{tag}_seed{s}.p_te.npz`  for tag ∈ configs above, s ∈ {0,1,2,3,42}

Code:
- `routing/llmrouterbench/supervised_router.py` (added `oracle_distill` and `bce_oracle_distill` loss branches; new CLI flags `--distill-beta`, `--distill-temp-target`, `--distill-temp-pred`, `--distill-alpha`).
- `routing/llmrouterbench/distill_sweep.py` (5-seed × 6-config driver).
- `routing/llmrouterbench/distill_report.py` (this report).
