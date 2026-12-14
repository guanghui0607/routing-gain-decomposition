# Oracle soft-label distillation follow-up: β ∈ {0, 0.1, 0.2, 0.3}

BCE baseline from `pareto_macro_5seed.json::sup_sweeps`; prior distill sweep (β ∈ {0.5, 1, 2}) collapsed the frontier at ≤$50. Goal: re-open the frontier while keeping the 28%-oracle-match signal.

**Training command (bce_oracle_distill α=0.3 β=0.1 τ=0.5, seed 42):**

```
python routing/llmrouterbench/supervised_router.py --train-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/train.jsonl --test-jsonl routing/llmrouterbench/baselines/AvengersPro/data/seed42_split0.7/test.jsonl --embedding-cache routing_artifacts/pca_sweep_wide/multiview_pca96.npy --hidden 256 --depth 3 --dropout 0.1 --lr 2e-4 --weight-decay 1e-5 --batch-size 256 --epochs 80 --val-frac 0.15 --loss bce_oracle_distill --distill-alpha 0.3 --distill-beta 0.1 --distill-temp-target 0.5 --distill-temp-pred 1.0 --seed 42 --output routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b0.1_t0.5_seed42.json
```

## (a) 5-seed per-budget best-macro mean ± std (σ_combined vs BCE)

| config | <=$10 | <=$20 | <=$50 | <=$100 | unconstrained |
|---|---|---|---|---|---|
| **BCE baseline** (sup_sweeps) | 55.60 ± 0.79 | 59.91 ± 0.47 | 61.23 ± 0.62 | 66.45 ± 0.73 | 68.02 ± 0.54 |
| bce+distill α=0.3 β=0 τ=0.5 | 54.26 ± 0.53 (Δ=-1.34, -1.40σ) | 59.97 ± 0.63 (Δ=+0.06, +0.07σ) | 63.13 ± 0.61 (Δ=+1.90, +2.19σ) ✓ | 66.41 ± 1.06 (Δ=-0.03, -0.03σ) | 67.30 ± 0.41 (Δ=-0.72, -1.05σ) |
| bce+distill α=0.3 β=0.1 τ=0.5 | 54.49 ± 1.21 (Δ=-1.11, -0.76σ) | 60.11 ± 0.61 (Δ=+0.20, +0.26σ) | 62.77 ± 0.55 (Δ=+1.54, +1.86σ) ✓ | 65.99 ± 0.82 (Δ=-0.46, -0.41σ) | 66.79 ± 0.41 (Δ=-1.23, -1.80σ) |
| bce+distill α=0.3 β=0.2 τ=0.5 | 54.46 ± 1.16 (Δ=-1.13, -0.81σ) | 60.41 ± 0.62 (Δ=+0.50, +0.64σ) | 62.67 ± 0.32 (Δ=+1.43, +2.06σ) ✓ | 66.17 ± 0.60 (Δ=-0.28, -0.30σ) | 66.17 ± 0.60 (Δ=-1.85, -2.29σ) |
| bce+distill α=0.3 β=0.3 τ=0.5 | 54.45 ± 1.05 (Δ=-1.15, -0.87σ) | 60.23 ± 0.72 (Δ=+0.32, +0.37σ) | 62.91 ± 0.37 (Δ=+1.68, +2.33σ) ✓ | 65.64 ± 0.86 (Δ=-0.81, -0.72σ) | 65.64 ± 0.86 (Δ=-2.38, -2.34σ) |
| bce+distill α=0.2 β=0.1 τ=0.5 | 53.31 ± 1.43 (Δ=-2.29, -1.40σ) | 60.34 ± 0.20 (Δ=+0.42, +0.84σ) | 62.89 ± 0.72 (Δ=+1.66, +1.74σ) ✓ | 66.55 ± 0.58 (Δ=+0.10, +0.11σ) | 67.10 ± 0.28 (Δ=-0.92, -1.49σ) |
| bce+distill α=0.5 β=0.1 τ=0.5 | 53.59 ± 1.23 (Δ=-2.01, -1.37σ) | 59.56 ± 0.52 (Δ=-0.35, -0.50σ) | 61.81 ± 0.26 (Δ=+0.58, +0.87σ) | 66.26 ± 0.83 (Δ=-0.19, -0.17σ) | 66.36 ± 0.71 (Δ=-1.66, -1.84σ) |
| oracle_distill β=0 τ=0.5 | 54.26 ± 1.34 (Δ=-1.34, -0.86σ) | 59.18 ± 1.09 (Δ=-0.73, -0.62σ) | 61.06 ± 0.77 (Δ=-0.17, -0.17σ) | 64.87 ± 0.55 (Δ=-1.58, -1.72σ) | 67.26 ± 0.47 (Δ=-0.76, -1.06σ) |
| oracle_distill β=0.1 τ=0.5 | 54.44 ± 1.44 (Δ=-1.16, -0.70σ) | 59.36 ± 0.91 (Δ=-0.55, -0.54σ) | 61.38 ± 0.76 (Δ=+0.15, +0.15σ) | 65.65 ± 0.64 (Δ=-0.80, -0.83σ) | 65.65 ± 0.64 (Δ=-2.37, -2.83σ) |

σ_combined = sqrt(std_distill² + std_BCE²). ✓ = beats BCE by > 1σ_combined.

## (b,c,d,e) Calibration, top-1 oracle match, cost collapse

| config | cost @ λ=0 (5-seed mean ± std) | seeds w/ cost<$50 | collapsed? | seed-42 top-1 oracle match |
|---|---|---|---|---|
| **BCE baseline** | $126.58 ± 1.92 | 0/5 | no | 14.13% (prior ref) |
| bce+distill α=0.3 β=0 τ=0.5 | $124.22 ± 1.73 | 0/5 | no | 13.83% |
| bce+distill α=0.3 β=0.1 τ=0.5 | $103.82 ± 2.25 | 0/5 | no | 17.44% |
| bce+distill α=0.3 β=0.2 τ=0.5 | $91.79 ± 2.72 | 0/5 | no | 20.17% |
| bce+distill α=0.3 β=0.3 τ=0.5 | $83.70 ± 2.03 | 0/5 | no | 21.70% |
| bce+distill α=0.2 β=0.1 τ=0.5 | $110.73 ± 2.68 | 0/5 | no | 16.88% |
| bce+distill α=0.5 β=0.1 τ=0.5 | $97.35 ± 3.30 | 0/5 | no | 18.27% |
| oracle_distill β=0 τ=0.5 | $129.06 ± 5.43 | 0/5 | no | 14.90% |
| oracle_distill β=0.1 τ=0.5 | $92.94 ± 1.37 | 0/5 | no | 20.79% |

`collapsed` = 5-seed mean cost at λ=0 < $80. Target ≥ $100 to match BCE regime.

## (e) Per-seed cost at λ=0 (detail)

| config | seed 0 | seed 1 | seed 2 | seed 3 | seed 42 |
|---|---|---|---|---|---|
| **BCE baseline** | $124.18 | $124.94 | $129.03 | $128.54 | $126.19 |
| bce+distill α=0.3 β=0 τ=0.5 | $124.96 | $126.03 | $125.37 | $121.15 | $123.60 |
| bce+distill α=0.3 β=0.1 τ=0.5 | $107.89 | $101.77 | $104.58 | $102.43 | $102.41 |
| bce+distill α=0.3 β=0.2 τ=0.5 | $96.79 | $88.66 | $92.01 | $90.72 | $90.79 |
| bce+distill α=0.3 β=0.3 τ=0.5 | $86.78 | $80.45 | $83.24 | $84.25 | $83.79 |
| bce+distill α=0.2 β=0.1 τ=0.5 | $112.48 | $114.67 | $110.14 | $109.61 | $106.77 |
| bce+distill α=0.5 β=0.1 τ=0.5 | $98.60 | $101.13 | $91.47 | $99.16 | $96.39 |
| oracle_distill β=0 τ=0.5 | $124.74 | $138.85 | $131.16 | $125.20 | $125.37 |
| oracle_distill β=0.1 τ=0.5 | $92.82 | $93.62 | $91.48 | $95.16 | $91.60 |

## Verdicts

- **Unconstrained best:** `bce_oracle_distill_a0.3_b0_t0.5` (bce+distill α=0.3 β=0 τ=0.5) → 67.30 ± 0.41 vs BCE 68.02 ± 0.54 → Δ=-0.72 pp, -1.05σ_combined → WORSE than BCE.
- **Best at ≤$10:** `bce_oracle_distill_a0.3_b0.1_t0.5` (bce+distill α=0.3 β=0.1 τ=0.5) → 54.49 ± 1.21 (vs BCE 55.60 ± 0.79; AP target 56.42 ± 1.09).
- **Best at ≤$20:** `bce_oracle_distill_a0.3_b0.2_t0.5` (bce+distill α=0.3 β=0.2 τ=0.5) → 60.41 ± 0.62 (vs BCE 59.91 ± 0.47; prior-distill win target 60.6).
- **Uncollapsed (cost@λ=0 ≥ $80):** bce_oracle_distill_a0.3_b0_t0.5, bce_oracle_distill_a0.3_b0.1_t0.5, bce_oracle_distill_a0.3_b0.2_t0.5, bce_oracle_distill_a0.3_b0.3_t0.5, bce_oracle_distill_a0.2_b0.1_t0.5, bce_oracle_distill_a0.5_b0.1_t0.5, oracle_distill_b0_t0.5, oracle_distill_b0.1_t0.5
- **Reached BCE regime (cost@λ=0 ≥ $100):** bce_oracle_distill_a0.3_b0_t0.5, bce_oracle_distill_a0.3_b0.1_t0.5, bce_oracle_distill_a0.2_b0.1_t0.5, oracle_distill_b0_t0.5

## Artifacts

Aggregates (per config, 5 seeds, dense λ grid):
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b0_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b0.1_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b0.2_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.3_b0.3_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.2_b0.1_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_bce_oracle_distill_a0.5_b0.1_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b0_t0.5.json`
- `routing/llmrouterbench/router_data/supervised_distill_oracle_distill_b0.1_t0.5.json`

Per-seed p_te caches:
- `routing/llmrouterbench/router_data/supervised_distill_{tag}_seed{s}.p_te.npz`  for tag ∈ configs above, s ∈ {0,1,2,3,42}

Code:
- `routing/llmrouterbench/distill_sweep_beta0.py` (this driver)
- `routing/llmrouterbench/distill_beta0_report.py` (this report)