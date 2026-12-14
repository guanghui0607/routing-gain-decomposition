# 20-seed cross-seed probability-averaging ensemble

Extension of `cross_seed_ensemble.py` from 5 → 20 seeds. Same
paper ruler (Macro Acc), same λ-sweep, same test split. See
`docs/03-supervised-head.md` for the 5-seed baseline.

## llmrouterbench
- Seeds loaded: 20 / 20. complete.
- Queries: 3738, models: 13.

### Cross-seed ensemble best-macro at budget
| budget | 5-seed x-seed | 10-seed x-seed | 20-seed x-seed | Δ(20−5) |
|---|---|---|---|---|
| <=$10 | 55.59% (λ=10.0, $7.55) | 56.12% (λ=10.0, $8.16) | 56.23% (λ=10.0, $8.10) | +0.64 pp |
| <=$20 | 61.15% (λ=0.7, $13.54) | 61.75% (λ=0.6, $17.39) | 61.49% (λ=0.6, $17.15) | +0.34 pp |
| <=$50 | 61.64% (λ=0.5, $30.14) | 62.39% (λ=0.5, $29.05) | 62.17% (λ=0.5, $29.98) | +0.54 pp |
| <=$100 | 67.00% (λ=0.12, $91.09) | 67.55% (λ=0.075, $97.88) | 66.74% (λ=0.075, $98.92) | -0.25 pp |
| unconstrained | 68.68% (λ=0.0, $126.97) | 68.89% (λ=0.0, $123.99) | 68.53% (λ=0.0, $125.69) | -0.15 pp |

### 20-seed single-seed-then-mean (apples-to-apples vs paper 5-seed mean±std)
| budget | paper 5-seed sup (mean±std) | 20-seed single-seed mean±std | Δ (pp) |
|---|---|---|---|
| <=$10 | 55.60 ± 0.79 | 53.69 ± 4.59 (n=20) | -1.91 |
| <=$20 | 59.91 ± 0.47 | 60.64 ± 0.44 (n=20) | +0.73 |
| <=$50 | 61.23 ± 0.62 | 61.25 ± 0.78 (n=20) | +0.01 |
| <=$100 | 66.45 ± 0.73 | 66.55 ± 0.58 (n=20) | +0.10 |
| unconstrained | 68.02 ± 0.54 | 67.92 ± 0.57 (n=20) | -0.09 |

### 20-seed cross-seed vs Avengers-Pro 5-seed mean (σ_combined)
σ_combined = sqrt(σ_AP^2 + σ_20xseed^2). Cross-seed ensemble is a single
point estimate (not a distribution), so σ_20xseed = 0 → σ_combined = σ_AP.

| budget | AP 5-seed (mean±std) | 20-seed x-seed | Δ | Δ/σ_AP |
|---|---|---|---|---|
| <=$10 | 56.42 ± 1.09 | 56.23% (λ=10.0, $8.10) | -0.19 pp | -0.18σ |
| <=$20 | 56.74 ± 0.84 | 61.49% (λ=0.6, $17.15) | +4.75 pp | +5.63σ |
| <=$50 | 61.01 ± 1.57 | 62.17% (λ=0.5, $29.98) | +1.16 pp | +0.74σ |
| <=$100 | 67.00 ± 0.26 | 66.74% (λ=0.075, $98.92) | -0.26 pp | -0.98σ |
| unconstrained | 68.45 ± 0.29 | 68.53% (λ=0.0, $125.69) | +0.08 pp | +0.28σ |

## routerbench
- Seeds loaded: 20 / 20. complete.
- Queries: 10853, models: 11.

### Cross-seed ensemble best-macro at budget
| budget | 5-seed x-seed | 10-seed x-seed | 20-seed x-seed | Δ(20−5) |
|---|---|---|---|---|
| <=$1 | 26.12% (λ=50.0, $0.49) | 26.13% (λ=50.0, $0.49) | 26.13% (λ=50.0, $0.49) | +0.02 pp |
| <=$2 | 63.30% (λ=5.0, $1.28) | 63.37% (λ=5.0, $1.28) | 63.51% (λ=5.0, $1.28) | +0.21 pp |
| <=$3 | 65.56% (λ=1.0, $2.30) | 65.96% (λ=1.0, $2.29) | 65.79% (λ=0.85, $2.31) | +0.24 pp |
| <=$5 | 70.40% (λ=0.17, $4.45) | 71.09% (λ=0.17, $4.69) | 71.16% (λ=0.17, $4.62) | +0.77 pp |
| <=$10 | 72.04% (λ=0.15, $5.73) | 72.80% (λ=0.15, $6.04) | 72.68% (λ=0.15, $6.01) | +0.65 pp |
| unconstrained | 79.60% (λ=0.0, $32.99) | 79.60% (λ=0.0, $32.94) | 79.61% (λ=0.0, $33.13) | +0.01 pp |

### 20-seed single-seed-then-mean (apples-to-apples vs paper 5-seed mean±std)
| budget | paper 5-seed sup (mean±std) | 20-seed single-seed mean±std | Δ (pp) |
|---|---|---|---|
| <=$1 | 26.12 ± 0.06 | 26.16 ± 0.06 (n=20) | +0.04 |
| <=$2 | 63.03 ± 0.15 | 63.06 ± 0.21 (n=20) | +0.03 |
| <=$3 | 65.55 ± 0.25 | 65.78 ± 0.28 (n=20) | +0.23 |
| <=$5 | 70.13 ± 0.51 | 70.28 ± 0.74 (n=20) | +0.15 |
| <=$10 | 71.87 ± 0.47 | 72.32 ± 0.62 (n=20) | +0.45 |
| unconstrained | 79.55 ± 0.06 | 79.55 ± 0.06 (n=20) | +0.00 |
