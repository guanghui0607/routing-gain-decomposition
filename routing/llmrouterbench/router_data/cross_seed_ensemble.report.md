# Cross-seed ensemble vs single-seed supervised router

## llmrouterbench
- seeds used: [0, 1, 2, 3, 42]
- queries: 3738, models: 13

| budget | single-seed-42 macro | 5-seed mean-of-single-seed macro (±std) | cross-seed ensemble macro | Δ (ens − 5-seed mean) | Δ/σ |
|---|---|---|---|---|---|
| <=$10 | 55.65% (λ=10.0, $7.46) | 55.60% (±0.79) | 55.59% (λ=10.0, $7.55) | -0.00 pp | -0.00σ |
| <=$20 | 60.39% (λ=1.0, $11.53) | 59.91% (±0.47) | 60.39% (λ=1.0, $11.35) | +0.48 pp | +1.02σ |
| <=$50 | 61.85% (λ=0.5, $30.47) | 61.23% (±0.62) | 61.64% (λ=0.5, $30.14) | +0.40 pp | +0.65σ |
| <=$100 | 66.93% (λ=0.075, $96.37) | 66.45% (±0.73) | 67.00% (λ=0.12, $91.09) | +0.55 pp | +0.76σ |
| unconstrained | 68.58% (λ=0.0, $126.19) | 68.02% (±0.54) | 68.68% (λ=0.0, $126.97) | +0.67 pp | +1.23σ |

**Top-1 oracle match rate** (cheapest-correct target): single seed 42 = 14.13%, cross-seed ensemble = 14.15% (Δ = +0.03 pp).

## routerbench
- seeds used: [0, 1, 2, 3, 42]
- queries: 10853, models: 11

| budget | single-seed-42 macro | 5-seed mean-of-single-seed macro (±std) | cross-seed ensemble macro | Δ (ens − 5-seed mean) | Δ/σ |
|---|---|---|---|---|---|
| <=$1 | 26.21% (λ=50.0, $0.50) | 26.12% (±0.06) | 26.12% (λ=50.0, $0.49) | -0.00 pp | -0.02σ |
| <=$2 | 62.84% (λ=5.0, $1.29) | 63.03% (±0.15) | 63.30% (λ=5.0, $1.28) | +0.27 pp | +1.83σ |
| <=$3 | 65.34% (λ=1.0, $2.30) | 65.55% (±0.25) | 65.56% (λ=1.0, $2.30) | +0.00 pp | +0.01σ |
| <=$5 | 69.59% (λ=0.17, $4.35) | 70.13% (±0.51) | 70.40% (λ=0.17, $4.45) | +0.27 pp | +0.52σ |
| <=$10 | 71.60% (λ=0.15, $5.53) | 71.87% (±0.47) | 72.04% (λ=0.15, $5.73) | +0.16 pp | +0.35σ |
| unconstrained | 79.64% (λ=0.0, $32.59) | 79.55% (±0.06) | 79.60% (λ=0.0, $32.99) | +0.05 pp | +0.84σ |

**Top-1 oracle match rate** (cheapest-correct target): single seed 42 = 4.63%, cross-seed ensemble = 4.04% (Δ = -0.60 pp).
