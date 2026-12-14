# Cross-seed FUSION ensemble — best macro at each budget

## llmrouterbench
- seeds used: [0, 1, 2, 3, 42]

| budget | best (w, λ) | cross-seed fusion macro | cost |
|---|---|---|---|
| <=$10 | (w=0.8, λ=50.0) | 53.65% | $5.18 |
| <=$20 | (w=0.8, λ=2.0) | 60.62% | $13.31 |
| <=$50 | (w=0.8, λ=2.0) | 60.62% | $13.31 |
| <=$100 | (w=0.8, λ=0.5) | 66.46% | $88.53 |
| unconstrained | (w=0.3, λ=0.05) | 69.47% | $126.01 |

## routerbench
- seeds used: [0, 1, 2, 3, 42]

| budget | best (w, λ) | cross-seed fusion macro | cost |
|---|---|---|---|
| <=$1 | (w=0.8, λ=50.0) | 26.12% | $0.50 |
| <=$2 | (w=0.5, λ=10.0) | 63.02% | $1.25 |
| <=$3 | (w=0.2, λ=1.0) | 66.65% | $2.31 |
| <=$5 | (w=0.2, λ=1.0) | 66.65% | $2.31 |
| <=$10 | (w=0.2, λ=1.0) | 66.65% | $2.31 |
| unconstrained | (w=0.8, λ=0.0) | 79.68% | $33.19 |
