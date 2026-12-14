# p1_dollar_weighted — does within-task value hide in high-dollar tasks?

Run 2026-10-25 on EC2 CPU worker `<instance-id>`. Answers a reviewer
("checked under a cost-weighted or value-weighted metric?").

## Design

`scripts/dollar_weighted_hull.py`, committed seed-42 split, exact breakpoint hull
(imports `decomp/exact_hull_decomp.py`). The metric is a weighted macro, Σ_d a_d acc_d:

| weight | a_d ∝ |
|---|---|
| `macro` | 1/D (the paper; parity check) |
| `spread` | S_d = train mean over task-d queries of (max_m cost − min_m cost): the $ one routing decision can move |
| `dollars` | n_d · S_d: total $ at stake in task d |

The per-task comparator is re-hulled under the weighted objective. Its cost weight is
n_d/(N a_d). `aware` prices the weighted objective in selection; `agnostic` selects as the paper does.
The router is scored at its raw λ points and also on its own upper hull (`rhull`).

## Results (`results/dollar_weighted_hull.json`), median residual RTR − TPOL, pp

| pool | weight | budgets | aware | agnostic | aware, router hulled |
|---|---|---:|---:|---:|---:|
| LRB | macro | 31 | +1.58 | +1.58 | +2.00 |
| LRB | spread | 31 | +1.38 | +1.52 | +1.78 |
| LRB | dollars | 31 | +0.63 | +0.70 | +0.75 |
| RB | macro | 17 | +0.33 | +0.33 | +0.34 |
| RB | spread | 18 | −0.02 | −0.02 | +0.11 |
| RB | dollars | 19 | +0.05 | +0.39 | +0.07 |

The macro row reproduces `results/exact_hull_decomp.json` (+1.583 / +0.329, 31 / 17 budgets).

## Reading

Dollar weighting **lowers** the residual on both pools. Within-task routing value is not
concentrated on the tasks where a wrong model choice costs the most. The heaviest dollar
weights fall on hle, livecodebench and mmlupro (LRB) and on GSM8K and HellaSwag (RB).
This is one committed split with no interval. Use it as a direction, not a bound.
The router-hulled macro value (+2.00) reproduces `p1_router_mixing` (+2.004). An earlier run printed
+1.91 because of a bug, since fixed: `upper_hull` rounds costs to 12 decimals, which can put the router's
cheapest point just left of its own hull, where `hull_at` returns −inf. Both scripts now take
max(hull, point).

## Multi-seed version (`scripts/dollar_weighted_8x3.py`, `results/dollar_weighted_8x3.json`)

The same estimand on the saved predictions of the 8-split × 3-head audits: LRB uses
`p1_trainfit_multiview` (train-only seven-view PCA-96), RB uses `p1_seed_split_hull`
(raw MiniLM-384). Task weights are recomputed inside each split's train rows. Heads are
averaged within split, and the 95% interval bootstraps the 8 split means. 0 of 48 cells
were dropped.

| pool | weight | mean pp | 95% CI |
|---|---|---:|---:|
| LRB | macro | −0.01 | [−0.50, +0.44] |
| LRB | spread | −0.31 | [−0.95, +0.31] |
| LRB | dollars | −0.63 | [−0.85, −0.40] |
| RB | macro | −0.24 | [−0.41, −0.09] |
| RB | spread | −2.52 | [−3.34, −1.58] |
| RB | dollars | +0.07 | [−0.03, +0.15] |

Parity: the macro rows reproduce `p1_trainfit_multiview` (−0.01 [−0.50, +0.45]) and
`p1_seed_split_hull` RB (−0.25 [−0.41, −0.09]). Under either dollar weighting, the upper
95% limit is at most +0.31pp. The committed-split positives above (+1.38/+0.63 LRB)
do not survive redraws, consistent with the unweighted headline.

## Symmetric accounting on 8 × 3 (`results/symmetric_dollar_8x3.json`, a reviewer

`dollar_weighted_8x3.py` also scores the router on the upper hull of its own 40 λ points
(`<w>_rhull`), the randomisation the comparators already receive (p1_router_mixing).

| pool | weight | raw router | router hulled |
|---|---|---:|---:|
| LRB | macro | −0.01 [−0.50, +0.44] | **+0.19 [−0.35, +0.68]** |
| LRB | spread | −0.31 [−0.95, +0.31] | +0.02 [−0.60, +0.62] |
| LRB | dollars | −0.63 [−0.85, −0.40] | −0.51 [−0.72, −0.26] |
| RB | macro | −0.24 [−0.41, −0.09] | **−0.21 [−0.37, −0.05]** |
| RB | spread | −2.52 [−3.34, −1.58] | −2.32 [−3.18, −1.34] |
| RB | dollars | +0.07 [−0.03, +0.15] | +0.11 [+0.01, +0.20] |

Giving the router the comparators' mixing raises the LRB multi-seed residual by +0.20pp. Its upper
95% limit is +0.68pp, against ~16pp of room. The `results/dollar_weighted_8x3.json` raw columns are
unchanged by the fix (the raw path never queried the router hull).

## Equivalence test on the 8 × 3 headline (`scripts/headline_tost_8x3.py`, `results/headline_tost_8x3.json`)

The 8 splits share rows, so plain split-bootstrap or t intervals understate the variance. The
interval to quote is the Nadeau–Bengio corrected one: var = s²(1/J + n_test/n_train), J=8, 0.3/0.7.
delta* = max |endpoint| of the 90% interval, as in `decomp/headline_resid_tost.py`.

| pool / router | mean | NB 90% | **delta*** | NB TOST p at 1pp / 2pp |
|---|---:|---:|---:|---:|
| LRB raw | −0.01 | [−1.05, +1.02] | 1.05 | 0.056 / 0.004 |
| LRB router hulled | +0.19 | [−0.90, +1.29] | **1.29** | 0.103 / 0.008 |
| RB raw | −0.24 | [−0.60, +0.11] | 0.60 | 0.002 / <0.001 |
| RB router hulled | −0.21 | [−0.56, +0.14] | 0.56 | 0.002 / <0.001 |

On the symmetric multi-seed LRB estimate, equivalence holds at 2pp (p=0.008) but not at 1pp.
The committed-split hull test (p1_hull_accounting, delta*=2.86) was inconclusive at 2pp. The
uncorrected intervals (delta* 0.42–0.71) are in the JSON for reference only; they are optimistic and
should not be quoted. NB-corrected 95% intervals for the post-review were computed from the split mean and
split sd in each source JSON: LRB −0.01 [−1.30, +1.28], RB −0.27 [−0.75, +0.21], FusionBench
−2.97 [−3.55, −2.40], SPROUT −1.05 [−2.03, −0.07], LRB hulled +0.19 [−1.18, +1.56].
(Corrected 2026-11-01: SPROUT previously read −0.74 [−1.94, +0.46], a copy error; −0.74 is LRB raw MiniLM. Source
`p1_seed_split_hull/results_ec2/summary.json`, SPROUT raw_minilm384: mean −1.053, split sd 0.710. The interval uses
SPROUT's own test/train ratio (train fraction 0.824), as `p1_open_routers/scripts/summarize.py` does; the 70/30
ratio used for the other four pools would give [−2.30, +0.20].)

---

## Fixed-weight partition control and FusionBench pricing (2026-10-28, a reviewer / W4)

**`scripts/partition_fixed_weights_8x3.py`** → `results/partition_fixed_weights_8x3_{LRB,RB}.json`.
`p1_hull_accounting/scripts/hull_partition_sweep.py` scores each partition by the macro over that
partition's own groups, so a K-means partition changed the scoring objective as well as the policy's
grouping, and it used the committed split only. Here every partition is scored by the dataset macro and
only the task policy's grouping changes: one group per (dataset, cluster) cell, with the cluster's
dataset-macro-weighted train selector and a cluster-level cost weight shared by all of its cells (so the
policy never sees the dataset label). K-means is fitted on each split's train embeddings (MiniLM-384),
K = D/2, D, 2D. Same 8 splits × 3 heads, exact hull (`sweep_w`), router also on its own hull, budgets with
gain ≥ 1pp. Parity: the dataset partition reproduces `symmetric_dollar_8x3.json` split by split
(LRB +0.19 [−1.18, +1.56], RB −0.21 [−0.65, +0.23]). Actual within-task residual (router − train-selected
policy) and ideal opportunity (per-query oracle − task-level oracle) are reported separately.

| partition | LRB residual | LRB opportunity | RB residual | RB opportunity |
|---|---|---|---|---|
| dataset labels | +0.19 [−1.18, +1.56] | 16.7 | −0.21 [−0.65, +0.23] | 13.6 |
| K-means K = D/2 (LRB 5, RB 34) | +2.05 [+1.17, +2.94], 8/8 | 19.6 | −0.38 [−0.68, −0.08] | 14.0 |
| K-means K = D (LRB 10, RB 67) | +0.91 [−1.08, +2.89] | 17.7 | −0.36 [−0.63, −0.08] | 13.9 |
| K-means K = 2D (LRB 20, RB 134) | +0.09 [−1.03, +1.20] | 16.6 | −0.24 [−0.65, +0.18] | 13.7 |

Reading: small at dataset granularity or finer, including a label-free K-means policy; on LRB the
residual grows to ~+2pp only when the policy is coarser (5 groups). The earlier committed-split
comparison (+1.58 / +0.82 on LRB) used partition-specific weights and is superseded.

**`scripts/fusion_pricing_8x3.py`** → `results/fusion_pricing_8x3.json`. Same outputs, scores, weights,
splits and heads; only the cost accounting changes. Pre-generation decisions (router, train-selected
policy) use model-level train-mean costs under both rules; `per_query` charges each query its realized
cost, and the per-query oracle selects with it. Residual, all budgets: model-mean −2.86 [−3.57, −2.15]
(parity with the 8×3 −2.84), per-query −2.60 [−3.25, −1.95]; router hulled, gain ≥ 1pp: −2.78 / −2.60;
opportunity ~20pp under both. The paper's −1.4 came from a different pipeline (committed split).

## Majority attribution test and variance decomposition (AI reviewer; pre-registered 2026-10-29)

`scripts/majority_variance_8x3.py`, the headline 8 splits × 3 heads, dataset partition, router and comparator
both hulled. Parity holds: LRB residual +0.19 [−1.18, +1.56] and RB −0.21 reproduce the headline.

D = (T−H) − ½(R−H): the median over retained budgets, heads averaged within split, NB 95% CI over splits.

| pool | D | splits with D > 0 | median share (T−H)/(R−H) | gain R−H | majority supported |
|---|---|---|---|---|---|
| LRB | +2.17 [+0.99, +3.35] | 8/8 | 98% | +4.51 [+3.84, +5.19] | yes |
| RB | +1.07 [+0.60, +1.53] | 8/8 | 113% | +1.72 [+1.53, +1.90] | yes |

Variance of the residual R−T:

| pool | seed variance per run | split variance component | variance of the 8 split means |
|---|---|---|---|
| LRB | 0.342 | 0.492 | 0.606 |
| RB | 0.015 | 0.058 | 0.063 |

Seed noise is 0.342/3 of 0.606, about 19% of the split-mean variance on LRB, and about 8% on RB. The NB
interval over split means already contains it.
