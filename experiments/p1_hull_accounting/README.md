# p1_hull_accounting — is the robustness suite about the accounting the paper headlines?

Run 2026-08-18/19 on EC2 `<ec2-instance>` (96 vCPU, CPU-only; GPU driver
dead on that box and not needed). Paper 1 (ICLR submission), claims **C1**
(between-task dominance) and **C2** (within-task plateau).

## The question

Three reviewers on the 2026-08-19 panel verified the same gap: the abstract and
Table 3 headline the **hull** (cost-matched, mixing-allowed) accounting, while
every robustness check — the five-partition sweep (App. U), the equivalence
bound `delta*` (App. AH / Table 6), the bracket sweep (App. B) — is computed on
the **realized-cost** accounting. So the paper certified a share it does not
claim, and left `delta*` on a different estimand than the headline.

This directory re-runs the two axes that carry the headline on the hull
accounting, and computes the quantity the retitled paper leads with:

    slack = RTR - TASKORC(c*)

the gap to the *label-reading* per-task oracle. Unlike `RESIDUAL = RTR - TASKPOL`
it needs no train-selected comparator, so it cannot be contaminated by
tier-matching error in `TASKPOL` (panel-5 R2 W1).

## Protocol

`scripts/hullcore.py` is the shared decomposition: four policy-class frontiers
(fixed models `BS`; train-selected per-cell `TASKPOL`; test-selected per-cell
`TASKORC`; per-query oracle `ORC`), each swept over a 300-point `mu` grid,
upper-hulled, and evaluated at the router's own realized cost `c*`. Objective is
macro accuracy vs query-weighted mean cost, so per-cell selection prices cost at
`mu * D * n_p / N` (the 2026-07 audit fix). Budgets with `gain < 1pp` are
dropped, as in the committed hull script.

**Parity check (in `results/hull_partition_sweep.log`).** With the default
(dataset) partition the core reproduces the published point estimates exactly:

| pool | share | residual | room | n budgets |
|---|---|---|---|---|
| LRB | 63.58% vs 63.58% | +1.583 vs +1.583pp | 15.66 vs 15.66pp | 31 vs 31 |
| RB | 82.10% vs 82.10% | +0.329 vs +0.329pp | 13.95 vs 13.95pp | 17 vs 17 |

(left = `routing/llmrouterbench/results/hull_rows_*.json`, right = this suite).

## Results

### 1. Five-partition sweep, hull accounting (`results/hull_partition_sweep.json`)

Median over non-trivial budgets; `slack<0` counts budgets where the router is
below the per-task oracle.

| pool | partition | cells | budgets | share % | residual pp | room pp | slack pp | slack<0 |
|---|---|---|---|---|---|---|---|---|
| LRB | dataset (default) | 10 | 31 | 63.6 | +1.58 | +15.66 | −1.15 | 31/31 |
| LRB | coarse 5-domain | 5 | 28 | 54.4 | +1.86 | +16.72 | +0.33 | 9/28 |
| LRB | length quintiles | 5 | 31 | 43.8 | +3.00 | +21.54 | +2.46 | 0/31 |
| LRB | dataset × length | 31 | 31 | 71.5 | +1.46 | +13.29 | −2.04 | 31/31 |
| LRB | K-means (K=10) | 10 | 31 | 88.7 | +0.82 | +22.67 | +0.77 | 9/31 |
| RB | dataset (default) | 67 | 17 | 82.1 | +0.33 | +13.95 | −0.44 | 17/17 |
| RB | coarse 5-domain | 5 | 17 | 52.8 | +0.96 | +15.27 | +0.96 | 2/17 |
| RB | length quintiles | 5 | 18 | 13.6 | +1.59 | +13.15 | +1.59 | 0/18 |
| RB | dataset × length | 209 | 15 | 57.8 | +0.67 | +10.02 | −4.71 | 15/15 |
| RB | K-means (K=67) | 67 | 19 | 139.8 | −0.57 | +12.91 | −0.71 | 19/19 |

Two readings, and they point opposite ways:

- **The share is not partition-stable on the hull accounting**: 13.6–139.8%
  across the ten cells. App. U's "the share survives every partition" is a
  statement about the *realized* accounting only. This is why the share is
  demoted out of the title and out of the abstract headline.
- **The absolute residual is stable and small**: −0.6 to +3.0pp on every
  partition and both pools, against 10.0–22.7pp of room. The plateau claim does
  not depend on the accounting or on the partition.
- **Scope of the invariant**: `slack < 0` at every budget under the native task
  partition and under the *finer* dataset × length partition, on both pools.
  Under the two coarse 5-cell partitions the "task oracle" is itself coarse and
  the router does exceed it at some budgets. The claim is therefore indexed to
  the paper's task partition (and holds a fortiori when T is refined).

### 2. Equivalence bound on the hull residual (`results/hull_resid_tost.json`)

Same conventions as `decomp/headline_resid_tost.py` (B=2000, `RandomState(42)`,
dataset-clustered percentile bootstrap, `delta* = max(|lo90|,|hi90|)`,
`p_tost = max(p_lo,p_hi)`), so hull and realized numbers are comparable.

| pool / clustering | residual | 95% CI | 90% CI | delta* | TOST 1 / 2 / 3pp |
|---|---|---|---|---|---|
| LRB / dataset | +1.58 | [−0.45, +3.19] | [−0.24, +2.86] | **2.86** | INC / INC / EQUIV (p=.040) |
| RB / dataset | +0.33 | [−3.97, +0.86] | [−3.52, +0.76] | **3.52** | INC / INC / INC (p=.081) |
| RB / mmlu_block | +0.33 | [−3.50, +0.73] | [−2.99, +0.60] | **2.99** | INC / INC / EQUIV (p=.049) |

Realized-accounting comparison (`results/headline_resid_tost.json`): 3.77pp
(LRB), 1.72pp (RB). So the bound is *tighter* on LRB and *looser* on RB when
computed on the accounting the paper headlines. Note which side binds: on RB the
90% interval's far endpoint is **negative**, i.e. what these data cannot exclude
there is the router falling *below* the per-task policy, not above it.

Against each pool's own hull room, delta* is 2.86/15.66 = 18% (LRB) and
3.52/13.95 = 25% (RB) of the within-task opportunity.

### 3. Gap to the per-task oracle (same file)

| pool | median slack | 95% CI | budgets with slack<0 | P(median slack<0) |
|---|---|---|---|---|
| LRB | −1.15pp | [−2.89, +0.71] | 31/31 | 87.4% |
| RB | −0.44pp | [−5.88, −0.19] | 17/17 | 100% |

48/48 unique non-trivial budget points negative on the hull accounting. RB's
interval excludes zero; LRB's does not, so the interval statement is
"P(median slack<0)=87%" and the deterministic statement is "48/48 budget points".

### 4. The invariant is not an artefact of the hull accounting (`results/realized_slack_check.json`)

`scripts/realized_slack_check.py` recomputes the same gap with **discrete**
comparators at the router's realized cost — no hulls, no mixing — mirroring
`decomp/cost_aware_decomp.py`. The per-task oracle there is the per-task
*test*-selected model, so it reads the label the router does not have.

| pool | budgets | median slack | max | min | negative |
|---|---|---|---|---|---|
| LRB | 40 | −0.88pp | −0.50 | −4.92 | 40/40 |
| RB | 40 | −0.37pp | −0.08 | −7.04 | 40/40 |

Same run reproduces the paper's realized-accounting residual medians (+1.71pp
LRB, +0.73pp RB) and gives the orphan gap `TASKORC − TASKPOL` (+2.74pp LRB,
+1.10pp RB) — the amount of the "within-task" residual's baseline that is
per-task selection error rather than per-query signal.

So `RTR < TASKORC` holds at **every** budget on both accountings (48/48 hull
operating points, 80/80 realized lambda points), which is what licenses stating
it without naming an accounting.

### 5. Does it hold for the *published* routers too? (`results/baseline_router_slack.json`)

Sections 1–4 are about the headline supervised head. The title generalizes over
routers, so `scripts/baseline_router_slack.py` repeats the matched-budget
comparison at every committed operating point of four published routers —
Shnitzer per-model kNN, ProxRouter, IRT-Router, and Avengers-Pro's own alpha
sweep — reading the `TASKORC` hull at each router's own cost per query.

| pool | routers | operating points in hull domain | slack < 0 | max slack | min slack |
|---|---|---|---|---|---|
| LRB | 4 | 25 | **25/25** | −0.41pp | −7.67pp |
| RB | 4 | 30 | **30/30** | −0.31pp | −9.94pp |

Four of the 59 points sit *outside* the hull's cost domain and are excluded. The
mismatch is an accounting artefact with a known direction: these files record
each router's **realized** per-query spend, while the hull prices models at their
model-level mean cost. Realized spend is weakly below the model-mean price, so
reading the hull at `cq` understates the comparator and the comparison is
conservative — it favours the router. Points cheaper than the cheapest model's
mean price have no comparator at all; three of the four excluded points are the
only non-negative slacks in the whole sweep (Avengers-Pro alpha=0 on both pools,
alpha=0.1 on LRB, Shnitzer's cheapest RB point), which is exactly the artefact.

The five heavy routers (RouterDC, GraphRouter, RadialRouter,
prefill-activation, LLM-as-router) are measured against `TASKPOL` in their own
appendices at <= +0.30pp; since `TASKORC >= TASKPOL` by construction, negative
slack follows a fortiori and no rerun is needed.

## Addendum (2026-08-20): how much of the reported gain is a query-blind mixture?

`scripts/discrete_vs_hull_bs.py`, `results/discrete_vs_hull_bs.json`. Run on EC2
`<ec2-instance>`.

The paper prints the router's gain against two different best-single baselines —
`+11.6`/`+14.5`pp against a *discrete* affordable model (realized-cost accounting,
40 points) and `+5.3`/`+1.8`pp against the *mixing hull* (hull accounting, 31/17
points). Differencing those two, `(14.5-1.8)/14.5 = 88%`, would divide across two
accountings on two budget grids — the same class of error this paper charges
elsewhere. So we compute it on **one** grid instead: at each of the hull
accounting's own router operating points, price `BS_disc(c*)` (best fixed model the
budget affords), `BS_hull(c*)` and `RTR(c*)` together, and take the per-budget
ratio

    mixture share = (BS_hull - BS_disc) / (RTR - BS_disc),

reported as the **median of ratios** (the convention the appendix already uses for
gain ratios), not the ratio of medians.

| pool | budgets | median gain vs discrete | median gain vs hull | **median mixture share** | range | naive ratio-of-medians |
|---|---|---|---|---|---|---|
| LRB | 31 | +11.28pp | +5.32pp | **51.7%** | 0.0–68.7% | 52.9% |
| RB | 17 | +14.36pp | +1.84pp | **87.2%** | 37.9–89.5% | 87.2% |

Reading: the figure survives the correct computation — on RouterBench a **median
87%** of the router's reported gain over a discrete single model is already
delivered by a randomized mixture of price tiers with no query conditioning at all,
and on LLMRouterBench 52%. The medians vs discrete (`+11.28`/`+14.36`pp on this
grid) sit where the paper's `+11.6`/`+14.5`pp do on the realized grid. Three of the
31 LRB budgets read 0% — the loose end of the sweep, where the cheapest strong
model is affordable outright and mixing adds nothing; the spread is why we quote a
median with its range.

## Reproduce

```bash
# from the repo root, on a box with routing/llmrouterbench artifacts present
python3 experiments/p1_hull_accounting/scripts/hull_partition_sweep.py   # ~4 min, needs sentence-transformers for the K-means partition
python3 experiments/p1_hull_accounting/scripts/discrete_vs_hull_bs.py    # ~1 min
python3 experiments/p1_hull_accounting/scripts/hull_resid_tost.py        # ~3 min
python3 experiments/p1_hull_accounting/scripts/realized_slack_check.py   # ~1 min
python3 experiments/p1_hull_accounting/scripts/baseline_router_slack.py  # ~1 min
```

Inputs are the committed frontier artifacts only
(`router_data/supervised_pca96_seed42.p_te.npz`,
`router_data/routerbench/supervised_seed42.p_te.npz`, and the seed-42 0.7 splits);
nothing is refit, so the run is deterministic given the seed.
