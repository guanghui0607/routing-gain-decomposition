# p1_router_mixing — does the invariant survive giving the router the comparators' mixing?

Run 2026-08-19 on EC2 `<ec2-instance>` (96 vCPU, CPU-only). Paper 1 (ICLR
submission), claims **C1** (between-task dominance) and **C2** (within-task
plateau), and the title claim `RTR < TASKORC`.

## The question

`Dekoninck, Baader & Vechev, "A Unified Approach to Routing and Cascading for
LLMs", ICML 2025` prove (their Thm 1) that the quality-maximising router under an
expected-cost budget `B` is **not** a deterministic argmax: it is a convex
combination of two argmax strategies of `q_hat - lambda * c_hat`, mixed so that
expected cost lands exactly on `B`.

Our hull accounting grants that convex combination to every comparator class —
`BS`, `TASKPOL`, `TASKORC`, `ORC` are all 300-point `mu`-sweep upper hulls read
by interpolation at the router's cost `c*` — but **not to the router**:
`p1_hull_accounting/scripts/hullcore.py:decompose` scores `RTR` as the single
deterministic `lambda` point. A reviewer can cite their theorem and say we gave
the oracles a mixing device we withheld from the router.

The asymmetry runs *against* us. Hulling the router can only raise `RTR`, hence
make `slack = RTR - TASKORC` less negative, `residual = RTR - TASKPOL` larger,
and the between-task share smaller. So we measure it rather than argue about it.

## Protocol

`scripts/router_mixing_check.py` imports the hull core from
`../p1_hull_accounting/scripts/hullcore.py` (single source of truth; comparator
frontiers are bit-identical to the published ones). The only change is the router
side: instead of the single point `(c*_lambda, a_lambda)`, we take the upper hull
of the router's own 40 `lambda` points and read it at the same `c*`:

    RTR_hull(c*) = hull_at(upper_hull({(c*_lambda, a_lambda)}), c*)   >= RTR

**Why the `lambda` hull is exactly their strategy, not an approximation.** With
continuous head scores and per-model costs, exact ties in
`p_hat_m - lambda * cost_m` have measure zero — the script counts them and finds
**0 ties across the entire grid on both pools** — so the `gamma` tie-break of
their Alg. 1 never fires on any query. Its only function is to hit a budget lying
between two adjacent argmax regimes, and the set of (cost, quality) points
reachable by such a randomisation is precisely the upper hull of the router's own
operating points: a router that flips a coin between "follow the head at
`lambda_1`" and "at `lambda_2`" still consumes nothing but `p_hat`.

The budget set is unchanged (selection still uses the *original* point's
`gain >= 1pp`), so the 31 LRB / 17 RB points are the same ones the paper reports.

## Results (`results/router_mixing_check.json`)

Medians over non-trivial budgets.

| pool | budgets | pts raised | lift median / max | slack median | slack_hull median | **slack_hull max** | slack_hull < 0 |
|---|---|---|---|---|---|---|---|
| LRB | 31 | 20/31 | +0.098 / +0.576 | −1.151 | −0.736 | **−0.195** | **31/31** |
| RB  | 17 | 11/17 | +0.014 / +0.788 | −0.443 | −0.431 | **−0.344** | **17/17** |

| pool | residual | residual_hull | room | share | share_hull |
|---|---|---|---|---|---|
| LRB | +1.583 | +2.004 | 15.66 | 63.58% | 62.88% |
| RB  | +0.329 | +0.341 | 13.95 | 82.10% | 81.57% |

Three readings:

- **The title invariant is unaffected.** `48/48` budget points keep
  `RTR_hull < TASKORC`, and the tightest point is still a clear −0.195pp (LRB) /
  −0.344pp (RB). The router does not reach the label-reading per-task oracle even
  when it is allowed the provably optimal randomisation.
- **The plateau is unaffected in substance.** The residual moves +1.583 →
  +2.004pp on LRB and +0.329 → +0.341pp on RB, against 15.66 and 13.95pp of
  room; the LRB figure stays inside that pool's equivalence bound
  (`delta* = 2.86pp`, `p1_hull_accounting`).
- **The share barely moves** (−0.7 and −0.5pp), because the lift enters the
  denominator only.

The lift itself is small because the router's `lambda` curve is already close to
its own upper hull: 20/31 and 11/17 points sit strictly below it, by a median of
0.10 and 0.01pp.

## Reproduce

```bash
# from the repo root, on a box with routing/llmrouterbench artifacts present
python3 experiments/p1_router_mixing/scripts/router_mixing_check.py   # ~1 min
```

Inputs are the committed frontier artifacts only
(`router_data/supervised_pca96_seed42.p_te.npz`,
`router_data/routerbench/supervised_seed42.p_te.npz`, and the seed-42 0.7
splits); nothing is refit, so the run is deterministic.

## Convexified router × cost-uniform placement

`scripts/router_mixing_cost_uniform.py` closes the cross-product left open by
App. B(iv-v). By default it consumes the exact archived E2 rows, forms the
router hull from the union of the released and both cost-uniform
operating-point sets, and reads the convexified router against the committed
comparator hulls at those costs. This grants the router every point available
in either sensitivity arm and is therefore conservative for the small-residual
claim.

```bash
python3 experiments/p1_router_mixing/scripts/router_mixing_cost_uniform.py \
  --home /path/to/routing/llmrouterbench
```

Results in `results/router_mixing_cost_uniform.json`:

| pool | placement | deterministic residual | convexified residual |
|---|---|---:|---:|
| LRB | log-uniform | −0.108pp | +0.230pp |
| LRB | linear-uniform | +0.678pp | +0.830pp |
| RB | log-uniform | −3.556pp | −3.386pp |
| RB | linear-uniform | −3.152pp | −2.222pp |

The interaction raises the router, as it must, but does not reveal a hidden
positive RB remainder. The archived-budget source is
`experiments/p1_iclr_tier2/results/e2_cost_stratified.json`.
