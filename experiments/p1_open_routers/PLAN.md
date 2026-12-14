# p1_open_routers — open-source routers (2025–2026) under the primary 8×3 protocol

Pre-registered 2026-10-30, before any router number. Requested by the user, for the post-review ("are there
newer methods with released code we can run?").

## Routers (selection from a verified code search, 2026-10-30)
| adapter | method | code | variants reported |
|---|---|---|---|
| `saverouter` | SaveRouter, arXiv 2609.37402 | github.com/LAMDA-Model-Reuse/SaveRouter (MIT, official) | `saverouter` (full supervision: every training row has every model's outcome) and `saverouter_taskonly` (its own "w/o query residual" ablation arm) |
| `orbit` | EquiRouter (2602.03478), OmniRouter (2502.20576), UniRoute (2502.08773), RouteFM (2609.37362), Causal RM-Softmax (2505.16037) | github.com/LAMDA-Model-Reuse/ORBIT (MIT; a re-implementation, because the official EquiRouter and OmniRouter repos return 404) | one variant per method |
| `carrot` | CARROT, arXiv 2502.03261 | github.com/somerstep/CARROT (official) | `carrot_knn` (its kNN estimator on our embeddings) |
| `lrb_adaptors` | MODEL-SAT, EmbedLLM, GraphRouter | github.com/ynulihao/LLMRouterBench `baselines/` (the benchmark authors' adaptors) | one variant per method that can be fitted per split; any that cannot is reported as not run, with the reason |

## Protocol (identical to `p1_published_routers_8x3`)
- **Pools.** LRB and RB.
- **Splits.** Eight stratified 70/30 redraws (split seeds 1001–1008, `seed_split_hull.stratified_split`).
- **Features.** The pool-default MiniLM-384 features, L2-normalized. A router that needs text takes it in the
  committed row order, as `routerdc_8x3.py` does.
- **Fitting.** Every fit, normalization and hyperparameter choice uses the split's TRAINING rows only.
  Hyperparameters are the published defaults; any internal selection is done on a carve-out of training rows.
  Test-row task labels are never given to a router.
- **Scores.** Per-model scores are written as `split_<s>_head_<h>.npz` and read by the unchanged
  `predicted_task_hull.py`, through `scripts/open_router_8x3.py`.
- **Cost-aware methods.** A method with its own cost trade-off emits its quality/utility scores. The shared
  λ-grid of the hull prices cost, as it does for every other router.

## Estimand and decision rule (fixed now)
- **Primary.** Router − out-of-split predicted-task lookup on the exact mixing hull, over budgets where the
  router gains ≥ 1pp (`aggregate_router_gain_ge_1pp.router_minus_predicted`). The mean over the 8 split
  means, with a Nadeau–Bengio-corrected 95% CI (test/train ratio of the pool), exactly as Table 3.
- **Also reported.** All-budget aggregate; λ = 0 macro accuracy; number of negative splits.
- **Decision.** A router "beats the lookup" only if the NB 95% lower bound is > 0. A point estimate inside
  [−1, +1]pp with a CI spanning 0 is reported as "no detectable gain".
- **SaveRouter check.** Under this protocol, `saverouter` − `saverouter_taskonly` (same splits) is reported as
  the matched-protocol version of its own ablation (+1.63pp in the SaveRouter paper, sparse supervision, LRB).

## Integrity
- Numbers enter RESULTS.md only after being re-read from the JSON.
- A method that cannot be run faithfully is reported as such; it is never silently swapped for a different
  method.
- Re-implementations (ORBIT) are labelled as re-implementations.

## Amendments
- 2026-10-30, after the first results (CARROT; SaveRouter LRB). The NB interval is reported for BOTH aggregates.
  The plan named gain ≥ 1pp as primary but also said "exactly as Table 3", and the Table 3 certificate uses the
  all-budget aggregate. `scripts/summarize.py` uses the same `corrected_summary` as that certificate.
- 2026-10-30. SaveRouter on LRB came out at +1.15 [+0.02, +2.27] NB (gain ≥ 1pp), 0/8 splits negative. Its
  query residual uses TF-IDF word/char n-grams on the full query text, a different signal from every dense-embedding
  router we have tested. Two audits are fixed BEFORE any further SaveRouter number is looked at:
  1. **Duplicate audit.** For each split, the share of test queries whose normalized text (lowercased,
     whitespace-collapsed) also appears among the training queries. Then the λ = 0 macro gain of `saverouter` over
     `saverouter_taskonly`, computed separately on duplicate and non-duplicate test rows. If the gain is carried
     by duplicate rows (non-duplicate gain ≤ 0.25 × overall), the LRB result is reported as a near-duplicate
     effect, not query-level routing.
  2. **Feature ablation.** The same SaveRouter with the residual fitted on the dense MiniLM features instead of
     TF-IDF (variant `saverouter_dense`), through the full 8×3 protocol. If `saverouter_dense` ≤ 0 while
     `saverouter` > 0, the gain is attributed to lexical features.
- 2026-10-31, convergence checks (user-requested, before any number from them).
  1. **ORBIT.** EquiRouter, OmniRouter, UniRoute and RM-Softmax train for a fixed number of epochs without
     validation. They are re-run on LRB, 8 splits, with every epoch count doubled (adapter env `ORBIT_EPOCH_MULT=2`),
     all else identical. If no variant's residual moves by more than 0.5pp and no conclusion changes (NB lower
     bound > 0 or not), the defaults are treated as converged. Otherwise the 2× results are reported alongside and the
     change is discussed. RouteFM is a frozen checkpoint and is not re-run.
  2. **GraphRouter.** Its validation-selected epoch per split is extracted from the work files and reported (end of
     schedule = possibly unconverged).
