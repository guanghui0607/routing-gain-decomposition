# p1_orb_pool_ablation — what drives ORB-mixed's +3.4pp residual? (a reviewer

a reviewer asked whether ORB-mixed's +3.4pp within-task residual means the
plateau is pool-dependent, with capability-diverse frontier models leaving more
within-task signal. ORB-mixed shares its 13 frontier models with LRB (residual
~0), so it differs from LRB only by (a) four ~8B open-weight models and (b) three
ArenaHard sub-category subsets (coding, creative writing, math) LRB lacks.

`scripts/orb_pool_ablation.py` reruns the exact protocol of
`routing/llmrouterbench/decomp/cost_aware_decomp_orb.py` (MiniLM logistic proxy,
realized-cost accounting, model-mean cost, 40 lambdas, median over cells with
gain > 1pp) on four arms, on the committed seed-42 split and on 8
dataset-stratified 70/30 redraws (approx. Nadeau–Bengio 95%). Ran on EC2
`judge-worker` (<instance-id>), 2026-10-30.

| arm | models | subsets | N test | committed residual | redraw mean [NB95] | redraws > 0 |
|---|---|---|---|---|---|---|
| full | 17 | 8 | 883 | +3.35 | +1.51 [−0.17, +3.19] | 8/8 |
| frontier13 | 13 | 8 | 883 | +3.35 | +1.50 [−0.30, +3.30] | 8/8 |
| shared5 | 17 | 5 | 657 | +0.40 | −1.87 [−4.77, +1.03] | 1/8 |
| frontier13_shared5 | 13 | 5 | 657 | +0.40 | −1.38 [−3.78, +1.02] | 1/8 |

Positive control: `full` on the committed split reproduces the published
+3.3522pp (3.35223 here).

Reading:
- The four ~8B models do not drive the residual (neither policy picks them often
  enough to move it; frontier13 redraws differ only slightly from full).
- The excess comes from the three ArenaHard sub-category subsets. On the five
  subsets shared with LRB the residual is +0.40pp on the committed split and
  negative on average over redraws, consistent with LRB.
- The committed split is again the favourable draw (+3.35 vs redraw mean +1.51).
- Not a claim that ArenaHard sub-categories carry recoverable within-task signal
  in general: 3 subsets, ~226 test queries, LLM-judged scores.

Results: `results/orb_pool_ablation.json`, log `results/orb_pool_ablation.log`.
