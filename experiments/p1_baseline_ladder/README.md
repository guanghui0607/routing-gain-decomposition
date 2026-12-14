# p1_baseline_ladder

Re-scores the saved router predictions of the 8 splits x 3 seeds evaluation against three
comparators at the router's own cost: the best single model it can afford, a cost-matched mix of
models, and the best model per task chosen on training data. No training and no model calls.

To recompute (after rebuilding the benchmark tables):

```bash
python3 experiments/p1_baseline_ladder/scripts/audit_baseline_ladder.py \
  --out experiments/p1_baseline_ladder/results/baseline_ladder_results.json
```

`results/baseline_ladder_results.json` holds, for LRB and RB and for four routers (`head`, `prox`,
`shnitzer`, `avengers`), the gain over each comparator with repeated-holdout intervals. The
`LRB/head` entry is the source of the +9.28 / +4.51 / +0.19pp ladder in the paper.

Needs `scipy`, the prediction files under `experiments/p1_seed_split_hull/`, and the benchmark
tables rebuilt as described in `reproduce/DATA.md` (they are not shipped). The committed JSON is
the output of that run.
