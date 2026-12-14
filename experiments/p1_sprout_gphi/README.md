# SPROUT full matched-budget audit

This experiment adds a natural 19-cluster, 13-model, per-query-priced pool to
the exact-hull seed/split audit and the cross-fit ceiling/power-floor audit.

The MiniLM cache follows the official SPROUT train/test row order:

```bash
python experiments/p1_sprout_gphi/scripts/prepare_sprout_embeddings.py
python experiments/p1_seed_split_hull/scripts/seed_split_hull.py \
  --pool SPROUT --draws 8 --head-seeds 3 --include-committed
python experiments/p1_gphi_crossfit/scripts/gphi_crossfit.py --pool SPROUT
python experiments/p1_floor_power/scripts/floor_power.py \
  --pool SPROUT --cue-seeds 40 --null-reps 300
```

## Completed EC2 evidence

- Exact matched-budget hull, eight independent redraws and three head seeds
  averaged within redraw: residual `-1.05pp [-1.51,-0.60]`, negative on `8/8`
  redraws, against `10.0pp` mean `ROOM`.
- Cross-fit per-task ridge on the official split: point `+0.11pp`; one-sided
  clustered upper `+1.21pp` (`12.1%` of `ROOM`).
- Across eight redraws, the cross-fit arm minus its own within-task-shuffled
  twin is `+0.16pp [-0.25,+0.56]`.
- The stronger pooled arm minus its own twin is `-0.67pp
  [-2.28,+0.88]` on the official split and `-0.48pp [-1.06,+0.04]`
  across redraws.
- The calibrated within-task randomisation frame passes its type-I gate
  (`0.023` at nominal `0.025`), has an 80%-power MDE of `+1.45pp`
  (`14.5%` of `ROOM`) and all-seed floor `+2.31pp`; the corresponding
  `97.5%` upper endpoint is `+1.04pp`. The class limit is therefore still
  resolution-limited, but at roughly one seventh rather than half of `ROOM`.

The 40-seed calibrated power artifact is generated separately under
`experiments/p1_floor_power/results/`; its post-processing uses the exact
`p <= alpha` permutation rule documented by `perm_repair.py`.
