# p1_camera_ready_table

Recomputes Table 2 of the paper (gain over the fixed mixture and over the task policy, overall and
in three budget bands, for LLMRouterBench, RouterBench, FusionBench and SPROUT) and the three
headline comparisons on LLMRouterBench.

```bash
python3 experiments/p1_camera_ready_table/scripts/budget_thirds_8x3.py   # 16 rows of Table 2
python3 experiments/p1_camera_ready_table/scripts/comparator_gains.py    # +9.28 / +4.51 / +0.19 pp
```

`results/budget_thirds_8x3.json` holds the expected output at full precision.

The scripts read the per-query predictions of the 8 splits x 3 seeds and the benchmark score
tables. The score tables and the MiniLM features are not in the git repository; they ship in the
evaluation package attached to the GitHub release (`routing_evaluation.zip`), which contains
everything these two commands need.
