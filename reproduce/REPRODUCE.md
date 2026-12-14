# Reproducing every data point in the paper

*Where Does LLM Routing Gain Come From? A Recoverability Plateau in Query-Based Routing*

> This file covers the **submitted single-split evaluation**. Section, table and appendix
> locators below refer to the submitted version and its technical appendix. The experiments
> added after review (8 splits x 3 seeds, fine-tuning, open routers) are under `experiments/`;
> see the top-level `README.md`. The folders `routing_artifacts/` and `archive/` mentioned
> below are not part of this release; `reproduce/DATA.md` describes how to rebuild the caches.

Every numeric claim in the paper (main text + technical supplement) maps to a
canonical script below; scripts that write a committed `*_results.txt` note it,
and that file holds the exact numbers the paper reports (all committed
expected-output files live in `routing/llmrouterbench/results/`). All scripts
are CPU-only except where marked **[GPU]** or **[Bedrock]**. Run from the code
dir:

```bash
bash reproduce/run_headline.sh   # the headline estimand only, ~3 min
bash reproduce/run_all.sh        # every CPU-only number in the paper
cd routing/llmrouterbench && python3 <script>.py   # one script at a time
```

`run_headline.sh` reproduces the single number the paper's main claim rests on
--- the within-task residual under the exact fixed-budget hull, with its
dataset-clustered interval --- from two scripts. Everything else below is a
robustness check on it.

Dependencies: `numpy`, `scikit-learn`, `sentence-transformers`, `transformers`
(only truncation/neural-decoder scripts need ST/transformers); `boto3` for the
Bedrock experiments. Data (correctness tables + cached embeddings) ships under
`routing/llmrouterbench/baselines/`, `routing_artifacts/`, and answer-level
traces under `archive/paper_v2/`.

**Locators.** The submission is two PDFs whose numbering is disjoint by design,
so every locator below is unambiguous about which one it points into.
`main_iclr.pdf` holds the 10-page body (§1–§9) and then appendix sections
**A–X** with floats **A1, A2, …**; `supp_iclr.pdf` holds supplement sections
**S1–S33** with floats **S1, S2, …**. The main paper has four tables:
Tab. 1 *falsification tests*, Tab. 2 *estimands*, Tab. 3 *decomposition at a
glance*, and Tab. 4 *query embedding tells you the task*. The paper's own
object→script map is Supp. **S31**
(Table S31); this file is the complement to it, recording the reproducibility
gaps rather than duplicating the map.

Every locator here was re-resolved against the compiled `.aux` files of the
current build. An earlier version of this file carried the *pre-split*
numbering — §5.1/§5.2/§5.4 subsections and appendix letters running up to AN —
and none of those locators exist any more: §5 has no subsections, and the
appendix stops at X because the material past it moved into the separately
compiled supplement. All of them have been remapped; the claims, scripts and
numbers in the rows below are unchanged.

---

## Main-text claims → script → result file

| Paper location | Claim / numbers | Script | Result file |
|---|---|---|---|
| **Abstract / C1 / Tab. “decomposition at a glance”** headline (hull) | LRB resid +1.58pp, share 63.6%, max cell +2.42; RB resid +0.33pp, share 82.1%; room 15.7/14.0pp | `decomp/exact_hull_decomp.py` | `results/exact_hull_decomp.json` |
| **Abstract / C1 / Fig. 1 / App. B** sensitivity (realized cost) | gain +11.6/+14.5pp; between 86/95%; within +1.7/+0.7pp; length 77/98% | `decomp/cost_aware_decomp.py` | `drop_judged_decomp.json` (LRB/all10) |
| **Abstract / C2 / Tab. “embedding tells you the task”** | within-task MI 0–2%, between 83–92% | `mi/mi_within_between.py`, `mi/mi_fusion_embed.py` | — |
| **§5** MLP overfit (main-text prose; table in Supp. S7) | RB 84.2/75.1; LRB 72.3/66.0; bs 79.4/65.1; oracle 84.7/93.9 | `routers/router_diagnostics.py` | `verification_s51_results.txt` |
| **§5** per-model within-task AUC | within 0.622 (n=116) vs across 0.795 | `mi/within_task_signal.py` | `verification_s51_results.txt` |
| **§5** clustered-bootstrap CI, hull (headline) | residual LRB +1.6 [−0.5,+3.3], RB +0.3 [−4.0,+0.9]; share 64% [19,112]%, 82% [53,264]% | `decomp/hull_share_bootstrap_ci.py` | — |
| **§5** clustered-bootstrap CI, realized (sensitivity) | residual LRB +1.7 [−0.2,+4.1], RB +0.7 [−0.2,+1.9] | `decomp/bootstrap_share_ci.py` | `bootstrap_share_ci_results.txt` |
| **Abstract / §5 / Supp. S29** seed-and-split exact-hull audit, uniform all-budget read | LRB shipped PCA −0.04pp, RB −0.21pp, FusionBench −2.84pp, SPROUT −1.05pp, each from 8 splits × 3 saved heads; the original gain≥1pp filter gives −0.05/−0.25/−2.97pp | `experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py`; original fit by `experiments/p1_seed_split_hull/scripts/seed_split_hull.py` | `experiments/p1_predicted_task_hull/results_ec2/{LRB,RB,FUSION,SPROUT}_CANONICAL/*.json` |
| **Abstract / §5 / Supp. S29** predicted-task sensitivity | Gold→predicted task costs −0.455pp [−0.593,−0.336] on FusionBench and −0.452pp [−0.801,−0.057] on SPROUT; router−predicted-task is −2.252pp [−2.584,−1.930] and −0.592pp [−0.974,−0.241]. LRB/RB gold→predicted differences both include zero. | `experiments/p1_predicted_task_hull/scripts/predicted_task_hull.py` | same four canonical JSON files |
| **Abstract / §6 / App. V** cross-fit limits on FusionBench and SPROUT | Fusion randomisation upper +1.76pp, MDE80 +1.60pp; SPROUT upper +1.04pp, MDE80 +1.45pp | `experiments/p1_gphi_crossfit/scripts/{gphi_crossfit,gphi_robustness,summarize_multisplit}.py`; `experiments/p1_floor_power/scripts/{floor_power,perm_repair}.py` | corresponding JSON files under each experiment's `results/` |
| **App. B** hierarchical (block) bootstrap, MMLU-as-one-block | RB residual +0.73 [−0.98,+1.62], share 95% [89,111]% (11 blocks); LRB unnested control reproduces [−0.18,+4.11] | `decomp/hierarchical_bootstrap_ci.py` | `results/hierarchical_bootstrap_ci.json` |
| **§6 / Supp. S3, Tab. S26 capacity ladder** levers to 7B | test macro 67.5–68.0; probe-AUC 0.78–0.82 | `routers/finetune_vs_frozen.py` **[GPU]** | — |
| **Supp. S3** FT hyperparameter sweep (leak-free epoch selection) | winner 66.0±1.0 vs same-run frozen 65.8; probe-AUC flat 0.80-0.82 | `routers/finetune_hparam_sweep.py` **[GPU]** → `results/ft_hparam_sweep_results.json` | — |
| **§6 / Supp. S33** data-invariance | ProxRouter RB 79.3→79.5, LRB 64.2/66.8/68.1/68.4 | `routers/data_scaling.py` (prints); `routers/data_scaling_table.py` (serializes + adds the three train-selected anchors) | `results/data_scaling.json` |
| **§6 (iii) / Supp. S4** truncation control | LRB 0.798→0.807, RB 0.707→0.712 | `mi/mi_truncation_control.py` **[bge-m3]** | `mi_robust_results.txt` |
| **§6 (iv) / App. D faithful baselines** length rule in band | LRB band 60.6–68.6 (len 65.3); RB 67.8–79.5 (len 79.4) | `routers/baseline_faithful.py` | — |
| **§7 / App. E–F** emergence + verify | agreement 0.49→0.75 (GSM, stored-answer endpoint), 0.49→0.78 (MATH); MATH +2.8 [+0.4,+5.2]; GSM 7×; MMLU −1.2..−5.0 | `verify/info_emergence.py`, `verify/verify_defer.py` **[Bedrock traces]** | — |
| **§8 / Supp. S18** two-stage router | task clf 96.9/90.0 → recovers 84/97% | `routers/two_stage_router.py` | `two_stage_router_results.txt` |

## Supplement appendices → script → result file

| Appendix | Content | Script | Result file |
|---|---|---|---|
| **A** proofs | Prop. 1 / Prop. 2 | (analytic) | — |
| **B** cost-aware decomposition | full λ-sweep, 86/95% realized share; hull and common-λ sensitivities | `decomp/cost_aware_decomp.py`, `decomp/exact_hull_decomp.py`, `decomp/common_lambda_decomp.py` | `drop_judged_decomp.json`, `exact_hull_decomp.json` |
| **Supp. S7–S8** decision overlap + robustness | κ≈0/0.4; leak-free 9/10; micro-acc | `routers/router_diagnostics.py`, `routers/bootstrap_significance.py` | `clean_protocol_results.txt`, `clean_sig_results.txt` |
| **C / Supp. S4** within-task MI robustness (encoders, estimators, M*_λ) | ≤2.9% linear, ≤0.1% trained | `mi/mi_robustness.py`, `mi/mi_neural_decoder.py` **[GPU]**, `mi/adaptive_lambda.py` | `mi_neural_results.txt`, `mi_robust_results.txt` |
| **Supp. S5** repeated-sampling ladder | labels 8–14% + M* counts (**[Bedrock]** live run; per-tier data not preserved — not script-reproducible); corner-case PR-AUC replaced by committed LRB recompute: emb 0.303/0.122/0.399 vs len 0.204/0.094/0.227 (emb above len on all three; all ≤0.40 at base rates 0.08–0.21) | `routers/ladder_pr_recompute.py` | — |
| **D** faithful baselines | AP 68.61 (K=60), Prox 68.27, IRT 67.36, Shn 60.64 | `routers/baseline_faithful.py`, `routers/proxrouter_baseline.py` | — |
| **E** emergence timeline | GSM 0.49→0.75 (full = stored answers; intermediate cells on 400-char-clipped text, approximate); MATH 0.49→0.78 | `verify/info_emergence.py` **[Bedrock traces]** | — |
| **F** gold-free verify-and-defer | tab:verify-full, 20 cells | `verify/verify_defer.py` **[Bedrock traces]** | — |
| **I** task-partition sensitivity | between-share 63→90% (LRB), →103% (RB) across 5 partitions | **REGENERATED** from committed code: `decomp/partition_sweep_full.py` (extends `partition_robustness.py` to the full 5 partitions: dataset/coarse-domain/length-quintile/dataset×length/K-means). Replaces the earlier unpreserved sweep; numbers shift a few points (e.g. coarse LRB 59→80%), monotone direction and all conclusions unchanged | `python3 routing/llmrouterbench/decomp/partition_sweep_full.py` |
| **J** format-homogeneous (MMLU-only) | 94% between; +14.5pp room ~0% recovered; within-subj 0.569 | `decomp/homogeneous_domain_decomp.py` | `homogeneous_domain_results.txt` |
| **Supp. S17** near-optimal / escalation targets | T1 +4%/−1%; T2 0.564; T3 0.596/0.535 | `mi/near_optimal_recovery.py` | `near_optimal_results.txt` |
| **L** imbalance / anomaly / bad-case + eval protocol | imbalance-aware ties naive; anomaly ~chance; no cheap observable | `mi/imbalance_within_task.py`, `mi/anomaly_corner_detection.py`, `mi/badcase_direction_analysis.py` | `imbalance_within_task_results.txt`, `anomaly_corner_detection_results.txt`, `badcase_direction_results.txt` |
| **Supp. S18** two-stage router | task clf → per-task policy 84/97% | `routers/two_stage_router.py` | `two_stage_router_results.txt` |
| **Supp. S20** LLM-as-router (one additional decoder baseline, not an upper bound) | Sonnet 4.6, within-task recovery −3% (LLM 65.7/66.5 vs task policy 66.4/67.1; agrees 62%; 32 no-parse cases re-elicited via converse tool-use — zero unparsed) | `routers/llm_as_router.py` **[Bedrock]** | `llm_as_router_results.txt` |
| **Supp. S21** non-dominated sub-pool robustness | within-task gain ≈0 on sub-pools | `decomp/subpool_decomp.py` | — |
| **data-scaling ladder** (Supp. S33) | LRB 64.21/66.76/68.07/68.35, RB 79.26→79.50 (3 seeds); anchors bs 65.11/79.39, task policy 66.35/78.91, oracle 84.71/93.93 | `routers/data_scaling_table.py` | `results/data_scaling.json` |
| **heavy-router grid** (Supp. S26; grid in S32) | 18 GraphRouter + 12 RouterDC configs, validation-selected within each checkpoint rule; within-task residual negative across the grid | `baselines/heavy_router_grid.py` **[GPU]** (`--configs` shards it across instances; `baselines/heavy_grid_merge.py` merges shards and selects once over the full grid) | `results/{graphrouter,routerdc}_grid.json` |

**Fidelity anchor:** faithful Avengers-Pro+MiniLM (K=60/top-p/β=9) reaches 68.61
AvgAcc at seed 42, within 0.1pp of the published 68.58 (LLMRouterBench
Table 12).

## Previously-uncommitted controls (now reconstructed)

These four supplement controls originally ran from scratch scripts that were not
committed; canonical scripts are now checked in and reproduce the paper:

| Appendix / §  | Claim | Script | Result file | Status |
|---|---|---|---|---|
| **Supp. S10** label distribution | tied-best 6.5/11 RB, 8.3/13 LRB…; routing-needed 11.7–40.1% | `mi/label_distribution_audit.py` | `label_distribution_results.txt` | reproduces (routing-needed within ~1–3pp: train+test-pooled vs test-only) |
| **App. M** specialist pools | rooms +9.2/+15.2/+9.7pp; head & kNN recover ~0 | `decomp/specialist_pools.py` | `specialist_pools_results.txt` | rooms reproduce exactly; recovery ~0 ✓ |
| **Supp. S23** LOTO + cost-blind | length recovers **75%** on unseen datasets; blind share **82%** | `decomp/loto_costblind.py` | `loto_costblind_results.txt` | reproduces **exactly** |
| *(Q&A supplement)* length vs difficulty | corr(len,difficulty) pooled **−0.11/−0.08**; len→task-ID **62.4%** (chance 34.7%); bin composition | `decomp/length_difficulty_corr.py` | `length_difficulty_results.txt` | new (2026-07; backs QA_PREP.md Q2) |
| **§6 / App. H** prompt-template stripping | task-ID 97.0→94.9%; length λ0 65.3→65.2, peak 65.8→65.2 | `mi/prompt_normalization.py` | `prompt_normalization_results.txt` | reproduces (paper updated to these committed-script values; the earlier 87.6% came from a more-aggressive unpreserved strip recipe) |

All four controls now reproduce from committed scripts. The prompt-stripping
paragraph's numbers were updated in the paper to the committed-script values
(the raw length frontier 65.3/65.8 matches the paper exactly; the earlier 87.6%
task-ID figure used a more-aggressive strip recipe that was not preserved — the
committed recipe gives 94.9%, and the conclusion, that stripping barely dents
recovery, is unchanged and slightly stronger).

## Answer-level data (§7)
8-Bedrock-model traces for GSM8K/MATH-500/MMLU/MBPP in
`archive/paper_v2/{gsm8k,math500,mmlu,mbpp}_8m.jsonl` (per-model answer,
gold-checked correctness, real per-query cost). `math500_8m.jsonl` text is
clipped to 400 chars, so `verify/info_emergence.py` reads `math500_fulltext.jsonl`
with a boxed-only parser. `gsm8k_8m.jsonl` text is also storage-clipped to 400
chars (full generations not retained): its f=1.0 endpoint uses the stored
per-model `answer` fields (exact); intermediate-f cells re-parse the clipped
text and are approximate (the script prints this caveat). Embeddings `{gsm8k,math,mmlu}_emb.npy` also there.

## 2026-07 numeric-audit additions
- **Per-task probe AUC** (Table A4, probe-AUC column):
  `mi/pertask_probe_auc.py` — added as the canonical source during the
  full numeric audit; the table now matches its output (0.48–0.76 band).
- **AP fidelity anchor (68.61)**: scikit-learn K-means is
  version-sensitive, and the sensitivity is **not monotone in version**:
  the anchor reproduces under 1.5.x and under 1.8.0 (68.61), but 1.6.1
  lands at 67.45. No committed JSON stores 68.61, so this anchor is
  environment-dependent by roughly as much as the fidelity deviation it
  is meant to certify — read it as "our reimplementation is within ~1pp
  of the reference", not as an exact match. Pin the version before
  re-running `routers/baseline_faithful.py`.
- **App. I partition table, RB K-means residual (−0.3)**: `decomp/partition_sweep_full.py`
  seeds KMeans but re-encodes with SentenceTransformer at run time without
  pinning the encoder build; re-runs return −0.5. Sign and conclusion
  unchanged; the printed cell needs regenerating against a pinned encoder.
- **Which Shnitzer/IRT run is authoritative**: the printed
  matched-budget, λ-swept cells (Shnitzer 60.6 LRB / 67.8 RB; IRT 67.4
  LRB). The 5-seed JSONs sweep a different configuration space for the
  variance analysis and contain a Shnitzer that beats best-single
  (68.36 / 79.67) — no claim in the paper rests on those cells.
- **Supp. S10 routing-needed**: the tex reports the train+test-pooled
  protocol (24.9/19.8/40.1%); this script's test-only rule gives
  23.9/19.5/37.6%. Both stated in the tex; conclusions use the range.

## Reviewer-round-3 additions (2026-07)
- **Cost pricing of per-group policies**: a per-task (or per-cell, per-length-bin)
  selection is priced at `lambda*(D*n_d/N)`, not a uniform `lambda`, so every
  decomposition row optimizes the same objective as the hull accounting —
  macro accuracy vs query-weighted \$/query. The router stays unweighted: it
  sees only the query, so it cannot know `n_d`. Affects the task-policy /
  length-rule rows of `decomp/cost_aware_decomp.py`,
  `cost_aware_decomp_orb.py`, `bootstrap_share_ci.py`,
  `partition_robustness.py`, `partition_sweep_full.py`,
  `homogeneous_domain_decomp.py`, `subpool_robustness.py`,
  `task_mean_ablation.py`, `loto_costblind.py`,
  `rb_threshold_sensitivity.py`, `routers/two_stage_router.py`.
- **Hull-CI grid**: `decomp/hull_share_bootstrap_ci.py` uses the same
  300-point `MU` grid as `cost_matched_decomp_hull.py`, so the interval is an
  interval for the published point estimator.
- **RouterBench split order**: `decomp/rb_threshold_sensitivity.py` recovers the
  dataset iteration order from the committed `train.jsonl` rather than
  `value_counts()` (ten kept eval_names tie at 100 queries and pandas breaks
  that tie version-dependently, which would move 300 test rows).
- **MI task weighting** (main-text Tab. 3 caption, App. C):
  `audit/mi_task_weighting.py` — recomputes the within-task MI bound under both
  query-weighted (as shipped) and macro/AvgAcc-aligned aggregation from the
  same per-task values. Macro is *lower* (LRB 2.00→1.56%, RB 1.57→0.35%), so
  the reported figures are the conservative ones. → `results/mi_task_weighting.json`
- **Crossed random effects** (App. B):
  `decomp/random_effects_resid.py` — budget×dataset crossed random-effects CI
  on the within-task residual, next to the dataset-clustered and two-way
  cluster bootstraps. All three intervals coincide; dataset variance dominates
  budget variance ~12×. → `results/random_effects_resid.json`
- **Price-spread sensitivity** (Supp. S22):
  `decomp/repricing_sensitivity.py` — reprices the same frozen correctness
  matrices under four cost vectors (shipped 47×/71×; log-affine compression of
  the spread to 5× and 10×, holding the pool's mean price fixed; and 20 random
  price permutations, which keep the spread but destroy the price↔capability
  correlation) and re-runs the identical decomposition. The absolute within-task
  residual is flat: LRB +1.71/+1.96/+1.89/+1.70, RB +0.73/+0.73/+0.73/+0.71pp.
  Two protocol notes: compression preserves the mean price because λ has units
  of accuracy-per-dollar, so a fixed λ grid would otherwise sample a different
  part of the frontier; and permutation draws where no budget clears the 1pp
  gain bar are counted and printed (RB 3/20), not silently dropped. A 100×
  wider λ grid is also swept and reported. → `results/repricing_sensitivity.json`
- **Grader robustness** (Supp. S23): `decomp/drop_judged_decomp.py` — re-runs the
  decomposition with LRB's two LLM-judged datasets (`simpleqa`, `hle`; 1946 of
  3738 test queries) removed, recomputing D, n_d and the macro average on the
  kept groups. Within-task residual +1.71 → +1.78pp (share 87% → 86%); a
  stricter six-dataset mechanically-graded condition gives +1.91pp / 81%. Oracle
  room falls 18.4 → 15.9pp as the two largest-gap datasets go.
  → `results/drop_judged_decomp.json`
- **Budget accountings**: `decomp/exact_hull_decomp.py` (fixed-budget hull by
  exact breakpoint enumeration) and `decomp/common_lambda_decomp.py` (single
  scalar utility) — the two accountings reported alongside realized-cost.
- **Other audit scripts**: `audit/verify_three_claims.py` (end-to-end recheck of
  C1–C3), `decomp/micro_decomp.py` (query-weighted variant),
  `decomp/multisplit_decomp.py` (split-seed robustness),
  `decomp/group_dispersion_audit.py` (per-dataset spread behind the CIs),
  `decomp/fusionbench_cost_decomp.py` (external-pool replication),
  `router_vs_router_ec2.py` (router-vs-router head-to-head).

## Reviewer-round-4 additions (2026-07-30)
- **Leak-free split re-draws** (Supp. S29, Table S28): `decomp/leakfree_redraw.py`
  re-runs the re-draws on *raw* per-query encoder caches — no PCA, no scaler, so
  nothing is fit outside a train half. LRB residual means −0.478 (raw MiniLM-384),
  −1.722 (Cohere-1536), −4.577 (Titan-1024) vs +0.245 for the shipped multiview
  PCA-96 (the leaky contrast); RB −0.031. 8 draws × 3 head seeds per row (135 head
  fits), split seed and head seed decoupled so between-draw and within-draw
  head-seed spread are separable. Needs the four raw `.npy` caches (see `DATA.md`);
  the shipped-PCA row additionally needs `pca_sweep_wide/multiview_pca96.npy`.
  → `results/leakfree_redraw.json`
- **Supervision target** (Supp. S5, supervision-target table):
  `decomp/multidraw_supervision.py` refits the head with only the training label
  changed — single draw / majority / mean-of-k / shuffled control — always
  *evaluating* on mean-of-k. Within-task gain −0.94 / −1.66 / −2.24 / −0.44 pp
  against +10.54pp of room; paired mean-of-k − single-draw = −1.60pp
  [−3.76, +0.50], p=0.153 (query-clustered bootstrap, B=2000). Reads
  `resample_lrb/samples.jsonl` (shipped) and re-encodes the 300 queries with
  MiniLM-L6-v2, so it needs no API spend.
  → `results/multidraw_supervision.json`

## DEPRECATED (do not use)
- `decomp/within_between.py` — early binarized/test-peek version; superseded by
  `decomp/within_between_metric_robust.py`. (An even earlier
  `verify_defer_acceptor.py` — pre-consensus-gate, superseded by
  `verify/verify_defer.py` — has been removed entirely.)

## Note on the research directory
`routing/llmrouterbench/` now holds only the canonical scripts behind the
paper's numbers plus their expected-output `*_results.txt` anchors;
`run_all.sh` runs the CPU-only subset end-to-end. The exploratory
scripts from the research process are not part of this release.
