#!/usr/bin/env bash
# Reproduce all CPU-only paper numbers end-to-end. ~a few minutes.
# GPU/heavy scripts (mi/mi_neural_decoder.py, mi/mi_truncation_control.py) are listed
# in REPRODUCE.md and run separately.
#
# Works from either layout, so the same script serves the code archive and the
# repository:
#   * code archive  ->  scripts live in  <archive>/code/     (bash reproduce/run_all.sh)
#   * repository    ->  scripts live in  routing/llmrouterbench/
# Environment: see requirements.txt at the repo root (pinned; scikit-learn 1.5.x is
# load-bearing for the Avengers-Pro fidelity anchor, see REPRODUCE.md).
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$HERE/../code" ]; then
  CODE="$HERE/../code"          # code archive layout
elif [ -d "$HERE/../routing/llmrouterbench" ]; then
  CODE="$HERE/../routing/llmrouterbench"   # repository layout
else
  echo "ERROR: found neither ../code (archive) nor ../routing/llmrouterbench (repo)" >&2
  echo "       next to $HERE -- run this script from where it ships." >&2
  exit 1
fi
cd "$CODE"
echo "script root: $CODE"

# The correctness matrices and cached embeddings are ~430MB and are NOT shipped
# in the archive (all public HF datasets). Fail once with the pointer, not with a
# FileNotFoundError per script. Probe a data file, not the baselines/ directory:
# the archive ships baselines/{routerdc,graphrouter} *code*, so the directory
# exists even when no data does.
if [ ! -f baselines/AvengersPro/data/seed42_split0.7/train.jsonl ]; then
  echo
  echo "ERROR: cached inputs are absent (no baselines/*/data/seed42_split0.7/)." >&2
  echo "       They are ~430MB and not shipped; rebuild them with the four steps" >&2
  echo "       in reproduce/DATA.md (public Hugging Face datasets only), then" >&2
  echo "       re-run. Nothing below can compute without them." >&2
  exit 1
fi

# PIPESTATUS, not the pipeline status: the grep filter would otherwise mask a
# script that died, and the run would look like it completed.
run(){
  echo; echo "######## $1 ########"
  python3 "$1" 2>&1 | grep -vE "Warning|warn|ConvergenceWarning"
  local st=${PIPESTATUS[0]}
  if [ "$st" -ne 0 ]; then echo "FAILED: $1 (exit $st)" >&2; return "$st"; fi
}

run decomp/within_between_metric_robust.py   # Tab decomp (MACRO) + §robustness (e) MICRO
run decomp/cost_aware_decomp.py              # C1 / Fig decomp / Tab costdecomp
run decomp/within_between_cost.py            # App costdecomp frontier sweep
run mi/mi_within_between.py              # Tab mi (C2)
run mi/mi_robustness.py                  # App mi-robust (encoders x estimators)
run decomp/partition_robustness.py           # App costdecomp partition robustness (W3)
run routers/baseline_faithful.py              # Tab official / headtohead baselines
run mi/mi_fusion_embed.py                # Tab mi FusionBench/EmbedLLM rows (embeds MiniLM-L6 inline; slow first run)
run verify/info_emergence.py                 # Tab emergence (C3) — answer-level generation sweep
run verify/verify_defer.py                   # Tab verify-full (C3) — gold-free verify-and-defer, 50 seeds
# --- reviewer-response experiments (this round) ---
run mi/within_task_signal.py             # §5 per-model within-task AUC 0.622 vs 0.795
run routers/router_diagnostics.py             # §5 prose / Supp. S7 MLP overfit
run decomp/bootstrap_share_ci.py             # §5 clustered-bootstrap CI on the shares (W2)
run decomp/subpool_decomp.py                 # Supp. S21 non-dominated sub-pool robustness
run decomp/homogeneous_domain_decomp.py      # App. J format-homogeneous MMLU-only decomposition
run mi/near_optimal_recovery.py          # Supp. S17 near-optimal / escalation targets
run mi/imbalance_within_task.py          # App. L imbalance-aware learners
run mi/anomaly_corner_detection.py       # App. L anomaly/fraud detectors
run mi/badcase_direction_analysis.py     # App. L which observable catches corner cases
run routers/two_stage_router.py               # Supp. S18 / §8 two-stage router
run mi/label_distribution_audit.py       # Supp. S10 AvgAcc not degenerate (routing-needed 11.7-40.1%)
run decomp/specialist_pools.py               # App. M same-price-tier specialist pools
run decomp/loto_costblind.py                 # Supp. S23 leave-one-dataset-out 75% + output-cost-blind 82%
# GPU / Bedrock (run separately): finetune_vs_frozen, mi_neural_decoder,
# mi_truncation_control, verify_goldfree_significance, llm_as_router,
# prompt_normalization (needs sentence-transformers)
echo; echo "######## DONE — compare against reproduce/REPRODUCE.md ########"
