#!/usr/bin/env bash
# Reproduce ONLY the paper's headline estimand: the within-task residual under
# the exact fixed-budget hull, plus its dataset-clustered bootstrap interval.
# Two scripts, ~3 minutes, CPU-only. Everything else in the paper is a
# robustness check on these two numbers; run_all.sh runs those.
#
# Expected output (LRB / RB):
#   within-task residual   +1.58pp / +0.33pp   (main text prints +1.6 / +0.3)
#   between-task share      63.6%  /  82.1%    (main text prints 64% / the
#                                               75% cell at $.003)
#   oracle within-task room +15.66pp / +13.95pp
#   bootstrap 95% CI        [-0.5,+3.3] / [-4.0,+0.9]pp
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ -d "$HERE/../code" ]; then
  CODE="$HERE/../code"
elif [ -d "$HERE/../routing/llmrouterbench" ]; then
  CODE="$HERE/../routing/llmrouterbench"
else
  echo "ERROR: found neither ../code (archive) nor ../routing/llmrouterbench (repo)" >&2
  echo "       next to $HERE -- run this script from where it ships." >&2
  exit 1
fi
cd "$CODE"
echo "script root: $CODE"

if [ ! -f baselines/AvengersPro/data/seed42_split0.7/train.jsonl ]; then
  echo
  echo "ERROR: cached inputs are absent (no baselines/*/data/seed42_split0.7/)." >&2
  echo "       They are ~430MB and not shipped; rebuild them with the three steps" >&2
  echo "       under 'Rebuild in three steps' in reproduce/DATA.md (public" >&2
  echo "       Hugging Face datasets only)." >&2
  exit 1
fi

run(){
  echo; echo "######## $1 ########"
  python3 "$1" 2>&1 | grep -vE "Warning|warn|ConvergenceWarning"
  local st=${PIPESTATUS[0]}
  if [ "$st" -ne 0 ]; then echo "FAILED: $1 (exit $st)" >&2; return "$st"; fi
}

run decomp/exact_hull_decomp.py        # point estimates + per-budget table
run decomp/hull_share_bootstrap_ci.py  # dataset-clustered 95% intervals

echo; echo "######## DONE — compare against the header of this script ########"
