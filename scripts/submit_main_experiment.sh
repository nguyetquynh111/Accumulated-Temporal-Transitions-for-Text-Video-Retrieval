#!/usr/bin/env bash
# Main experiment (T3.1), states-only model vs transition model (states + dz), both two-stage with the
# token-level matcher. The transition model is already trained; this submits what is missing:
#   1. States-only stage 1: cosine-only encoder on [z, 0] tokens (pipelines.train), one array task
#      per seed, each evaluated on test afterwards (states-only encoder baseline row).
#   2. States-only stage 2: token-level matcher on that encoder (after its seed's stage 1 succeeds),
#      then states-only reverse-time evaluation of that seed.
#   3. Transition-model re-evaluation of the existing checkpoints (per-query ranks and rankings, no
#      training), then transition-model reverse-time evaluation.
# Usage: bash scripts/submit_main_experiment.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p logs

SEEDS=(42 43 44)  # must match the array order in train_eval_single_stage.sbatch
s1=$(RUN_NAME=ablation_state_only_without_query_conditioning \
     sbatch --parsable scripts/train_eval_single_stage.sbatch \
     --video-input state_only --no-query-conditioning)
echo "States-only stage 1 (array, seeds ${SEEDS[*]}): $s1"
for task in 0 1 2; do
  seed="${SEEDS[$task]}"
  s2=$(sbatch --parsable --dependency="afterok:${s1}_${task}" scripts/train_token_matcher.sbatch \
       --encoder state_only --seeds "$seed")
  rev=$(sbatch --parsable --dependency="afterok:$s2" scripts/train_token_matcher.sbatch \
       --encoder state_only --reverse-time --seeds "$seed")
  echo "seed $seed: states-only stage 2 $s2 -> states-only reverse-time $rev"
done
transition=$(sbatch --parsable scripts/train_token_matcher.sbatch --encoder full_transition --eval-only --seeds 42 43 44)
transition_rev=$(sbatch --parsable --dependency="afterok:$transition" scripts/train_token_matcher.sbatch \
  --encoder full_transition --reverse-time --seeds 42 43 44)
echo "Transition-model re-evaluation: $transition -> reverse-time: $transition_rev"
echo "Watch with: squeue -u $USER   Logs: logs/"
