#!/usr/bin/env bash
# Submit two bounded learning pilots after a CUDA preflight. No automatic scaling.
set -euo pipefail
if [[ -n "${CORE_RESUME:-}" || -n "${CORE_RUN:-}" || "${CORE_READINESS_ONLY:-0}" == 1 || "${CORE_PREFLIGHT:-0}" == 1 ]]; then
  echo 'Unset CORE_RESUME, CORE_RUN, CORE_READINESS_ONLY and CORE_PREFLIGHT before submitting pilots.' >&2
  exit 2
fi
scope="${CORE_SCOPE:-standard}"
case "$scope" in standard|core-small) ;; *) echo 'Pilots support standard or core-small only.' >&2; exit 2;; esac
mkdir -p logs
preflight=$(CORE_PREFLIGHT=1 sbatch --parsable "$@" --job-name=core-preflight --time=00:30:00 scripts/train_core_extensive.slurm)
preflight="${preflight%%;*}"
printf 'Preflight: %s\nLog: logs/core-preflight-%s.log\n' "$preflight" "$preflight"
export CORE_SCOPE="$scope" CORE_RUN_PREFIX="learning-$scope" CORE_AUDIT_OPENINGS=1
export CORE_SIMULATIONS="${CORE_SIMULATIONS:-128}" CORE_MOVE_SECONDS="${CORE_MOVE_SECONDS:-2}"
export CORE_GAMES_PER_UPDATE=8 CORE_EPOCHS=1 CORE_UPDATES_PER_ROUND=16
export CORE_VALUE_PARAMETERIZATION=heuristic_residual CORE_VALUE_REPLAY_SAMPLING=uniform_and_tail CORE_VALUE_REPLAY_GAMES=128
export CORE_AB_DEPTH=2 CORE_AB_NODES=64 CORE_AB_EVERY=16 CORE_AB_SECONDS=0.025
export CORE_MAX_GAMES="${CORE_MAX_GAMES:-256}" CORE_SECONDS="${CORE_SECONDS:-14400}" CORE_TOTAL_SECONDS="${CORE_TOTAL_SECONDS:-14400}"
export CORE_VALIDATION_GAMES="${CORE_VALIDATION_GAMES:-16}" CORE_MIN_DEV_GAMES="${CORE_MIN_DEV_GAMES:-8}"
export CORE_ORDINARY_PROBE_GAMES="${CORE_ORDINARY_PROBE_GAMES:-16}" CORE_PROBE_EVERY_GAMES=64
export CORE_BURN_IN_GAMES=64 CORE_LOSS_EVERY_GAMES=64 CORE_LOSS_PATIENCE=2 CORE_STRENGTH_PATIENCE=3
export CORE_VALUE_GATE_SOURCE=calibration CORE_CALIBRATION_EVERY=64 CORE_CALIBRATION_GAMES=16
export CORE_CALIBRATION_MINIMUM_GAMES=12 CORE_CALIBRATION_ATTEMPTS=4
export CORE_MAX_CLOSED_GATE_GAMES=192 CORE_SEARCH_DIAGNOSTICS=1 CORE_REQUIRE_IMPROVEMENT=1
for variant in mcts hybrid; do
  job=$(CORE_VARIANT="$variant" sbatch --parsable "$@" --job-name="pilot-$variant" --time=06:00:00 \
    --dependency="afterok:$preflight" scripts/train_core_extensive.slurm)
  job="${job%%;*}"
  printf '%s pilot: %s\nRun: artifacts/mcts/learning-%s-%s-%s\nLog: logs/pilot-%s-%s.log\n' \
    "$variant" "$job" "$scope" "$variant" "$job" "$variant" "$job"
done
echo 'Exit 0 requires RL updates, actual learned-value self-play, and two adequate improving development checks.'
echo 'Exit 3 means the pilot did not qualify. Inspect summary.json and calibration gates before scaling.'
