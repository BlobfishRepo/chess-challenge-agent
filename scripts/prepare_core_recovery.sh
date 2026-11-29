#!/usr/bin/env bash
# Submit unit/GPU preflight, then real Core readiness for both corrected arms.
set -euo pipefail
if [[ $# -lt 1 ]]; then
  echo "Usage: $0 TRAINED_MODEL_CHECKPOINT [SBATCH_OPTIONS...]" >&2; exit 2
fi
checkpoint="$1"
shift
if [[ ! -f "$checkpoint" ]]; then
  echo 'Checkpoint is missing; wait for the previous training stage to finish saving final.pt.' >&2; exit 2
fi
if [[ -n "${CORE_RESUME:-}" || -n "${CORE_RUN:-}" ]]; then
  echo 'Unset CORE_RESUME and CORE_RUN before preparing a new protocol.' >&2; exit 2
fi
mkdir -p logs
preflight=$(CORE_PREFLIGHT=1 sbatch --parsable "$@" --job-name=core-preflight --time=00:30:00 scripts/train_core_extensive.slurm)
preflight="${preflight%%;*}"
printf 'Preflight job: %s\nLog: logs/core-preflight-%s.log\n' "$preflight" "$preflight"
export CORE_WARM_START="$checkpoint" CORE_READINESS_ONLY=1 CORE_SECONDS=21600
export CORE_SEED="${CORE_RECOVERY_SEED:-2026211902}"
unset CORE_PREFLIGHT
bash scripts/submit_core_pair.sh "$@" --time=08:00:00 --dependency="afterok:$preflight"
echo 'These are readiness-only jobs: they stop before optimization and save resume.pt only after coverage passes.'
echo 'After readiness succeeds, resume each arm separately with CORE_READINESS_ONLY unset; see docs/CORE_EVALUATION_RECOVERY.md.'
