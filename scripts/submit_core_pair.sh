#!/usr/bin/env bash
set -euo pipefail
if [[ -n "${CORE_RESUME:-}" || -n "${CORE_RUN:-}" ]]; then
  echo 'Unset CORE_RESUME and CORE_RUN for a fresh pair; resume each arm separately.' >&2
  exit 2
fi
mkdir -p logs
for variant in mcts hybrid; do
  job=$(sbatch --parsable "$@" --job-name="core-$variant" \
    --export="ALL,CORE_VARIANT=$variant" scripts/train_core_extensive.slurm)
  job="${job%%;*}"
  printf '%s job: %s\nRun: artifacts/mcts/core-%s-%s\nLog: logs/core-%s-%s.log\n' \
    "$variant" "$job" "$variant" "$job" "$variant" "$job"
done
