#!/usr/bin/env bash
#SBATCH --job-name=core-final-eval
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@300
set -euo pipefail

cd -- "${CORE_SOURCE:-${SLURM_SUBMIT_DIR:?Submit from the source root}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python_bin="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
exec "$python_bin" -B -m chess_app.mcts_training.final_core_benchmark run-shard \
  --root "${CORE_FINAL_ROOT:?Set CORE_FINAL_ROOT to the prepared benchmark}" \
  --index "${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}" --workers "${CORE_EVAL_WORKERS:-12}" \
  --seconds "${CORE_EVAL_SECONDS:-85800}"
