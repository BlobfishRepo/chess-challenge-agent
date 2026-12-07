#!/usr/bin/env bash
#SBATCH --job-name=core-final-report
#SBATCH --mem=8G
#SBATCH --time=02:00:00
set -euo pipefail

cd -- "${CORE_SOURCE:-${SLURM_SUBMIT_DIR:?Submit from the source root}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python_bin="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
exec "$python_bin" -B -m chess_app.mcts_training.final_core_benchmark "${CORE_REPORT_STAGE:-report}" \
  --root "${CORE_FINAL_ROOT:?Set CORE_FINAL_ROOT to the prepared benchmark}"
