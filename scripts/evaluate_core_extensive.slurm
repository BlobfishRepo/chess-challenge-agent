#!/usr/bin/env bash
#SBATCH --job-name=core-final-eval
#SBATCH --gpus=1
#SBATCH --mem=16G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/core-final-eval-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
RUN="${CORE_EVAL_RUN:?Set CORE_EVAL_RUN to the completed run}"
CHECKPOINT="${CORE_EVAL_CHECKPOINT:-best.pt}"
LABEL="$(basename -- "$CHECKPOINT")"
exec "$PYTHON_BIN" -B -m chess_app.mcts.full_game evaluate \
  --run "$RUN" --checkpoint "$CHECKPOINT" --split test \
  --output "$RUN/test-${LABEL}-${SLURM_JOB_ID}" --seed "${CORE_EVAL_SEED:-2035112801}" \
  --device cuda --threads 2 --seconds "${CORE_EVAL_SECONDS:-79200}" \
  --simulations 4096 --move-seconds .5 --search-depth 64 --max-plies 512 \
  --game-seconds 600 --games-per-challenge "${CORE_EVAL_GAMES:-6}"
