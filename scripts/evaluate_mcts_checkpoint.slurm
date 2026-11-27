#!/usr/bin/env bash
#SBATCH --job-name=chess-ckpt-eval
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/chess-checkpoint-eval-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
selection=()
if [[ -n "${MCTS_DATASET:-}" ]]; then selection+=(--dataset "$MCTS_DATASET"); fi
if [[ -n "${MCTS_EVAL_SPLIT:-}" ]]; then selection+=(--split "$MCTS_EVAL_SPLIT"); fi
exec "$PYTHON_BIN" -B -m chess_app.mcts.full_game evaluate "${selection[@]}" \
  --run "${MCTS_FULL_RUN:?Set MCTS_FULL_RUN to the existing training run}" \
  --checkpoint "${MCTS_EVAL_CHECKPOINT:?Set MCTS_EVAL_CHECKPOINT to a saved checkpoint}" \
  --output "${MCTS_EVAL_OUTPUT:?Set MCTS_EVAL_OUTPUT to a new results directory}" \
  --seed "${MCTS_EVAL_SEED:-2030112001}" \
  --device cuda --threads 2 --seconds 79200 --games-per-challenge 6 \
  --simulations 32 --search-depth 64 --max-plies 400 --game-seconds 300
