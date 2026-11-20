#!/usr/bin/env bash
#SBATCH --job-name=chess-ladder
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/chess-ladder-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
exec "$PYTHON_BIN" -B -m chess_app.mcts.ladder run \
  --run "${MCTS_FULL_RUN:-artifacts/mcts/full-games-value-1342078}" \
  --output "${MCTS_LADDER_OUTPUT:-artifacts/mcts/chess-ladder-${SLURM_JOB_ID}}" \
  --stockfish "${MCTS_LADDER_STOCKFISH:-artifacts/mcts/stockfish-ladder-18-linux-v1/stockfish}" \
  --device cuda --threads 2 --games 20 --simulations 32 --search-depth 64 \
  --stockfish-nodes 5000 --max-plies 400 --game-seconds 300 --seconds 21600
