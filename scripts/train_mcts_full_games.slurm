#!/usr/bin/env bash
#SBATCH --job-name=chess-policy-value
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/chess-full-games-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
PARENT="${MCTS_FULL_PARENT:-artifacts/mcts/five-challenge-gpu-20261119T051703Z/seed-2026111801/final.pt}"
OUTPUT="${MCTS_FULL_RUN:-artifacts/mcts/full-games-value-${SLURM_JOB_ID}}"
GAME_WORKERS="${MCTS_GAME_WORKERS:-8}"
GAMES_PER_UPDATE="${MCTS_GAMES_PER_UPDATE:-$GAME_WORKERS}"
if [[ ! -f "$PARENT" || -e "$OUTPUT" ]]; then
  echo "Missing parent or output already exists: $PARENT / $OUTPUT" >&2
  exit 2
fi
"$PYTHON_BIN" -B -c 'import torch; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
selection=(--manifest artifacts/mcts/full-games-value-20261119-v1/challenges.json)
if [[ -n "${MCTS_DATASET:-}" ]]; then
  selection=(--dataset "$MCTS_DATASET")
fi
exec "$PYTHON_BIN" -B -m chess_app.mcts.full_game train \
  --parent "$PARENT" --output "$OUTPUT" --device cuda --threads 2 \
  --learn-value "${selection[@]}" \
  --value-loss-weight 1 --value-blend-cap 0.25 \
  --value-validation-games 4 --value-validation-seconds 3600 --value-validation-game-seconds 120 \
  --value-min-train-games 24 --value-min-dev-games 12 \
  --seconds "${MCTS_FULL_SECONDS:-79200}" --iterations -1 \
  --game-workers "$GAME_WORKERS" --games-per-iteration "$GAMES_PER_UPDATE" \
  --simulations 32 --search-depth 64 --max-plies 400 --game-seconds 900 \
  --no-rollouts --novelty-weight 0 --auxiliary-fraction 0.2 \
  --epochs 2 --batch-size 128 --replay-size 10000 --learning-rate 0.0001 \
  --checkpoint-seconds 3600 --seed 2026111903 --export-plots
