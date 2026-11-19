#!/usr/bin/env bash
#SBATCH --job-name=chess-full-games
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
OUTPUT="${MCTS_FULL_RUN:-artifacts/mcts/full-games-${SLURM_JOB_ID}}"
if [[ ! -f "$PARENT" || -e "$OUTPUT" ]]; then
  echo "Missing parent or output already exists: $PARENT / $OUTPUT" >&2
  exit 2
fi
"$PYTHON_BIN" -B -c 'import torch; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot; assert torch.cuda.is_available(); print(torch.__version__, torch.cuda.get_device_name(0))'
exec "$PYTHON_BIN" -B -m chess_app.mcts.full_game train \
  --parent "$PARENT" --output "$OUTPUT" --device cuda --threads 2 \
  --seconds "${MCTS_FULL_SECONDS:-79200}" --iterations -1 --games-per-iteration 2 \
  --simulations 32 --search-depth 64 --max-plies 400 --game-seconds 900 \
  --rollout-policy policy --rollout-policy heuristic --rollout-policy challenge \
  --rollout-depth 4 --rollout-candidates 2 --rollout-weight 0.5 --auxiliary-fraction 0.2 \
  --epochs 2 --batch-size 128 --replay-size 10000 --learning-rate 0.0001 \
  --checkpoint-seconds 3600 --seed 2026111902 --export-plots
