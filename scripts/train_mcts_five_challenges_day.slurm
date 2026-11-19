#!/usr/bin/env bash
# Submit from the repository root. Account/partition are site-specific CLI options.
#SBATCH --job-name=chess-five-day
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@600
#SBATCH --output=logs/chess-five-day-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit with sbatch from the repository root}"
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
TASKS="${MCTS_DAY_TASKS:-artifacts/mcts/five-challenges-day-20261119-v1/data/tasks.json}"
# Predeclared seed 1; never choose a parent using final-test performance.
PARENT="${MCTS_DAY_PARENT:-artifacts/mcts/five-challenge-gpu-20261119T051703Z/seed-2026111801/final.pt}"
OUTPUT="${MCTS_DAY_OUTPUT:-artifacts/mcts/five-challenges-day-${SLURM_JOB_ID}/seed-2026111901}"
if [[ ! -f "$TASKS" || ! -f "$PARENT" ]]; then
  echo "Missing expanded tasks or pilot seed-1 checkpoint: $TASKS / $PARENT" >&2
  exit 2
fi
if [[ -e "$OUTPUT" ]]; then
  echo "Choose a new output directory; leaving existing path untouched: $OUTPUT" >&2
  exit 2
fi
"$PYTHON_BIN" -B -c 'import torch; import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot; assert torch.cuda.is_available(); print("PyTorch:", torch.__version__, "GPU:", torch.cuda.get_device_name(0))'
nvidia-smi
# exec delivers the scheduler's advance USR1 directly to the trainer. No srun
# argument parsing is involved in the Python/pytest flags on this batch path.
exec "$PYTHON_BIN" -B -m chess_app.mcts.five_challenge train \
  --tasks "$TASKS" --parent "$PARENT" --output "$OUTPUT" --seed 2026111901 \
  --device cuda --inference-device cuda --threads 2 \
  --epochs 0 --selfplay-iterations -1 --train-seconds "${MCTS_DAY_SECONDS:-79200}" \
  --games-per-iteration 20 --simulations 128 --search-depth 32 \
  --max-plies 80 --game-seconds 60 --learning-rate 0.0001 \
  --batch-size 128 --replay-size 20000 --training-probe-per-challenge 24 \
  --q-every 10 --checkpoint-every 25 --checkpoint-seconds 3600 \
  --evaluation-simulations 32 --evaluation-max-plies 20 --evaluation-game-seconds 30 \
  --export-plots
