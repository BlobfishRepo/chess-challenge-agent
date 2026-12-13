#!/usr/bin/env bash
#SBATCH --job-name=core-tactical-teacher
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --signal=B:USR1@300
set -euo pipefail

cd -- "${CORE_SOURCE:-${SLURM_SUBMIT_DIR:?Submit from the source root}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
research="${CORE_RESEARCH_ROOT:-$HOME/chess-challenge-agent/artifacts/mcts}"
python_bin="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
initial="${CORE_POLICY:-$research/mcts-research-20261201-v29/online-core-rm-policy/initial.pt}"
corpus="${CORE_TEACHER:-$research/mcts-research-20261201-v7/results/mate_policy/teacher.npz}"
nnue="${CORE_NNUE:-$research/mcts-research-20261201-v5/static-helper/src/stockfish}"
run="${CORE_RUN:?Set CORE_RUN to a fresh training output path}"

case "${CORE_TRAIN_MODE:-fixed-teacher}" in
  fixed-teacher)
    objective=(--frozen-search-policy --policy-outcome-weight 0)
    ;;
  rl)
    objective=(--neural-exploration 0.1 --policy-outcome-weight 0.5 --actor-clip 0.2 --require-policy-outcome-rl)
    ;;
  *) echo 'CORE_TRAIN_MODE must be fixed-teacher or rl.' >&2; exit 2 ;;
esac

"$python_bin" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA allocation required"'
exec "$python_bin" -B -m chess_app.mcts_training.frozen_rl \
  --policy "$initial" --corpus "$corpus" --nnue "$nnue" --output "$run" --device cuda \
  --scope core --variant hybrid --policy-mode root --trainable policy \
  --outcome-weight 0 --teacher-weight 1 --anchor-weight 1 "${objective[@]}" \
  --max-teacher-regression 0.05 --patience 2 --learning-rate 0.00002 \
  --seconds 42300 --rounds 10000 --workers 8 --games-per-round 8 --updates-per-round 32 \
  --batch-size 128 --replay-games 512 --seed 2461207000 --simulations 256 \
  --reuse-tree --solve-tree --minimax-weight 0.25 --game-seconds 600 --max-plies 768 \
  --ab-mode full --ab-depth 2 --ab-nodes 512 --ab-every 32 --ab-seconds 0.2 --ab-weight 0.5 \
  --checkpoint-every 10 --save-latest
