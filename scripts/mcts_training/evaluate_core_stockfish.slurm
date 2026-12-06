#!/usr/bin/env bash
#SBATCH --job-name=core-stockfish
#SBATCH --array=0-2
#SBATCH --cpus-per-task=12
#SBATCH --mem=16G
#SBATCH --time=3-00:00:00
#SBATCH --signal=B:USR1@300
set -euo pipefail

cd -- "${CORE_SOURCE:-${SLURM_SUBMIT_DIR:?Submit from the source root}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg

modes=(candidate-only both-constrained standard)
mode="${modes[${SLURM_ARRAY_TASK_ID:?Submit as a Slurm array}]}"
research="${CORE_RESEARCH_ROOT:-$HOME/chess-challenge-agent/artifacts/mcts}"
output="${CORE_EVAL_ROOT:-$research/core-stockfish-${SLURM_ARRAY_JOB_ID}}"
python_bin="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
run="${CORE_RUN:-$research/mcts-research-20261201-v29/online-core-rm-policy}"
nnue="${CORE_NNUE:-$research/mcts-research-20261201-v5/static-helper/src/stockfish}"
stockfish="${CORE_STOCKFISH:-$research/stockfish-ladder-18-linux-v1/stockfish}"

"$python_bin" -B -c 'import matplotlib'
exec "$python_bin" -B -m chess_app.mcts_training.core_stockfish_eval \
  --mode "$mode" --output "$output/$mode" --run "$run" --nnue "$nnue" --stockfish "$stockfish" \
  --trained "${CORE_EVAL_TRAINED:-final}" --workers "${SLURM_CPUS_PER_TASK:-12}" \
  --pairs "${CORE_EVAL_PAIRS:-1}" --standard-pairs "${CORE_EVAL_STANDARD_PAIRS:-10}" \
  --seconds "${CORE_EVAL_SECONDS:-250000}"
