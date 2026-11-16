#!/usr/bin/env bash
#SBATCH -G 1
#SBATCH --mem=8G
#SBATCH --time=6-00:00:00
#SBATCH --signal=B:INT@120
#SBATCH --array=0-2%1
#SBATCH --job-name=mcts-research
#SBATCH --output=mcts-research-%A_%a.log
# Three independently seeded continuations, one GPU job at a time.
set -euo pipefail
export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHON_BIN="$PWD/.venv/bin/python"
mcts_research_seed=$((2026111602 + 100000 * SLURM_ARRAY_TASK_ID))
exec bash scripts/train_mcts_heuristic_remote.sh \
    "${MCTS_SOURCE_RUN:-artifacts/mcts/overnight-all-1284655}" \
    "artifacts/mcts/research-${SLURM_ARRAY_JOB_ID}/seed-${SLURM_ARRAY_TASK_ID}" \
    --seed "$mcts_research_seed"
