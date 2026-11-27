#!/usr/bin/env bash
# Submit from the repository root after creating logs/.
#SBATCH --job-name=chess-five-gpu
#SBATCH --gpus=1
#SBATCH --mem=8G
#SBATCH --time=12:00:00
#SBATCH --output=logs/chess-five-gpu-%j.log
set -euo pipefail
# Rutgers' submission wrapper rejects explicit CPU-count requests.
cd -- "${SLURM_SUBMIT_DIR:?Submit this script with sbatch from the repository root}"
export PYTHON_BIN="${PYTHON_BIN:-/common/system/venv/python311/bin/python}"
export MCTS_DEVICE=cuda
export MCTS_INFERENCE_DEVICE="${MCTS_INFERENCE_DEVICE:-cuda}"
export PYTHONUNBUFFERED=1
echo "Job $SLURM_JOB_ID on $(hostname); Python: $PYTHON_BIN"
nvidia-smi
bash scripts/train_mcts_five_challenges.sh "${MCTS_OUTPUT:-artifacts/mcts/five-challenge-gpu-${SLURM_JOB_ID}}"
