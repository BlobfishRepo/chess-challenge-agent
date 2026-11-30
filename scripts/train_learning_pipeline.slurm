#!/usr/bin/env bash
#SBATCH --gpus=1
#SBATCH --cpus-per-task=10
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@900
set -euo pipefail
cd -- "${CORE_PIPELINE_SOURCE:?Missing source snapshot}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
exec "${PIPELINE_PYTHON:-python3}" -B -m chess_app.mcts.learning_pipeline run-stage \
  --pipeline "${CORE_PIPELINE_MANIFEST:?}" --stage "${CORE_PIPELINE_STAGE:?}"
