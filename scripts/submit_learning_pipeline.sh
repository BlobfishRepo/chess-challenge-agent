#!/usr/bin/env bash
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
export PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
export PIPELINE_PYTHON="${PIPELINE_PYTHON:-$PYTHON_BIN}"
exec "$PIPELINE_PYTHON" -B -m chess_app.mcts.learning_pipeline submit "$@"
