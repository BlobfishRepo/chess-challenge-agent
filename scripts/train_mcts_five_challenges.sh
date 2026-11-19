#!/usr/bin/env bash
# Run from the extracted bundle/repository root, in a prepared Python environment.
set -euo pipefail
MCTS_REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$MCTS_REPO_ROOT"
PYTHON_BIN="${PYTHON_BIN:-python}"
PLOT_PYTHON_BIN="${PLOT_PYTHON_BIN:-$PYTHON_BIN}"
if [[ -f experiment-data/tasks.json ]]; then
  TASKS="${TASKS:-experiment-data/tasks.json}"
  PARENT="${PARENT:-bootstrap/parent.pt}"
else
  TASKS="${TASKS:-artifacts/mcts/five-challenges-20261118-v1/data-v4/tasks.json}"
  PARENT="${PARENT:-artifacts/mcts/remote-bootstrap-v1/final.pt}"
fi
if [[ ! -f "$TASKS" || ! -f "$PARENT" ]]; then
  echo "Missing task set or parent checkpoint. Commit/pull the fixed tasks and bootstrap, or set TASKS and PARENT explicitly." >&2
  exit 2
fi
OUTPUT="${1:-artifacts/mcts/five-challenge-remote-$(date -u +%Y%m%dT%H%M%SZ)}"
DEVICE="${MCTS_DEVICE:-cpu}"
INFERENCE_DEVICE="${MCTS_INFERENCE_DEVICE:-$DEVICE}"
SEEDS="${MCTS_SEEDS:-2026111801 2026111802 2026111803}"
if [[ -e "$OUTPUT" ]]; then
  echo "Output must be new: $OUTPUT" >&2
  exit 2
fi
export PYTHONUNBUFFERED=1
# Fail before creating a run if this interpreter/allocation lacks CUDA or plots.
"$PYTHON_BIN" -B -c 'import chess, gymnasium, numpy; from chess_app.mcts.five_challenge import runtime_devices; import json, sys; print("Runtime devices:", json.dumps(runtime_devices(*sys.argv[1:])), flush=True)' "$DEVICE" "$INFERENCE_DEVICE"
"$PLOT_PYTHON_BIN" -B -c 'import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot'
mkdir -p "$OUTPUT"
for seed in $SEEDS; do
  run="$OUTPUT/seed-$seed"
  "$PYTHON_BIN" -B -m chess_app.mcts.five_challenge train \
    --tasks "$TASKS" --parent "$PARENT" --output "$run" --seed "$seed" \
    --epochs "${MCTS_EPOCHS:-24}" --selfplay-iterations "${MCTS_ITERATIONS:-16}" \
    --games-per-iteration "${MCTS_GAMES:-10}" --simulations "${MCTS_SIMULATIONS:-32}" \
    --max-plies 20 --game-seconds "${MCTS_GAME_SECONDS:-30}" \
    --learning-rate 0.0003 --threads "${MCTS_THREADS:-2}" --device "$DEVICE" \
    --inference-device "$INFERENCE_DEVICE"
  "$PLOT_PYTHON_BIN" -B -m chess_app.mcts.five_challenge_report --run "$run" --output "$run/plots/final"
done
"$PLOT_PYTHON_BIN" -B -m chess_app.mcts.five_challenge_report --collection "$OUTPUT" --output "$OUTPUT/combined-results"
echo "Completed runs and figures: $OUTPUT"
