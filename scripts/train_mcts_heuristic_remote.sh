#!/usr/bin/env bash
# Extensive neural-policy training with fixed heuristic position values and figures.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo 'Usage: bash scripts/train_mcts_heuristic_remote.sh SOURCE_RUN NEW_OUTPUT [trainer flags...]' >&2
    exit 2
fi
mcts_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$mcts_root"
mcts_source="${1%/}"
mcts_output="$2"
shift 2
for mcts_file in final.pt positions.json; do
    if [[ ! -f "$mcts_source/$mcts_file" ]]; then
        echo "Missing source run file: $mcts_source/$mcts_file" >&2
        exit 2
    fi
done
if [[ -e "$mcts_output" ]]; then
    echo "Output already exists; choose a new directory: $mcts_output" >&2
    exit 2
fi
export PYTHONDONTWRITEBYTECODE=1
mcts_python="${PYTHON_BIN:-python3}"
mcts_device="${MCTS_DEVICE:-cuda}"
mcts_inference_device="${MCTS_INFERENCE_DEVICE:-cuda}"
if [[ "$mcts_device" == cuda* || "$mcts_inference_device" == cuda* ]]; then
    "$mcts_python" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable in this job"; print("GPU:", torch.cuda.get_device_name(0))'
fi
mcts_challenges=()
for mcts_challenge in standard no_queen no_castling no_captures pawn_captures_only \
    opponent_no_check achieve_capture capture_within_20 pawn_then_knight castle_before_check answer_capture; do
    mcts_challenges+=(--challenge "$mcts_challenge")
done
exec "$mcts_python" -B -m chess_app.mcts train \
    --resume "$mcts_source/final.pt" --suite "$mcts_source/positions.json" \
    --teacher-replay artifacts/mcts/remote-bootstrap-v1/teacher.npz \
    --require-heuristic-values --training-plots \
    --policy-validation artifacts/mcts/remote-bootstrap-v1/teacher.npz \
    --checkpoint-eval-every 20 --checkpoint-eval-games 40 --checkpoint-challenge-games 22 \
    --output "$mcts_output" --device "$mcts_device" --inference-device "$mcts_inference_device" \
    --bootstrap-iterations 0 --curriculum games \
    --iterations 100 --games-per-iteration 22 --simulations 64 --search-depth 64 \
    --epochs 4 --batch-size 128 --learning-rate 0.0001 --replay-size 50000 \
    --threads 2 --seed 2026111602 --max-plies 400 --max-game-seconds 300 \
    "${mcts_challenges[@]}" "$@"
