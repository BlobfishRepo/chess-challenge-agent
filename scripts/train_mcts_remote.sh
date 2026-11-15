#!/usr/bin/env bash
# One GPU optimizer, sequential CPU MCTS. Install dependencies before running.
set -euo pipefail

mcts_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$mcts_root"
export PYTHONDONTWRITEBYTECODE=1
mcts_python="${PYTHON_BIN:-python3}"
mcts_device="${MCTS_DEVICE:-cuda}"
mcts_inference_device="${MCTS_INFERENCE_DEVICE:-cpu}"
mcts_output="${1:-artifacts/mcts/remote-$(date -u +%Y%m%dT%H%M%SZ)}"
if [[ $# -gt 0 ]]; then shift; fi
mcts_bootstrap="artifacts/mcts/remote-bootstrap-v1"

if [[ "$mcts_device" == cuda* || "$mcts_inference_device" == cuda* ]]; then
    "$mcts_python" -B -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: install a compatible GPU-enabled PyTorch build and verify the NVIDIA driver"; print("GPU:", torch.cuda.get_device_name(0))'
fi

# Additional CLI arguments override scalar defaults, e.g. --iterations 1.
exec "$mcts_python" -B -m chess_app.mcts train \
    --resume "$mcts_bootstrap/final.pt" \
    --suite "$mcts_bootstrap/positions.json" \
    --teacher-replay "$mcts_bootstrap/teacher.npz" \
    --output "$mcts_output" \
    --device "$mcts_device" --inference-device "$mcts_inference_device" \
    --bootstrap-iterations 0 --curriculum games \
    --iterations 10 --games-per-iteration 32 --simulations 64 \
    --epochs 4 --batch-size 128 --threads 2 --seed 20261121 \
    --max-plies 400 --max-game-seconds 180 \
    --challenge standard --challenge no_queen \
    --challenge capture_within_20 --challenge pawn_then_knight \
    "$@"
