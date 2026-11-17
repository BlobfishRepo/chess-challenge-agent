#!/usr/bin/env bash
# Small development trial only; no full-game strength or scaling claim.
set -euo pipefail
if [[ $# -lt 2 ]]; then
    echo 'Usage: bash scripts/train_mcts_exploration_short.sh CHECKPOINT NEW_OUTPUT [trainer flags...]' >&2
    exit 2
fi
mcts_trial_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$mcts_trial_root"
mcts_trial_checkpoint="$1"
mcts_trial_output="$2"
shift 2
export PYTHONDONTWRITEBYTECODE=1
exec "${PYTHON_BIN:-python3}" -B -m chess_app.mcts train \
    --resume "$mcts_trial_checkpoint" --suite artifacts/mcts/remote-bootstrap-v1/positions.json \
    --teacher-replay artifacts/mcts/remote-bootstrap-v1/teacher.npz \
    --policy-validation artifacts/mcts/remote-bootstrap-v1/teacher.npz \
    --output "$mcts_trial_output" --require-heuristic-values --training-plots \
    --device "${MCTS_DEVICE:-cuda}" --inference-device "${MCTS_INFERENCE_DEVICE:-cuda}" \
    --threads 2 --bootstrap-iterations 0 --curriculum short \
    --iterations 2 --games-per-iteration 8 --simulations 8 --search-depth 16 \
    --rollout-policy policy --rollout-policy heuristic --rollout-policy challenge \
    --rollout-candidates 2 --rollout-depth 2 --rollout-weight 1 \
    --rm-progress-weight 0.15 --novelty-weight 0.03 \
    --epochs 1 --batch-size 128 --learning-rate 0.00003 --replay-size 5000 \
    --max-plies 8 --max-game-seconds 30 --checkpoint-eval-every 0 --seed 2026111701 "$@"
