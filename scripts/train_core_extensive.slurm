#!/usr/bin/env bash
#SBATCH --job-name=core-rl
#SBATCH --gpus=1
#SBATCH --mem=24G
#SBATCH --time=1-00:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd -- "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
VARIANT="${CORE_VARIANT:-mcts}"
case "$VARIANT" in mcts|hybrid) ;; *) echo 'CORE_VARIANT must be mcts or hybrid' >&2; exit 2;; esac
"$PYTHON_BIN" -B -c 'import torch, matplotlib; assert torch.cuda.is_available(), "CUDA allocation/runtime required"; print(torch.__version__, torch.cuda.get_device_name(0))'
if [[ "${CORE_PREFLIGHT:-0}" == 1 ]]; then
  # Use a new temporary root; no pytest cache or checkout-local test outputs.
  TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/core-preflight.XXXXXX")"
  exec "$PYTHON_BIN" -B -m pytest -p no:cacheprovider --basetemp "$TEST_ROOT/tests" \
    tests/test_mcts_extensive.py tests/test_mcts_parallel_games.py tests/test_mcts_datasets.py -q -rs
fi
OUTPUT="${CORE_RUN:-artifacts/mcts/core-${VARIANT}-${SLURM_JOB_ID}}"
if [[ -e "$OUTPUT" ]]; then echo "Output must be new: $OUTPUT" >&2; exit 2; fi
if [[ -n "${CORE_WARM_START:-}" && -n "${CORE_RESUME:-}" ]]; then
  echo 'CORE_WARM_START and CORE_RESUME are mutually exclusive.' >&2; exit 2
fi
selection=(--dataset Core --variant "$VARIANT")
if [[ -n "${CORE_WARM_START:-}" ]]; then
  selection+=(--warm-start "$CORE_WARM_START")
else
  selection+=(--parent "${CORE_PARENT:-artifacts/mcts/remote-bootstrap-v1/final.pt}")
fi
settings=(--total-seconds "${CORE_TOTAL_SECONDS:-259200}" --seed "${CORE_SEED:-2026211902}" \
  --simulations "${CORE_SIMULATIONS:-64}" --minimum-policy-visits "${CORE_MINIMUM_VISITS:-32}" \
  --move-seconds "${CORE_MOVE_SECONDS:-5}" --games-per-update "${CORE_GAMES_PER_UPDATE:-16}" \
  --replay-size "${CORE_REPLAY_SIZE:-50000}" --ordinary-fraction "${CORE_ORDINARY_FRACTION:-0.3333333333333333}" \
  --probe-every-seconds "${CORE_PROBE_SECONDS:-14400}")
if [[ -n "${CORE_RESUME:-}" ]]; then
  selection=(--resume "$CORE_RESUME" --variant "$VARIANT")
  settings=() # Resume restores immutable training settings and all stopping counters.
fi
runtime=(--output "$OUTPUT" --device cuda --threads 2 --game-workers "${CORE_GAME_WORKERS:-8}" \
         --seconds "${CORE_SECONDS:-79200}" --export-plots)
if [[ "${CORE_READINESS_ONLY:-0}" == 1 ]]; then runtime+=(--readiness-only); fi
exec "$PYTHON_BIN" -B -m chess_app.mcts.extensive "${selection[@]}" "${settings[@]}" "${runtime[@]}"
