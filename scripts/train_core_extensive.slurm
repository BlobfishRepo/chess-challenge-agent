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
printf 'Slurm CPUs: %s; game workers: %s\n' "${SLURM_CPUS_PER_TASK:-unspecified}" "${CORE_GAME_WORKERS:-8}"
"$PYTHON_BIN" -B -c 'import torch, matplotlib; assert torch.cuda.is_available(), "CUDA allocation/runtime required"; print(torch.__version__, torch.cuda.get_device_name(0))'
if [[ "${CORE_PREFLIGHT:-0}" == 1 ]]; then
  # Use a new temporary root; no pytest cache or checkout-local test outputs.
  TEST_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/core-preflight.XXXXXX")"
  exec "$PYTHON_BIN" -B -m pytest -p no:cacheprovider --basetemp "$TEST_ROOT/tests" \
    tests/test_mcts_extensive.py tests/test_mcts_learning_protocol.py tests/test_mcts_pilot_launcher.py \
    tests/test_mcts_pipeline.py tests/test_mcts_parallel_games.py tests/test_mcts_datasets.py \
    tests/test_mcts_residual_recipe.py tests/test_mcts_foundation.py tests/test_mcts_engine_teacher.py -q -rs
fi
OUTPUT="${CORE_RUN:-artifacts/mcts/${CORE_RUN_PREFIX:-core}-${VARIANT}-${SLURM_JOB_ID}}"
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
settings=(--total-seconds "${CORE_TOTAL_SECONDS:-259200}" --seed "${CORE_SEED:-2026311902}" \
  --simulations "${CORE_SIMULATIONS:-64}" --minimum-policy-visits "${CORE_MINIMUM_VISITS:-32}" \
  --move-seconds "${CORE_MOVE_SECONDS:-5}" --games-per-update "${CORE_GAMES_PER_UPDATE:-16}" \
  --replay-size "${CORE_REPLAY_SIZE:-50000}" --ordinary-fraction "${CORE_ORDINARY_FRACTION:-0.3333333333333333}" \
  --probe-every-seconds "${CORE_PROBE_SECONDS:-14400}" \
  --training-scope "${CORE_SCOPE:-core}" --value-gate-source "${CORE_VALUE_GATE_SOURCE:-calibration}" \
  --value-parameterization "${CORE_VALUE_PARAMETERIZATION:-direct}" \
  --value-replay-sampling "${CORE_VALUE_REPLAY_SAMPLING:-uniform}" \
  --value-games-per-condition "${CORE_VALUE_REPLAY_GAMES:-32}" \
  --max-games "${CORE_MAX_GAMES:-100000}" --epochs "${CORE_EPOCHS:-1}" \
  --updates-per-round "${CORE_UPDATES_PER_ROUND:-32}" \
  --calibration-every-games "${CORE_CALIBRATION_EVERY:-64}" --calibration-games "${CORE_CALIBRATION_GAMES:-8}" \
  --calibration-seconds "${CORE_CALIBRATION_SECONDS:-1800}" \
  --calibration-minimum-games "${CORE_CALIBRATION_MINIMUM_GAMES:-8}" \
  --calibration-attempts "${CORE_CALIBRATION_ATTEMPTS:-2}" \
  --max-games-without-neural-value "${CORE_MAX_CLOSED_GATE_GAMES:-256}" \
  --value-validation-seed "${CORE_VALIDATION_SEED:-2027311902}" \
  --probe-seed "${CORE_PROBE_SEED:-2028311902}" --test-seed "${CORE_TEST_SEED:-2029311902}" \
  --calibration-seed "${CORE_CALIBRATION_SEED:-2066111902}" \
  --value-validation-games "${CORE_VALIDATION_GAMES:-2}" --minimum-dev-games "${CORE_MIN_DEV_GAMES:-12}" \
  --probe-every-games "${CORE_PROBE_EVERY_GAMES:-0}" --ordinary-probe-games "${CORE_ORDINARY_PROBE_GAMES:-8}" \
  --burn-in-games "${CORE_BURN_IN_GAMES:-1000}" --loss-every-games "${CORE_LOSS_EVERY_GAMES:-150}" \
  --loss-patience "${CORE_LOSS_PATIENCE:-3}" --strength-patience "${CORE_STRENGTH_PATIENCE:-5}")
settings+=(--ab-depth "${CORE_AB_DEPTH:-2}" --ab-nodes "${CORE_AB_NODES:-128}" \
  --ab-every "${CORE_AB_EVERY:-8}" --ab-seconds "${CORE_AB_SECONDS:-0.1}")
if [[ "${CORE_AUDIT_OPENINGS:-0}" == 1 ]]; then settings+=(--audit-openings); fi
if [[ "${CORE_SEARCH_DIAGNOSTICS:-0}" == 1 ]]; then settings+=(--search-diagnostics); fi
if [[ "${CORE_REQUIRE_IMPROVEMENT:-0}" == 1 ]]; then settings+=(--require-learning-improvement); fi
if [[ -n "${CORE_CURRICULUM_MANIFEST:-}" ]]; then settings+=(--curriculum-manifest "$CORE_CURRICULUM_MANIFEST"); fi
if [[ -n "${CORE_RESUME:-}" ]]; then
  selection=(--resume "$CORE_RESUME" --variant "$VARIANT")
  settings=() # Resume restores immutable training settings and all stopping counters.
fi
runtime=(--output "$OUTPUT" --device cuda --threads 2 --game-workers "${CORE_GAME_WORKERS:-8}" \
         --seconds "${CORE_SECONDS:-79200}" --export-plots)
if [[ "${CORE_READINESS_ONLY:-0}" == 1 ]]; then runtime+=(--readiness-only); fi
exec "$PYTHON_BIN" -B -m chess_app.mcts.extensive "${selection[@]}" "${settings[@]}" "${runtime[@]}"
