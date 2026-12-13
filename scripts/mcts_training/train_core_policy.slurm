#!/usr/bin/env bash
#SBATCH --job-name=core-policy
#SBATCH --gpus=1
#SBATCH --mem=32G
#SBATCH --time=3-03:00:00
#SBATCH --signal=B:USR1@900
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd -- "${CORE_SOURCE:-${SLURM_SUBMIT_DIR:?Submit from the source root}}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
PYTHON_BIN="${PYTHON_BIN:-$HOME/chess-five-gpu-env-20261119/bin/python}"
RESEARCH_ROOT="${CORE_RESEARCH_ROOT:-$HOME/chess-challenge-agent/artifacts/mcts}"
POLICY="${CORE_POLICY:-$RESEARCH_ROOT/mcts-research-20261201-v7/results/mate_policy/policy.pt}"
CORPUS="${CORE_TEACHER:-$RESEARCH_ROOT/mcts-research-20261201-v7/results/mate_policy/teacher.npz}"
NNUE="${CORE_NNUE:-$RESEARCH_ROOT/mcts-research-20261201-v5/static-helper/src/stockfish}"
RUN="${CORE_RUN:-$RESEARCH_ROOT/mcts-research-core-policy-${SLURM_JOB_ID}/online-core-policy}"
export CORE_DEVICE="${CORE_DEVICE:-cuda}"
if [[ -n "${CORE_PIPELINE_CONFIG:-}" ]]; then
  "$PYTHON_BIN" -B -m chess_app.mcts_training.pipeline --config "$CORE_PIPELINE_CONFIG" check
fi
"$PYTHON_BIN" -B -c 'import os, torch; use_cuda = os.environ["CORE_DEVICE"] == "cuda"; assert not use_cuda or torch.cuda.is_available(), "CUDA allocation required"; print(torch.__version__, torch.cuda.get_device_name(0) if use_cuda else "CPU")'
arguments=(--policy "$POLICY" --corpus "$CORPUS" --nnue "$NNUE" --output "$RUN"
  --seconds "${CORE_SECONDS:-259200}" --rounds "${CORE_ROUNDS:-100000}" --device "$CORE_DEVICE"
  --workers "${CORE_WORKERS:-8}" --seed "${CORE_SEED:-2361200000}")
if [[ -n "${CORE_TABLEBASE:-}" ]]; then arguments+=(--tablebase "$CORE_TABLEBASE"); fi
if [[ "${CORE_RM_RESIDUAL:-1}" == 1 ]]; then arguments+=(--rm-residual); fi
"$PYTHON_BIN" -B -m chess_app.mcts_training.core_policy_training "${arguments[@]}" &
TRAIN_PID=$!
STOP_REQUESTED=0
# Signal the Python parent, which cooperatively stops its workers and saves final.pt.
trap 'STOP_REQUESTED=1; kill -USR1 "$TRAIN_PID" 2>/dev/null || true' USR1 TERM INT
status=0
while true; do
  wait "$TRAIN_PID" && status=0 || status=$?
  if ! kill -0 "$TRAIN_PID" 2>/dev/null; then break; fi
done
if [[ "$status" == 0 ]]; then
  if [[ "${CORE_EVALUATE:-1}" == 1 && "$STOP_REQUESTED" == 0 ]]; then
    common=(--run "$RUN" --experiment "$RUN" --candidates 'foundation~root' 'stopped~root'
      --opponents parent heuristic --nnue "$NNUE" --parent-nnue "$NNUE" --nnue-scale 400
      --parent-policy-mode root --ordinary-actor-context --symmetric-seeds
      --variant mcts --simulations 256 --move-seconds 0 --reuse-tree --solve-tree --minimax-weight 0.25
      --workers "${CORE_WORKERS:-8}" --game-seconds 900 --max-plies 1536 --seconds 3600)
    if [[ -n "${CORE_TABLEBASE:-}" ]]; then common+=(--tablebase "$CORE_TABLEBASE" --parent-tablebase "$CORE_TABLEBASE"); fi
    if [[ "${CORE_RM_RESIDUAL:-1}" == 1 ]]; then common+=(--rm-residual-directory "$RUN"); fi
    # Measurements only: results cannot block training that has already finished.
    "$PYTHON_BIN" -B -m chess_app.mcts_training.research_matches "${common[@]}" --scope standard --pairs 8 --seed 2371200000 --output "$RUN/screen-standard"
    "$PYTHON_BIN" -B -m chess_app.mcts_training.research_matches "${common[@]}" --scope core --pairs 2 --seed 2381200000 --output "$RUN/screen-core"
  fi
  if compgen -G "$RUN/iteration-*.json" > /dev/null || [[ -f "$RUN/screen-core/summary.json" ]]; then
    "$PYTHON_BIN" -B -m chess_app.mcts_training.research_reporting --root "$RUN" --online --output "$RUN/figures"
  else
    echo "No completed iterations or playing screens to plot; saved run files remain available."
  fi
fi
exit "$status"
