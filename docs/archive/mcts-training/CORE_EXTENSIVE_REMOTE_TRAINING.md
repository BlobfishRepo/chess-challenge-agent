> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Extensive Core self-play RL on Rutgers

Use `chess_app.mcts.extensive` for the new matched neural-MCTS and neural-MCTS
with alpha-beta assistance experiments. The older full-game experiment and its
outputs remain available. This guide does not submit jobs automatically.

New runs use `core-extensive-v3`. **Start with the bounded ordinary-chess and
small-Core pilots in [LEARNING_PILOTS.md](LEARNING_PILOTS.md)** before launching
another extensive pair. V3 calibrates learned search values on fresh current-policy
training-condition games while retaining separate fixed validation checks.
[CORE_EVALUATION_RECOVERY.md](CORE_EVALUATION_RECOVERY.md) describes the earlier
v2 coverage recovery; it is historical guidance, not the recommended retraining path.

## Protocol

Both arms start from the same tracked bootstrap checkpoint, seed, fresh AdamW
optimizer and Core release. The hybrid uses the full authoritative `ChessGame`
controller for every alpha-beta child, preserving complete repetition and
reward-machine history. It does not use the older five-rule-only fast backend.
Alpha-beta estimates softly blend into selected MCTS leaves; estimates never
become terminal proofs or hard-pruning rules. Each iterative-deepening pass
must complete before its estimate is used. Timed-out passes retain the previous
completed estimate, or the original neural/heuristic value.

| Setting | Default |
| --- | --- |
| Dataset | Core: 50 train / 10 validation / 10 test |
| Collection | 8 persistent spawned workers, 16 games per update |
| Ordinary chess | 1/3 of training games; remaining challenge/color pairs cycle evenly |
| Training search | 64 requested simulations, soft 5-second move ceiling, depth cap 64 |
| Policy eligibility | At least 32 actual root visits; excluded roots are counted |
| Hybrid assistance | Depth 1 then 2, 128 nodes total per call, 0.1 seconds per call, every eighth expansion, 50% leaf estimate blend |
| Optimization | AdamW 1e-4, batch 128, 1 replay epoch, at most 32 steps/round |
| Policy replay | Latest 50,000 eligible positions |
| Value replay | Uniform condition/game/position; 32 games per condition, up to 32 positions/game |
| Learning objective | Search-policy cross entropy + completed-game outcome MSE; no auxiliary teacher loss |
| Stage budget | 22 hours, including development checks; 24-hour Slurm allocation |
| Total budget | 72 cumulative active hours across resumed stages |
| Checkpoints | Hourly, at new best development performance, on stopping, and on graceful stage exit |

Self-play visits teach the policy. Actual wins, draws and losses teach value from
each recorded side-to-move perspective. Cutoffs have **no outcome label**; their
policy targets remain eligible only when search visits meet the minimum.
`summary.json` sets `rl_verified` only when outcome-value updates occurred and
both policy and value head weights changed. This is search-based self-play RL,
not PPO or TD Q-learning. The warm start remains supervised prior knowledge.
The learned value search share starts at zero and uses the existing conservative
on-policy calibration gate, capped at 25%. A closed gate does not disable value
training. After 256 training games with the gate continuously closed, a new run
stops with `learned_value_gate_persistently_closed` instead of continuing blindly.

All games in an update round use one frozen network and search-blend setting.
Only the parent process modifies replay, optimizes, and writes evidence. Each
worker has one PyTorch CPU thread and an inference copy on the GPU; GPU requests
are not batched across games. CPU and CUDA-context capacity affect throughput.
Rutgers rejects explicit CPU-count requests, so these launchers bound processes
without adding a CPU-count request. Run the GPU preflight before a long job.

Workers communicate through pipes, including cooperative stop requests. They
use fresh spawned Python processes for CUDA safety, without multiprocessing
queues, events or named semaphores. This avoids worker startup failures in
`SemLock._rebuild` when named semaphore resources disappear on a compute node.

## Development and stopping

Before optimization, parallel frozen-parent games on validation challenges plus
ordinary chess build a fixed value/loss cohort. The two arms use the same pure
MCTS reference settings and seeds. Completed unique trajectories provide labels;
cutoffs provide none. These labels never enter either replay. Matching training
trajectories are excluded. Opening prefixes naturally overlap; this is not
board-disjoint or independent-from-all-history evaluation.

Every 150 training attempts, measure fixed-reference policy KL and raw neural
value MSE, with equal condition weighting. Adequate coverage requires both colors
in every validation condition and at least 12 completed development games.
Initial collection retries missing game slots up to four times with reserved
distinct seeds, a three-hour collection budget, 1,800 seconds per game and a
separate 1,024-ply development cap. Initial coverage and at least four decisive
games are mandatory before training. Failure saves diagnostics and exits before
any optimizer update; it does not freeze an unusable cohort and continue.
After a 1,000-attempt burn-in, three checks more than 20% above the best combined
fixed loss halve the learning rate once. Three further consecutive bad checks
stop the run. A recovery resets the consecutive bad-check counter. Changing
self-play training loss is never itself a stopping trigger.

Playing checks run initially and about every four cumulative active hours.
Each validation challenge has two color-balanced games against each of two
frozen references: initial-policy pure MCTS and heuristic pure MCTS. Ordinary
chess gets eight games per reference. Core therefore plans 56 games per check.
Both players have a 0.5-second soft move ceiling and 4,096-simulation safety cap.
Color pairs run in the same persistent workers used for collection. Checks have
a two-hour budget, 900 seconds/game and the 1,024-ply development cap. They still
may be incomplete; an inadequate initial check prevents training. Two consecutive
inadequate later probes stop with a coverage-health reason, distinct from a
strength plateau. Per-cell cutoff reasons and live pair counts are saved.

Adequate playing coverage requires every cell to finish its planned attempts,
with no more than 20% cutoffs per cell and no candidate errors. Scores count
cutoffs as zero for a conservative lower score. Ordinary and challenge macro
scores are weighted equally. A new best must improve combined score by more
than five percentage points without ordinary score regressing by more than five
points. After burn-in, five adequately covered checks without such improvement
stop training. Inadequate checks never consume patience or select a new best.
These are engineering stopping rules on small adaptive development samples,
not significance tests, Elo measurements or proof of inability to become strong.

Health guards also stop for 512 consecutive games without usable completed-game
value targets, 128 without sufficient-visit policy targets, or (hybrid) 128
without a completed alpha-beta pass. Nonfinite loss/gradients raise an error;
the last committed checkpoint is preserved. Free disk below 5 GiB stops new
rounds. Check disk usage: replay-bearing resume files can be large.

`final.pt` always preserves the latest endpoint. `best.pt` preserves the selected
playing-development checkpoint. Until a trained checkpoint passes an adequately
covered improvement check, best remains the initial checkpoint (`best_iteration=0`).
Do not interpret that fallback as a trained best model. Keep Core test challenges
reserved until training/checkpoint selection is finished.

## Update the remote checkout

On the server, from a clean checkout with no running job importing its code:

```bash
cd ~/chess-challenge-agent
git fetch origin
git switch mcts-remote-training
git pull --ff-only origin mcts-remote-training
export PYTHON_BIN="$HOME/chess-five-gpu-env-20261119/bin/python"
mkdir -p logs
```

If older jobs still use this checkout, use a separate clone or worktree rather
than changing their imported code. Keep existing environments and artifacts.
The tracked bootstrap includes the starting weights; old local hybrid packages
and checkpoints are not required. The existing environment must contain the MCTS
requirements and matplotlib (`chess_app/mcts/requirements-plots.txt`). The
launcher checks imports and CUDA on the allocated compute node.

## GPU preflight

```bash
CORE_PREFLIGHT=1 sbatch --account=root --partition=unlimited \
  --job-name=core-preflight --time=00:30:00 scripts/train_core_extensive.slurm
```

Read `logs/core-preflight-JOB_ID.log`. The tests check Core compatibility, actual
policy/value updates, exact CPU continuation, stopping rules, and **eight-worker
CUDA training and plot exports for both arms**. CUDA tests must pass on the GPU
node; a CUDA skip is not a successful GPU preflight. Test runs use temporary
synthetic protocols, not a substantive Core training run.

If a job fails, check its initial traceback and scheduler state rather than
interpreting trailing resource-cleanup warnings as the cause:

```bash
head -n 120 logs/core-mcts-JOB_ID.log
```

```bash
sacct -j JOB_ID --format=JobID,JobName,State,ExitCode
```

The parallel tests include an eight-worker run with named semaphore creation
disabled, cooperative stopping, and abrupt worker-exit cleanup. A successful
short preflight cannot rule out every full-run or compute-node failure. After
updating the worker implementation, rerun preflight before submitting a fresh
pair. Preserve failed run directories and logs. A worker-startup failure during
the initial frozen development cohort occurs before any optimizer updates and
before the first `resume.pt`; start a new run. Source hashes intentionally reject
resuming checkpoints generated by a different implementation.

## Launch the two arms

After preflight passes:

```bash
unset CORE_RESUME CORE_RUN
bash scripts/submit_core_pair.sh --account=root --partition=unlimited
```

Alternatively, submit a new preflight and make both training jobs wait for its
successful completion. Run these commands in the same shell:

```bash
preflight_job=$(CORE_PREFLIGHT=1 sbatch --parsable --account=root --partition=unlimited --job-name=core-preflight --time=00:30:00 scripts/train_core_extensive.slurm)
unset CORE_PREFLIGHT CORE_RESUME CORE_RUN
bash scripts/submit_core_pair.sh --account=root --partition=unlimited --dependency="afterok:${preflight_job%%;*}"
```

The command prints two job IDs, run directories and log paths. Each job requests
one GPU and 24 GiB host memory. Jobs may queue separately. Defaults are eight
workers and sixteen games per update for both arms. To change a fresh experiment:

```bash
export CORE_GAME_WORKERS=8 CORE_GAMES_PER_UPDATE=16
export CORE_SIMULATIONS=64 CORE_MINIMUM_VISITS=32 CORE_MOVE_SECONDS=5
export CORE_SECONDS=79200 CORE_TOTAL_SECONDS=259200
export CORE_SEED=2026311902
```

Use the same settings for a matched pair. A later independent seed should start
both arms fresh with the same new `CORE_SEED`, not resume another seed's state.
The seed-range checks reject overlap with development or final evaluation.

## Resume across allocations

For the MCTS arm, replace the previous run and use a fresh job output:

```bash
export CORE_VARIANT=mcts
export CORE_RESUME="$HOME/chess-challenge-agent/artifacts/mcts/core-mcts-OLD_JOB_ID/resume.pt"
unset CORE_RUN
sbatch --account=root --partition=unlimited --job-name=core-mcts \
  scripts/train_core_extensive.slurm
```

Repeat separately with `CORE_VARIANT=hybrid` and that arm's resume path.
Resume restores model and value-search blend, AdamW moments/learning rate,
policy/value replay, the frozen cohort, Python/Torch RNG state, attempt/round
counters, development records, stopping patience, and cumulative elapsed time.
Each stage uses a new directory; previous checkpoints/logs remain intact.
Compact historical round summaries are copied for continuous plots; old raw
experience and PGNs remain in earlier stage directories, linked by `resumed_from`.
Immutable training settings and normalized source/dataset hashes must match.
Do not update code mid-experiment. Worker count/device and stage length can be
changed explicitly. Learning rate, replay size, search settings and seed cannot
silently change on resume. A state already stopped by development criteria is
rejected rather than resetting patience. Best-checkpoint state is also saved as
`best-resume.pt`; it is not interchangeable with the model-only `best.pt`.

The 72-hour cumulative limit is preserved across stages; downtime in the queue
does not consume it. Three full 22-hour stages leave up to six hours for the last
stage. Evaluation after training has a separate job budget. Duration does not
guarantee a particular number of games or playing strength.
The limits are soft: checkpoint writing and final figure exports add overhead.
CPU continuation is tested for identical parameters/RNG state. CUDA RNG state
is restored, but different devices or nondeterministic GPU kernels can change
floating-point results; cross-device continuation is not a bitwise guarantee.

## Watch training live

Follow either log:

```bash
tail -F logs/core-mcts-JOB_ID.log
```

In a separate remote login terminal, serve the dashboard from that run:

```bash
cd ~/chess-challenge-agent
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.extensive_reporting \
  --run artifacts/mcts/core-mcts-JOB_ID --serve --port 8770
```

On the local PC:

```powershell
ssh -N -L 8770:127.0.0.1:8770 jb2154@ilab4.cs.rutgers.edu
```

Open http://localhost:8770. For the hybrid, use port 8771 in both commands and
its run directory. The dashboard binds only to loopback, reads reports without
modifying them, and refreshes every 15 seconds. It shows the current phase,
training losses, fixed development losses, adequately covered playing scores,
head-weight changes, RL target counts, learning rate, best round, and stopping
decisions. Initial development collection can delay the first optimizer point.
Closing the dashboard or SSH tunnel does not stop Slurm training.

Graceful manual stop saves the current round and resume state:

```bash
scancel --signal=USR1 --batch JOB_ID
```

Limits are cooperative between complete searches/simulations; scheduler hard
kills cannot save unfinished rounds. Resume the last committed `resume.pt`.

## Evidence and figure exports

Every run saves `configuration.json`, live `progress.json`, global numbered round
JSON, stage-local `experience.jsonl` and `games.pgn`, value-development evidence,
per-probe JSONL/PGN/results, hourly model checkpoints, `resume.pt`, selected
`best-resume.pt`, `initial.pt`, `best.pt`, `final.pt`, and `summary.json`.
Raw search traces contain visit counts, Q diagnostics and reward diagnostics;
alpha-beta calls/nodes/completed passes and low-visit policy exclusions are
retained for auditing. Earlier stage raw files remain part of the evidence.

At stage end the launcher exports `plots/final/`: HTML, SVG, PNG, PDF, round and
development CSVs, a complete metrics/protocol JSON snapshot and the existing
full-game diagnostics (including value calibration when labels exist). The
live dashboard requires no plotting packages. Offline HTML/SVG/CSV export also
works without matplotlib; PNG/PDF exports require it. Missing measurements are
shown as missing, not as zero or proof of strength.

To export again, choose a new directory:

```bash
"$PYTHON_BIN" -B -m chess_app.mcts.extensive_reporting \
  --run artifacts/mcts/core-mcts-JOB_ID --output artifacts/mcts/core-mcts-JOB_ID/plots/review-01
```

Copy a completed stage locally for viewing or later analysis:

```powershell
scp -r jb2154@ilab4.cs.rutgers.edu:~/chess-challenge-agent/artifacts/mcts/core-mcts-JOB_ID artifacts/mcts/
```

## Final held-out evaluation

After training and development selection finish, freeze both arms' best and final
models. Submit a separate job for each checkpoint you intend to assess, declaring
that set before reading test results. Example for the MCTS best checkpoint:

```bash
export CORE_EVAL_RUN=artifacts/mcts/core-mcts-JOB_ID
export CORE_EVAL_CHECKPOINT=best.pt
sbatch --account=root --partition=unlimited scripts/evaluate_core_extensive.slurm
```

Repeat for `final.pt` and for the hybrid's selected run. Equal seed schedules
across these declared candidates help matched comparisons. The evaluator saves
new result directories, never replaces training weights, and compares initial
and candidate policy-only/MCTS configurations plus a heuristic-value ablation.
The opponent is always pure heuristic MCTS, including when the candidate is
hybrid. Both searches use a 0.5-second soft ceiling and 4,096-visit safety cap.
Core test challenges plus ordinary chess are evaluated. Six attempts per cell
are a preliminary screen; inspect coverage and uncertainty before drawing
strength conclusions. Saved non-final checkpoints retain the legacy evaluator's
conservative "exploratory saved-checkpoint comparison" label.

Use the separate ordinary-chess ladder in `docs/FULL_GAME_CHALLENGE_TRAINING.md`
for Stockfish calibration. Stockfish is not automatically installed, included
in training rewards, or used to select these checkpoints. Keep its executable,
node/skill settings and opening suite fixed when comparing arms. No score in
this workflow alone establishes a human Elo or guarantees strong chess.
