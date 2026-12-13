> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Verify learning before another extensive Core run

To run the pilots and full-Core stages automatically in order, use the
[gated pipeline launcher](LEARNING_PIPELINE.md). It advances only after both
variants qualify and provides one dashboard for the complete sequence.

Use protocol `core-extensive-v4` for new experiments. Run the MCTS and hybrid
pilots first. Neither a lower replay loss nor changed weights demonstrates
stronger play. This procedure submits bounded jobs, with no automatic promotion
to a larger curriculum and no guarantee that the pilot will succeed.

## Why learned-value search stayed at zero

In `core-mcts-1484606`, the value gate rejected both missing completed validation
color coverage and regressions on CH001069/CH001072. The raw value head still
received outcome supervision, and the neural policy still supplied priors.
The displayed percentage is the **value blend coefficient**, not the percentage
of searches using the network. At zero, leaf values use the heuristic evaluator.
Training MSE near 0.03 did not transfer to the frozen validation cohort (about
0.48 MSE). Forcing a positive weight would conceal that failure.

V4 retains separate calibration and fixed development checks:

- **Can the current value head predict its current policy's outcomes?** Every
  64 training games, collect fresh frozen-current-policy games on training
  conditions, both colors, with separate seeds. These calibration trajectories
  never enter policy or value replay. Reject exact trajectories previously used
  for optimization and exclude accepted calibration trajectories from future
  training. The gate still requires completed coverage, four decisive outcomes,
  24 completed training games, lower learned-value MSE than both heuristic and zero by
  0.01, no condition regression beyond 0.05, and an improving proposed blend.
  Passing increases weight by 0.05, capped at 0.25; failing resets it to zero.
  An interrupted calibration does not change the last valid weight.
- **Does learning generalize and improve play?** A separate frozen initial-policy
  validation cohort supplies fixed loss monitoring. Color-paired games against
  initial-policy MCTS and heuristic MCTS guide checkpoint selection and strength
  stopping. Validation loss no longer sets the search coefficient. Inadequate
  initial coverage prevents optimization; repeated later coverage failures stop.

Calibration is adaptive training-distribution feedback, not an independent test.
Trajectories and seeds are separated; opening positions naturally overlap.
Held-out Core test rules are never played by the curriculum opening audit.

## Pilot recipe for both variants

| Setting | Pilot |
| --- | --- |
| First scope | Ordinary chess only, full starting board |
| Second scope | `core-small`: CH001038, CH001047, CH001062 plus ordinary chess; development CH001073/CH001074 plus ordinary chess |
| Collection | Eight spawned pipe workers; eight games per frozen network update; no explicit Slurm CPU count on this cluster |
| Training search | 128 requested simulations, 2-second soft move limit; at least 32 completed visits for policy targets |
| Hybrid | Same MCTS plus depth-2 alpha-beta, 64 nodes/call, 0.025 seconds/call, every sixteenth expansion; history-aware game controller |
| Optimization | AdamW 1e-4; batch 128; one replay epoch, capped at 16 optimizer steps per round |
| Value prediction | `tanh(atanh(clamp(heuristic)) + neural_correction)`; supervised by actual terminal outcomes |
| Replay | 50,000 policy positions; latest 128 completed games per condition; uniform condition/game, then 50% uniform game positions and 50% final 32 plies |
| Initial fixed cohort | Sixteen requested unique completed games per development condition, both colors; minimum eight overall and four decisive |
| Value calibration | Request sixteen games per condition every 64 attempts; require twelve per condition and both colors; four tries/slot; 30-minute slice |
| Playing checks | Initially and every 64 training attempts or four hours; sixteen ordinary games per reference; two games per Core development rule/reference |
| Budget | At most 256 training attempts or four active hours; six-hour Slurm allocation |
| Stop guards | Closed value gate for 192 training games; no valid policy/value targets; no completed hybrid tactics; inadequate coverage; fixed-loss regression; playing plateau |

Calibration and development games are additional to the 256 training attempts
and never supply optimizer labels. Training loss uses changing self-play targets.
Fixed development loss, not replay loss, triggers the regression guard: after
64 attempts, two checks more than 20% above the best fixed loss halve learning
rate; another two consecutive bad checks stop. Three adequate checks without
more than five percentage points of playing improvement stop the pilot.

### Why this recipe changed after the November 30 pilot

The direct-value MCTS pilot completed 184 games, 448 optimizer updates and 57,316
sampled value observations, yet fresh calibration error stayed near the zero
predictor and above the heuristic. These observations are repeated replay draws,
not 57,316 independent outcomes. That does not prove a single root cause.

The new prediction formula starts at the heuristic when the correction is zero,
instead of requiring the network to reconstruct basic evaluation from a zero
prediction. Its gate compares the **complete learned residual evaluator** with
the heuristic and zero baselines. An unchanged heuristic earns no gate credit:
the 0.01 improvement margin, proposed-blend check and repeated playing improvement
requirements remain. This is still RL: value targets are real completed-game
outcomes; policy targets are self-play search visits. No teacher or cutoff labels
are added. Value replay emphasizes later positions without changing uniformly
sampled calibration/fixed-development measurements.

The runtime and replay changes are a new experiment, not demonstrated strength
improvements. Each new pilot starts fresh; old direct-value checkpoint predictions
keep their original formula. The checkpoint stores the formula, and worker
snapshots and exact resume preserve it. The dashboard and exports now record
prediction magnitude/dispersion, near-zero fraction, target counts, and value-head
gradient magnitude so weak predictions are visible before another long run.

To stop the earlier hybrid job gracefully, request the trainer's handled signal:

```bash
scancel --signal=USR1 --batch 1497784
squeue -j 1497784
```

The job may remain running while in-flight work drains and final checkpoints and
plots are saved. Verify its log/status before treating shutdown as complete.
Use a fresh pipeline for the changed formula; do not resume that old experiment.

The launcher enables a bounded adversarial opening audit on the selected train
and validation rules. Proven immediate forced-loss conditions are quarantined
only in the derived schedule saved in `configuration.json`; canonical registry
files remain unchanged. CH000189 is one such condition: White loses within two
plies against an adversarial response regardless of its opening, and Black can
lose on the opponent's first ply. Passing this shallow audit does not establish
general solvability or exclude later unavoidable failures.

## Submit from the remote repository

Finish the current evaluation before updating a checkout its job imports. Hold
an older queued hybrid job if it would still use the earlier recipe. Preserve
the earlier models, logs, PGNs and evaluation results. With no active job using
this checkout:

```bash
cd ~/chess-challenge-agent
git pull --ff-only origin mcts-remote-training
unset CORE_PREFLIGHT CORE_RESUME CORE_RUN CORE_READINESS_ONLY CORE_WARM_START CORE_SCOPE
bash scripts/submit_learning_pilot.sh --account=root --partition=unlimited
```

This submits a CUDA preflight and two dependent pilot jobs. Each prints its
actual job ID, log and run path. Both start from the same tracked bootstrap,
seed and fresh optimizer. The scheduler may run them sequentially because of
the account node limit. Do not substitute the literal text `JOB_ID` in logs;
use the ID printed by the helper. Failed preflight leaves pilots waiting on
their failed dependency; inspect the preflight log before resubmitting.

The preflight includes real eight-worker CUDA collection, RL optimization,
parallel development probes for both variants, calibration isolation and figure
exports. Local CPU checks cannot replace this GPU check.

V4 intentionally cannot resume an older run across changed code hashes. Default
pilots use the original bootstrap. To study the old endpoint as a separate
experiment, explicitly set `CORE_WARM_START=/absolute/path/to/final.pt` before
submission; this loads weights only, resets blend to zero and starts fresh
optimizer/replay/calibration/monitor state. It does not validate those weights
or preserve old stopping history. A warm start must explicitly preserve its value
parameterization; the new residual recipe must not reinterpret direct-value
weights. A normal v4 `CORE_RESUME` requires identical
code and immutable settings; each continuation writes a new output directory.

## Watch the run and save evidence

Use the printed ID and path, for example:

```bash
tail -F logs/pilot-mcts-JOB_ID.log
```

In a separate remote terminal, replace `JOB_ID`:

```bash
cd ~/chess-challenge-agent
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.extensive_reporting \
  --run artifacts/mcts/learning-standard-mcts-JOB_ID --serve --port 8770
```

On your PC, tunnel to **the same login host that serves the dashboard** (use
your working Rutgers SSH hostname):

```powershell
ssh -N -L 8770:127.0.0.1:8770 jb2154@YOUR_LOGIN_HOST
```

Open http://localhost:8770. Use port 8771 and the hybrid run path for the other
arm. Run the module from the repository root so Python can import `chess_app`.
Initial coverage checks run before the first training graph point.

The dashboard shows calibration reasons/MSE, blend weight, actual learned-value
self-play game count, completed simulations per decision, fixed development
loss and playing scores. `search-diagnostics-*.json` compares initial, candidate
and heuristic search at 64 fixed simulations and a 0.5-second move limit on two
standard positions. Evaluation/probe records measure candidate and opponent
simulation counts separately: equal time does not imply equal search work.
Search deadlines are soft, checked between simulations.

Every round saves JSON; `experience.jsonl` preserves per-move searches and real
terminal labels, `games.pgn` preserves games, calibration directories preserve
their excluded trajectories and reports, and development reports preserve
per-condition coverage and outcomes. At exit, `plots/final` contains HTML,
JSON, CSV, SVG, PNG and PDF exports. `--diagnose` is a read-only terminal view:

```bash
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.extensive_reporting \
  --run artifacts/mcts/learning-standard-mcts-JOB_ID --diagnose
```

## Decide whether to expand

Inspect each arm's `summary.json`. Exit 0 with
`learning_evidence.passed=true` requires actual policy/value RL updates, at
least one self-play game using a positive learned-value coefficient, and **two
adequate development checks improving on the initial score by more than five
percentage points** without over five points of ordinary-score regression.
Exit 3 means the pilot did not qualify, even if the optimizer ran successfully.
An error during initial readiness exits unsuccessfully with `error.json` and
no usable readiness checkpoint. Qualification is an engineering progression
signal on small adaptive samples, not statistical proof of strength.

If ordinary chess qualifies for both arms, run the small rule curriculum:

```bash
CORE_SCOPE=core-small bash scripts/submit_learning_pilot.sh --account=root --partition=unlimited
```

This second matched pair starts fresh from the common bootstrap by default;
it tests rule conditioning separately. It does not automatically continue each
arm's previous weights. Keep the full Core test split and Stockfish ladder for
after model/curriculum selection. If the gate remains closed or playing results
do not improve, inspect calibration errors, outcome balance, search throughput
and per-condition failures before changing the curriculum or spending another
day on training. Do not override the gate solely to make its percentage rise.
