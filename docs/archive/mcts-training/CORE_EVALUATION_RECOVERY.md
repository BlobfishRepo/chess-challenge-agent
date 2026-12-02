> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Recover after incomplete Core development coverage

Historical v2 procedure. For current retraining use
[LEARNING_PILOTS.md](LEARNING_PILOTS.md), which also addresses a persistently
closed learned-value gate and verifies playing improvement before scaling.

The old MCTS run collected outcome targets and updated its policy/value heads,
but all playing checks were inadequate and the frozen value cohort lacked two
required color/condition cells. Its strength and loss stopping monitors never
became usable. Low training loss does not establish stronger play.

Preserve the old run, including `final.pt`, resume state, reports and PGNs.
`best.pt` is the initialization fallback when `best_iteration` is zero.

## Corrected protocol: core-extensive-v2

- Initial value/loss collection retries only missing slots, up to four attempts
  per required game. Every retry has a distinct reserved seed. Completed unique
  games are required for both colors of every validation condition, at least
  the configured minimum game count, and four decisive outcomes. Cutoffs remain
  unlabeled. Collection has a three-hour budget, 1,800 seconds/game and a separate
  1,024-ply development cap. The complete cohort is then frozen.
- Playing checks run color pairs in the existing eight pipe workers. Both sides
  retain the same 0.5-second soft move ceiling and 4,096-simulation cap. Games
  have 900 seconds and 1,024 plies; each full probe has two hours. These are soft
  time limits, and still cannot guarantee every game will complete.
- Initial loss coverage and, when enabled, initial playing coverage must pass
  before any training episode or optimizer update. Failure writes reports and
  `error.json` and exits unsuccessfully, without a readiness `resume.pt`.
- Two consecutive inadequate later playing checks stop with
  `development_playing_coverage_unavailable`. They do not consume the separate
  strength-plateau patience. Adequate checks reset the coverage-failure counter.
  Checks interrupted by the parent stage deadline or stop signal do not consume
  either patience counter.
- The value gate still requires improvement over heuristic/zero baselines and
  no disallowed per-condition regressions. Coverage repair does not force it
  open. Learned values can legitimately remain excluded from search.
- Dashboard panels expose the value gate, active playing-check counts and
  per-cell cutoff reasons. Partial/inadequate strength scores remain excluded
  from the strength curves and best-checkpoint selection.

Training search, loss, replay mix, updates and challenge split remain as specified
in [the full guide](CORE_EXTENSIVE_REMOTE_TRAINING.md). Fresh seed defaults are
2026211902 (training), 2027211902 (value development), 2028211902 (playing
development), and 2029211902 (reserved evaluation range). Retry seed ranges are
included in training and final-evaluation overlap checks. Test challenges remain
reserved until checkpoint selection is finished.

## Finish the old stage and keep hybrid held

Check old jobs; if hybrid is pending, hold it before it starts:

```bash
squeue -j 1484606,1484607 -o "%.18i %.12j %.10T %.30R"
```

```bash
scontrol hold 1484607
```

If hybrid has already started, request a graceful save and stop instead:

```bash
scancel --signal=USR1 --batch 1484607
```

Wait for the old MCTS job to finish, including its plot exports. Confirm state:

```bash
sacct -j 1484606 --format=JobID,State,ExitCode
```

Do not update Python files while an old job is still executing them. Keep the old
held hybrid job held; use new submissions below rather than releasing that job.

## Pull, test, and measure actual Core readiness

From `~/chess-challenge-agent` after old jobs have finished or are held:

```bash
git pull --ff-only origin mcts-remote-training
```

```bash
unset CORE_RESUME CORE_RUN
```

Use the old trained endpoint as the same starting point for both new arms:

```bash
bash scripts/prepare_core_recovery.sh artifacts/mcts/core-mcts-1484606/final.pt --account=root --partition=unlimited
```

This submits a short GPU preflight, then two **readiness-only** jobs dependent on
preflight success. Each requests eight hours with a six-hour active-stage budget;
initial cohort/probe budgets are three and two hours respectively. The helper
prints exact new job IDs, log paths and run paths. Allocation limits may queue
the jobs sequentially. All outputs use new job-ID directories.

The short preflight verifies the implementation with synthetic games, including
CUDA when available. The readiness jobs test the actual Core protocol. A failed
readiness exits nonzero before optimization; inspect its missing slots and cell
cutoff reasons rather than proceeding with a long job.

Successful readiness writes `summary.json` with `startup_ready: true`,
`stop_reason: readiness_check_complete`, zero optimizer updates and
`rl_verified: false`. This is expected: readiness has not performed training.
The committed `resume.pt` contains the frozen cohort, adequate initial probe,
and model weights. Readiness exports initial figures, although no training
curves exist yet.

Inspect any run without pasting a Python program:

```bash
"$HOME/chess-five-gpu-env-20261119/bin/python" -B -m chess_app.mcts.extensive_reporting --run artifacts/mcts/core-mcts-NEW_JOB_ID --diagnose
```

Use `--serve --port 8770` instead of `--diagnose` for the MCTS dashboard; use
8771 for hybrid and its run path. Serve on the same login host as your SSH
tunnel, from the repository directory. Full instructions are in the full guide.

## Resume the validated protocol into real training

After the MCTS readiness job succeeds, run each command separately:

```bash
unset CORE_PREFLIGHT CORE_READINESS_ONLY CORE_WARM_START CORE_RUN
```

```bash
export CORE_VARIANT=mcts
```

```bash
export CORE_RESUME="$HOME/chess-challenge-agent/artifacts/mcts/core-mcts-READINESS_JOB_ID/resume.pt"
```

```bash
sbatch --account=root --partition=unlimited --job-name=core-mcts scripts/train_core_extensive.slurm
```

Repeat for hybrid using `CORE_VARIANT=hybrid` and its successful readiness
`resume.pt`. Use the new **training** job IDs in dashboard paths afterward.
Training resumes the adequate cohort/probe rather than regenerating them.
Default training stages are 22 hours, with a 72-hour cumulative active budget
including readiness. Further stages restore full state under identical code.

`--warm-start` is explicit weights-only transfer. It preserves both learned heads
and resets search value share to zero, while starting fresh optimizer, replay,
development data, monitor state and counters. The input checkpoint path and
SHA256 are recorded. It does not bypass old source-hash checks or claim exact
continuation of the old experiment. Old training time is additional pretraining
compute and is not included in this new experiment's clock. Using the same
trained MCTS endpoint for both arms compares new search variants after shared
MCTS pretraining; report that starting point when interpreting results.

For a fresh comparison from the original supervised bootstrap, omit
`CORE_WARM_START` and submit readiness-only jobs with
`CORE_READINESS_ONLY=1 bash scripts/submit_core_pair.sh ...` instead.
