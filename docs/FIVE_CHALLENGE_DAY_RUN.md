# A time-budgeted day of five-challenge training

**Scope correction:** this profile trains synthetic endgames. For the user's
full starting-board game objective, use [FULL_GAME_CHALLENGE_TRAINING.md](FULL_GAME_CHALLENGE_TRAINING.md)
and `scripts/train_mcts_full_games.slurm` instead. The old profile is preserved
for reproducing the endgame benchmark.

The pilot improved policy-only wins on the same 40 test positions in all three
seeds (10 to 18, 17, 18), and MCTS wins from 18 to 20 in every seed. This is
consistent preliminary evidence within a small synthetic endgame benchmark.
It is not three independent test sets, a confidence interval, Elo, or general
chess-strength evidence. Mean agreement gain is 11.7 **percentage points**;
across-training-seed sample standard deviation is 1.4 percentage points.

## What the day profile changes

- The same five approved challenge grammars remain in scope.
- Training roots expand from 24 to 120 per challenge (120 to 600 total).
  Every added first move is re-proved against every compliant defender reply.
  Source families and all proof-tree board symmetry groups must avoid the
  unchanged development/test sets. The expanded file records its original
  dataset digest and generation seed. Original data is preserved.
- The 40 development and 40 test tasks are **reused pilot benchmarks**, not a
  new blind test. Hyperparameters/checkpoints are chosen using development NLL,
  never the final-test results. A fresh external test is needed for stronger claims.
- Continue the development-selected checkpoint of predeclared pilot seed
  `2026111801`, not whichever seed looked best on the final test. This is a
  single long continuation, not a new three-seed reproducibility study.
- Skip another proof-only warm-up. Keep verified proof replay while collecting
  new terminal self-play under all five grammars. The optimizer and replay start
  fresh; the selected pilot weights are retained. No old teacher corpus is added.
- Learning rate falls from 0.0003 to 0.0001. Training uses 128 simulations,
  depth 32, 80 plies and 60 seconds per game, with 20 attempts per round.
  GPU optimization and GPU network inference remain enabled; rules/tree work
  remains on CPU. The fixed heuristic value evaluator remains unchanged.
- A fixed stratified sample of 24 training roots per challenge supplies the
  training-reference curve. All 600 roots and their proof samples participate
  in training. Development probes still use all 40 development roots.
- There is **no fixed round count**: self-play continues until a real 22-hour
  wall-clock training budget expires. This includes model/sample setup, training
  games, probes and checkpoint I/O. It excludes final evaluation and exports.
  It is a cooperative boundary, not a hard real-time deadline; an in-progress
  search/update/probe finishes before stopping. The last round can be partial.
- The Slurm allocation is 24 hours. Remaining time is reserved for final
  parent/candidate evaluation and exports. Final evaluation retains the pilot
  budget: 32 simulations, 20 plies, 30 seconds per game. Both policies get the
  same tasks, colors, opponent seeds and budgets. Up to 160 attempts have about
  80 minutes of per-game timeout budgets plus overhead, not an ETA.
- Numbered weight snapshots are saved at most hourly, on a 25-round boundary,
  to limit disk use even if self-play rounds are fast.
  Every round still saves JSON metrics. `last.pt` retains last weights/optimizer;
  `final.pt` retains the best development checkpoint. The two can differ.

More training is not guaranteed to help. Development error already plateaued
in the pilot, so the saved best checkpoint can remain early even if the full
day is used. No pauses or sleeps are added to fill the requested duration.

## Start on Rutgers

Obtain the new commit through Git or the supplied Git bundle. The expanded task
file and the new script must be present. No new packages are needed in the
working GPU environment. Run on ilab4 from the repository root:

```bash
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"
mkdir -p logs
DAY_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  scripts/train_mcts_five_challenges_day.slurm)
printf 'Job: %s\nRun: artifacts/mcts/five-challenges-day-%s/seed-2026111901\n' "$DAY_JOB_ID" "$DAY_JOB_ID"
squeue -u "$USER"
tail -F "logs/chess-five-day-$DAY_JOB_ID.log"
```

Account `root` is this user's observed Slurm association, not an OS administrator
login. No `--cpus-per-task` flag is used because the Rutgers wrapper rejects it.
`MCTS_DAY_PARENT`, `MCTS_DAY_TASKS`, and `MCTS_DAY_OUTPUT` can override the paths.
`MCTS_DAY_SECONDS` can shorten the training budget for an execution check;
changing that number changes the experiment budget and is recorded in protocol.
Setting it above 22 hours is not recommended within this 24-hour allocation.
`Ctrl+C` while following the log stops log viewing, not the batch job.

## Dashboard and output

Use the same read-only dashboard and SSH tunnel as the pilot. In another remote
terminal, replace `JOB_ID` with the actual day job number:

```bash
python -B -m chess_app.mcts.reporting \
  --run artifacts/mcts/five-challenges-day-JOB_ID --serve --port 8766
```

The dashboard shows a time budget instead of a fictional number of planned
rounds. It refreshes every 15 seconds and advances after each completed round.
Training status and final evaluations are distinguished.

`plots/final/index.html` and `dashboard.html` are saved automatically. Every
scientific figure is exported as **PDF, SVG and PNG**, with CSV measurements:

| Dashboard measurement | Export |
| --- | --- |
| Policy cross entropy | `training_loss` |
| Fixed training/development error | `fixed_policy_error`, `policy_learning` |
| Five challenge probability curves | `challenge_learning` |
| Proven-move agreement | `proven_move_agreement`, `policy_learning` |
| Search Q on fixed development positions | `search_q` |
| Game completion and cutoffs | `selfplay_completion`, `selfplay_returns` |
| Completed-game terminal return | `selfplay_returns`, `episode_learning` |
| Phase wall times | `phase_time` |
| Final policy and MCTS parent comparisons | `parent_vs_trained`, `mcts_parent_vs_trained` |

`round_metrics.csv`, `learning.csv`, `challenge_learning.csv`, `episode_learning.csv`
and `search_q.csv` preserve measurements. `manifest.json` records source hashes.
Older runs without phase timings retain missing data rather than invented zeros.
Existing finished pilot figure folders are never overwritten; re-export those
with `five_challenge_report` into a new directory to get the added PDFs.

The trainer handles SIGINT/SIGTERM and the scheduler's advance USR1 cooperatively.
It saves current and selected weights and exports training plots. If interrupted
before final games, it skips them and leaves an explicit `training_status.json`.
If interrupted during evaluation, reports mark it incomplete, count only actually
attempted games, and disable game-improvement claims. A forced SIGKILL or disk
quota failure cannot guarantee a final export; saved JSON/periodic checkpoints
remain available. The last ten minutes of the allocation are a signal buffer,
not additional planned training time.

The day run ends Friday, November 20 if launched on Thursday, November 19.
It cannot replace the already completed pilot for a Thursday-evening deadline;
the pilot is the current results package for the Monday update.
