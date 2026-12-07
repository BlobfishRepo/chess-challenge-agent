# Final Core chess benchmark

The candidate is the policy from the completed outcome-driven tactical RL
run. Use its final checkpoint, frozen NNUE, rule tracker, and 256-simulation
MCTS. Only the move policy was trained. The learned rule value correction
stays off, as in the previous evaluation of this checkpoint.

Evaluate all 70 registered Core rules. Use the train, validation, and test
labels in the report, and lead with test results. Each challenge uses both the
candidate-only and both-constrained setups. Ordinary chess is a separate
control. The Stockfish ladder uses the six earlier settings and 5,000 search
nodes. The seventh opponent uses uniform-prior MCTS with 64 simulations and
eight-ply non-neural rollouts. Its rollout policy favors captures, checks, and
promotions, and gives zero at a nonterminal horizon. It uses the same rule
controller when constrained. Stockfish applies the rule to its current move
only. The opponents' search budgets and measured seconds per move are recorded
alongside the results.

| Design | Allocation with `--games 50` | Total including ordinary chess |
| --- | --- | ---: |
| `crossed` | 50 games per rule, opponent, and setup | 49,350 |
| `shared` | 50 games per rule and setup spread over all seven opponents | 7,050 |

Both designs schedule color pairs. In the shared design, each opponent gets
six or eight games per rule and setup. Core games start from the prescribed
initial board. Ordinary chess rotates through the earlier ten openings.

## Freeze the run on Rutgers

Use a fresh checkout containing this benchmark. The commands below locate the
completed RL run from the final line of the previous evaluation's log. Set
`design` to the requested allocation before preparing the benchmark.

```bash
research="$HOME/chess-challenge-agent/artifacts/mcts"
py="$HOME/chess-five-gpu-env-20261119/bin/python"
old_checkout="$HOME/core-tactical-rl-git"
previous_eval=$(sed -n 's/^candidate-only: .* games recorded in //p' "$old_checkout/slurm-1665380_0.out" | tail -n 1)
training="${previous_eval%/eval/candidate-only}/online-core-tactical-rl"
test -f "$training/summary.json" && \
grep -E '"(policy_outcome_rl_verified|optimizer_updates)"' "$training/summary.json"

design=crossed  # use shared for 50 games spread across all opponents
shards=25
export CORE_FINAL_ROOT="$research/core-final-$(date +%Y%m%d-%H%M%S)"
"$py" -B -m chess_app.mcts_training.final_core_benchmark prepare \
  --training-run "$training" \
  --nnue "$research/mcts-research-20261201-v5/static-helper/src/stockfish" \
  --stockfish "$research/stockfish-ladder-18-linux-v1/stockfish" \
  --design "$design" --games 50 --shards-per-mode "$shards" --output "$CORE_FINAL_ROOT"
```

Preparation copies the final and starting checkpoints, training configuration,
history, summary, and self-play records to `training/`. The benchmark hashes
its model, executables, and source. Keep that checkout for resuming. The
earlier evaluation directories are not used for new results.

## Run and monitor the jobs

From the same checkout and shell, submit the training figures and value audit
as a separate job. Then run the match shards and queue their report. The array
limit below allows up to four simultaneous tasks with 12 game workers each,
subject to the Rutgers account limit. The scheduler may run fewer tasks.

```bash
CORE_REPORT_STAGE=training-report sbatch --account=root --partition=unlimited \
  --job-name=core-final-training-report scripts/mcts_training/report_final_core.slurm

if job=$(sbatch --parsable --account=root --partition=unlimited \
  --array="0-$((3 * shards - 1))%4" scripts/mcts_training/evaluate_final_core.slurm); then
  job=${job%%;*}
  echo "Evaluation array: $job"
  sbatch --account=root --partition=unlimited --dependency="afterany:$job" \
    scripts/mcts_training/report_final_core.slurm
fi

"$py" -B -m chess_app.mcts_training.final_core_benchmark status --root "$CORE_FINAL_ROOT"
```

Every returned game is saved individually. Use the same output path and submit
only unfinished array indices if a shard reaches its wall limit. The report
includes any missing games as pending and any unfinished recorded games as
cutoffs. Run the report command again for a new set of figures after retries.

## Read the figures

- `eval-report-*/` contains one outcome chart per setup, separate adherence
  plots for the challenge setups, and CSVs by split and rule. It records
  failure rates and rule satisfaction among finished games. An early loss by
  either player can shorten the other player's exposure to later obligations.
- `training-report-*/policy-training.pdf` shows completed self-play games,
  active outcome updates, terminal policy loss, and teacher agreement.
- `training-report-*/value-calibration.pdf` compares frozen NNUE and recorded
  MCTS estimates with eventual outcomes in sampled completed self-play games.
  These are observations under the training policies. The run has no learned
  value loss curve because value estimation was frozen.

For the report, show rule failures and unresolved games beside match score.
Compare the one-sided test and both-constrained test before drawing conclusions
about how well the final agent follows rules when its opponent plays freely.

## Watch validation and test games live

Use a separate checkout containing the dashboard update if the match array was
started from the original benchmark commit. The match workers verify the hashes
of their source files, so keep the original match checkout for retries.
On the login host where you want to serve the dashboard:

```bash
"$HOME/chess-five-gpu-env-20261119/bin/python" -B \
  -m chess_app.mcts_training.research_reporting \
  --root "$CORE_FINAL_ROOT/training" --eval-root "$CORE_FINAL_ROOT" --serve --port 8786
```

Forward `18786:127.0.0.1:8786` to that host and open `http://localhost:18786`.
Expand a constraint setup to see Train, Validation, and Test separately. The
dashboard reads saved shard progress every ten seconds. Links to the policy,
frozen value, and match figures appear when the corresponding report jobs
write them.
