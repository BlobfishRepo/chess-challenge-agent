# Train learned position values from an existing remote run

For the gradual heuristic/neural blend, see [MCTS_VALUE_BLEND.md](MCTS_VALUE_BLEND.md).
The v5 procedure below still defaults to entirely neural position values.

The original v4 bootstrap has `value_scale=0`: its policy learns, but its value
error cannot train the value head. Running that checkpoint longer does not
enable value learning. The new opt-in v5 model retains the chess-informed policy
and uses `tanh(NN value output)` for position values. The heuristic position value
is absent from that prediction. Exact terminal outcomes and reward-machine
transitions still come from the game controller.

An existing remote checkpoint does not need to be transferred to the development
machine. All conversion and training below take place on the server, in a new
output directory. Original checkpoints and experience files are read-only inputs.

## Update the server

Finish any active training job before updating the code it imports. From the
repository root, on branch `mcts-remote-training`:

```bash
git pull --ff-only
```

No additional packages are needed. Use the GPU-enabled Python environment
already installed on the server. On Rutgers, GPU commands need a Slurm allocation;
do not request `--cpus-per-task`, which this site's submission policy rejects.

## What activation does

`--learn-value` converts a v4 checkpoint into v5 in memory, retaining the policy
weights and its scale. The value output starts at zero, then the existing
`experience.jsonl` calibrates the value head before it influences MCTS:

1. Reconstruct each completed training game with its original grammar and moves.
2. Verify termination and winner using the authoritative chess/RM controller.
3. Derive targets from each position's side to move: win `+1`, draw `0`, loss `-1`.
4. Exclude unfinished episodes and episodes reaching held-out mate families.
5. Update only value-head weights during five warm-up epochs. The policy and
   shared observation encoders remain fixed during this phase.
6. Train both policy and value jointly during the subsequent self-play iterations.

The source experience must contain at least two outcome target classes.
Warm-up MSE is measured on training data; it is not independent validation.
Teacher replay remains training-only, and its values remain explicitly labelled
search estimates rather than actual game outcomes.

The saved v5 schema prevents accidentally loading the new model as the old
heuristic-value model. Future resumes retain learned values even without the
activation flag. v1-v4 checkpoints still load with their original behavior.

## Initial run on the existing server checkpoint

The dedicated launcher selects all ten challenges plus standard chess exactly
once. Its defaults are five value warm-up epochs, followed by two iterations of
22 full-game attempts, 64 simulations, four training epochs, batch size 128,
learning rate 0.0001, 50,000 replay positions, and a 300-second/400-ply game limit.
It uses GPU optimization and GPU inference by default; CPU game logic remains.

This is a calibration and self-play trial, not the larger multi-day experiment.
Paste from the repository root; all model/experience paths below are on the server:

```bash
sbatch -G 1 --mem=8G --time=08:00:00 \
  --signal=B:INT@120 --job-name=mcts-policy-value \
  --chdir="$PWD" --output="mcts-policy-value-%j.log" \
  --wrap='exec env PYTHONUNBUFFERED=1 PYTHON_BIN="$PWD/.venv/bin/python" \
  bash scripts/train_mcts_policy_value_remote.sh \
  artifacts/mcts/overnight-all-1284655 \
  "artifacts/mcts/policy-value-${SLURM_JOB_ID}"'
```

The log must say `Value evaluator: neural; value learning enabled`. It prints
warm-up MSE and joint policy/value losses. Inspect `value-warmup.json`,
`configuration.json`, the iteration reports, and `summary.json`. The latter
separates value warm-up updates from joint self-play updates and records
`value_learning_enabled: true`. Loss decreases alone do not establish strength.

For a GPU execution smoke test, append `--iterations 1 --games-per-iteration 2
--curriculum mates --simulations 8 --epochs 1 --max-plies 4` after the new output
directory, within the quoted command. This still calibrates on the real source
games, but its two mate tasks do not evaluate full-game chess.

## Compare against the parent and heuristic MCTS

After the trial finishes, use a separate allocation and a new report filename:

```bash
python -B -m chess_app.mcts.compare \
  --candidate artifacts/mcts/policy-value-JOB_ID/final.pt \
  --parent artifacts/mcts/overnight-all-1284655/final.pt \
  --suite artifacts/mcts/overnight-all-1284655/positions.json \
  --device cuda --games 40 --simulations 64 \
  --max-plies 400 --max-game-seconds 300 \
  --output artifacts/mcts/policy-value-JOB_ID/comparison.json
```

Replace `JOB_ID` with the trial's job number. Run inside a Slurm GPU allocation,
or submit the command using `sbatch --wrap` as above. This plays 40 standard games
against the parent and 40 against heuristic MCTS, with matched openings, both
colors, and the same search budget. Time cutoffs remain cutoffs. Optional repeated
`--challenge` arguments select RM matches; request enough games for paired colors
on every selected challenge. These are development comparisons, not an Elo claim
or an automatic deployment gate.

The older `validate` command's readiness gate checks standard-game completion
and RM failures, but not per-challenge completion rates. A passed gate must not
be taken as evidence that timeout-heavy challenges are solved.

## Larger run after review

For a larger candidate, the launcher accepts `--iterations 100
--games-per-iteration 22`, targeting 2,200 attempts across all eleven presets.
Resume from the best reviewed source directory into a new output directory.
Use the same source directory's `positions.json` and training experience. A
six-day Slurm limit with the early interrupt requests a checkpoint if that cap
is reached; runtime depends on search throughput, completion rates and replay.
No command promotes the resulting model automatically.

When continuing an already-calibrated v5 run, `--value-warmup-epochs 0` skips
recalibration and retains its trained value head. Converting v4 with zero warm-up
epochs is rejected. The joint optimizer restores when present, but experience
replay and RNG restart, as in the existing trainer. Use a different seed for new
training; the saved source JSONL is used for value calibration, not silently
relabelled as fresh self-play.
