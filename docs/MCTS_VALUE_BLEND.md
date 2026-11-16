# Gradually trust learned position values

The v6 evaluator uses the existing chess-informed neural policy and combines
side-to-move position scores during MCTS:

```
search value = (1 - alpha) * heuristic value + alpha * tanh(neural value output)
```

`--value-neural-weight 0.25` means 75% heuristic and 25% neural. Zero uses only
heuristic position scores; one uses only neural position scores. Both inputs
are on the existing [-1, 1] value scale. Equal ranges do not guarantee equally
calibrated predictions; the blend must be evaluated in games. Exact terminal
outcomes and reward-machine transitions remain authoritative in search.

The training value loss always uses the **unblended neural prediction** against
its target. Reducing alpha does not reduce the value head's gradients: it
continues learning even at alpha zero. Completed self-play outcomes supply real
win/draw/loss labels; retained teacher replay supplies separately labelled search
estimates. Unfinished games still supply no invented draw targets.

Alpha stays fixed throughout a run. Increase it only after playing comparisons
support the change, rather than raising it automatically with elapsed time or
training loss. The proposed 0.25 is an initial experiment, not a proven optimum.

v1-v5 checkpoint behavior is unchanged. v6 saves alpha with the weights;
resuming without an override preserves it. Changing alpha copies all weights
without resetting the policy or value head, and training restores optimizer
history. Conversion from a v4 disabled value head still requires the existing
completed-game warm-up before any blended training.

## First evaluate a blend of the completed candidate

The completed candidate is on the server at
`artifacts/mcts/policy-value-1293705/final.pt`; no transfer is needed. Wait for the
existing pure-neural comparison job 1294191 to finish before updating its code.
Then, from the server checkout on `mcts-remote-training`:

```bash
git pull --ff-only
sbatch -G 1 --mem=8G --time=12:00:00 \
  --job-name=mcts-blend-eval \
  --chdir="$PWD" --output="mcts-blend-eval-%j.log" \
  --wrap='exec env PYTHONUNBUFFERED=1 \
  "$PWD/.venv/bin/python" -B -m chess_app.mcts.compare \
  --candidate artifacts/mcts/policy-value-1293705/final.pt \
  --parent artifacts/mcts/overnight-all-1284655/final.pt \
  --suite artifacts/mcts/overnight-all-1284655/positions.json \
  --value-neural-weight 0.25 \
  --device cuda --threads 2 --games 40 --simulations 64 \
  --max-plies 400 --max-game-seconds 300 \
  --output "artifacts/mcts/policy-value-1293705/blend-comparison-${SLURM_JOB_ID}.json"'
```

This changes only the candidate evaluator in memory. Original checkpoint files
remain untouched. It plays 40 standard games per opponent: the parent and
heuristic MCTS, 80 total, using the same default seeds/openings/search budget as
the pure-neural comparison. No model is trained by this command. Report fields
record the actual blend and override. Compare wins, losses, draws, cutoffs and
wall time against the pure-neural results; cutoffs are not draws.

For an additional diagnostic, rerun with `--value-neural-weight 0` and a fresh
report filename. This keeps the candidate's policy and uses heuristic values;
it is not identical to the parent's policy, which predates 44 extra games. This
helps distinguish a value-evaluator problem from policy changes. Other weights
can be tested the same way without retraining or rewriting any checkpoint.

These are development comparisons, not an Elo measurement or automatic approval
for a multi-day run. After choosing a setting, use fresh evaluation seeds and
assess all ten challenges separately. Two games per challenge are only a smoke
test, not evidence of reliable challenge performance.

## Then train with the reviewed blend

After reviewing the comparison, the existing launcher accepts the new flag. For
another 44-game trial across standard chess and all ten challenges:

```bash
sbatch -G 1 --mem=8G --time=08:00:00 \
  --signal=B:INT@120 --job-name=mcts-blend-train \
  --chdir="$PWD" --output="mcts-blend-train-%j.log" \
  --wrap='exec env PYTHONUNBUFFERED=1 PYTHON_BIN="$PWD/.venv/bin/python" \
  bash scripts/train_mcts_policy_value_remote.sh \
  artifacts/mcts/policy-value-1293705 \
  "artifacts/mcts/blended-${SLURM_JOB_ID}" \
  --value-neural-weight 0.25 --value-warmup-epochs 0 --seed 2026111601'
```

The log should say `Value evaluator: blended; value learning enabled` and
`Search value: 75% heuristic + 25% neural; value loss trains the unblended neural prediction`.
The new output uses v6 checkpoints. The source's calibrated v5 head is preserved,
so zero warm-up is intentional here. Resuming directly from v4 requires positive
warm-up epochs and its completed experience instead.

The training configuration, summary and checkpoint metadata record alpha.
Weights/optimizer restore, but replay and RNG restart as in the existing
trainer. Use a new output directory and a new seed for each continuation.

If a reviewed checkpoint supports a larger run, append `--iterations 100
--games-per-iteration 22` and request the previously agreed multi-day allocation.
That is 2,200 attempts; the 44-game command above is only a trial. Re-evaluate
each candidate before increasing alpha or replacing the strongest checkpoint.
