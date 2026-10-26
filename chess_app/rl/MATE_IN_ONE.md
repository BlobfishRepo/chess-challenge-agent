# Mate-in-one learning diagnostic

This experiment uses the existing network, move encoding, and masked PPO on a
short task. Every episode allows one move: checkmate earns `+1`, anything else
earns `0`. Both outcomes terminate the task (`terminated=True`, never truncated),
with no opponent reply and no bootstrapping after a failed attempt.

**Every legal move is available**, including nonmating choices. Solutions are
used for rewards/reporting, never observations or action masks. Grammar is empty
(`standard` chess). This measures learning on a narrow synthetic position set,
not full-game strength or natural-language understanding.

## Run

From the repository root, with the RL environment activated:

```powershell
python -u -m chess_app.rl.mate_in_one train --output runs/mate-in-one
```

Defaults: 100 positions, 80 training / 20 held out, and 20,000 decisions **per
seed**, using three independent fresh networks (seeds 0, 1, 2). Budgets round up
to complete PPO rollouts of 256 decisions. This does not resume or modify your
`no_queen` checkpoint. Each seed uses the same fixed split.

For one seed first:

```powershell
python -u -m chess_app.rl.mate_in_one train --seeds 0 --timesteps 20000 --output runs/mate-in-one-single
```

For a quick wiring check, not a meaningful learning measurement:

```powershell
python -u -m chess_app.rl.mate_in_one train --positions 20 --seeds 0 --timesteps 128 --n-steps 64 --batch-size 32 --n-epochs 1 --eval-every 64 --output runs/mate-in-one-smoke
```

For a larger dataset, add a defending knight or bishop with `--extra-defender`:

```powershell
python -u -m chess_app.rl.mate_in_one train --positions 1000 --extra-defender --seeds 0 --timesteps 200000 --ent-coef 0.05 --eval-every 10000 --output runs/mate-diversity-1000
```

This generates 800 training / 200 held-out four-piece positions. It expands the
position family as well as its size, so results are a new benchmark rather than
a direct accuracy comparison with the original three-piece task. Compare with
the random and untrained baselines on this new suite.

Output directories and report files must be new. Use
`.\.venv\Scripts\Activate.ps1` first, or replace `python` with
`.\.venv\Scripts\python.exe` to select the environment explicitly.

## Progress and outputs

Every 1,000 decisions the command prints train/held-out success rates, decision
count, and elapsed time. It reports both the policy's favorite move and its
**exact expected success when sampling**: the probability mass assigned to all
mating moves. The random baseline is exact too: mating moves / legal moves,
averaged equally over positions. These probabilities are not simulated win rates.

| Path inside a run | Contents |
| --- | --- |
| `positions.json` | Fixed split, FENs, verified solutions |
| `configuration.json` | Task, arguments, versions |
| `seed-0/untrained_model.zip` | Initial network, also saved for other seeds |
| `seed-0/final_model.zip` | Final network |
| `seed-0/learning_curve.json` | Initial, periodic, final accuracy |
| `seed-0/evaluation.json` | Initial/final results and moves for every position |
| `seed-0/progress.csv` | PPO optimization metrics |
| `summary.json` | All seeds and final mean/population standard deviation |

Periodic measurements occur during collection using the latest completed
optimizer update; final measurement follows the last update. No checkpoint is
selected by held-out performance. Since we inspect held-out results during
development, this is diagnostic validation, not an untouched final project test.
Ctrl+C saves an interrupted checkpoint and available diagnostics.

## Evaluate again

```powershell
python -u -m chess_app.rl.mate_in_one evaluate --model runs/mate-in-one/seed-0/final_model.zip --suite runs/mate-in-one/positions.json --output runs/mate-in-one/seed-0/recheck.json
```

The evaluator compares `untrained_model.zip` beside the model when present;
override it with `--initial-model`. Other compatible full-game PPO checkpoints
can also be evaluated on this suite. Use this position evaluator, rather than
the full-game `rl.evaluate`, for the one-move objective.

## Position generation and interpretation

Positions are generated locally, balanced between White/Black and king/queen/king
versus king/rook/king. Defending kings are on an edge, with the attacking king
nearby. Geometric and color-swapped equivalents cannot cross splits. No files
under canonical project `data/` are used or modified.

Use `--suite path/to/positions.json` to reuse a split. The format has
`schema_version: 1` and nonempty `train`/`test` arrays. Records require `name`
and `fen`; optional `mating_moves` and `group` fields are verified. IDs must be
unique, each position must have mating and nonmating legal choices, and groups
cannot cross splits. Generated counts must be multiples of 20 for exact 80/20
and material/color balance. The default three-piece family has only 306 queen
and 189 rook symmetry groups. Keeping groups unique across colors limits the
balanced generator to 360 positions; larger requests fail immediately with an
actionable error. `--extra-defender` uses four-piece positions, retaining unique
groups and the same balance by attacking material and side. Saved suites and
the default 100-position experiment remain compatible and unchanged.

The first engineering target is **90% accuracy on training positions**; this is
a target, not a promised result. High training accuracy alone can be memorization.
Compare held-out performance with random and the untrained network, across seeds.
Success on this narrow suite does not establish general chess strength.
