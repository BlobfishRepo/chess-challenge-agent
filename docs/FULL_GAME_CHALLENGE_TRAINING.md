# Full-game policy and value training

**Selected architecture:** use [full-Core policy and RM-residual training](CORE_RM_RESIDUAL_TRAINING.md).
It keeps frozen NNUE and trains the policy plus a zero-start RM correction with
MCTS directly over all 50 Core training rules, without pilot gates. The older policy/value launchers below
are historical alternatives, not the selected full-run configuration.

For the current December 1 results, read the
[research verdict](MCTS_RESEARCH_VERDICT_20261201.md) and
[architecture README](README_MCTS_ARCHITECTURE.md) first. Frozen NNUE improved
the value backbone, but the latest policy recipe failed fresh playing
confirmation. The historical extensive-training commands below are not a
recommendation to start another long run with that recipe.

For the experiment following the stopped November 30 pilot, use
[FOUNDATION_RL_TRAINING.md](FOUNDATION_RL_TRAINING.md). It adds supervised engine
pretraining, reachable ordinary-chess starts, weight transfer within each arm,
and frozen match confirmation. Improvement in ordinary and challenge chess must
be demonstrated separately; the recipe does not guarantee either result.

To queue preflight, both ordinary-chess pilots, both small-Core pilots and the
full-Core training allocations in order, with one persistent dashboard, use
[LEARNING_PIPELINE.md](LEARNING_PIPELINE.md).

For retraining after the first Core evaluation, start with
[the v4 residual-value learning pilots](LEARNING_PILOTS.md). They verify playing improvement
and actual learned-value search before scaling either search variant.

For the new **extensive Core run**, with both neural-MCTS and alpha-beta-assisted
neural-MCTS arms, eight workers, resumable RL, early stopping, live monitoring,
and figure exports, use [CORE_EXTENSIVE_REMOTE_TRAINING.md](CORE_EXTENSIVE_REMOTE_TRAINING.md).
The remainder of this page documents the earlier full-game experiment.

The earlier [evaluation recovery procedure](CORE_EVALUATION_RECOVERY.md) documents
v2 coverage fixes; the v4 pilot guide supersedes its retraining recipe.

The current launcher trains **both policy and value**. It supersedes the earlier
policy-only baseline. Existing `full-games-1331755` checkpoints, games, plots and
its dependent evaluation are preserved; this update does not cancel remote jobs.

The registered **Core** release is selected with `--dataset Core`; see the
[registered training guide](../chess_app/mcts/README.md#registered-full-game-training).
The six-condition manifest experiment described below remains available.

Full-game collection now supports `--game-workers 8 --games-per-iteration 8`:
eight games use one frozen network, then optimization runs after all eight
return. The Slurm launcher defaults to this arrangement. Override it with
`MCTS_GAME_WORKERS` and `MCTS_GAMES_PER_UPDATE`; `1` and `2` restore the earlier
sequential schedule. Direct CLI defaults remain one worker and two games per
update. Each process uses one CPU thread and its own inference copy on the
selected device. Eight workers require corresponding CPU and memory capacity;
GPU inference is not batched across games. Initial held-out cohort collection
and final evaluation remain sequential. Shared novelty is supported only with
one worker.

## What the agent learns

Every played training, development and evaluation game starts with all 32 pieces
on the standard chess board. Rules are active from ply 0. The five reviewed
challenges plus an ordinary-chess control are:

| Challenge | Rule |
| --- | --- |
| CH000050 | SELF cannot move its king, except castling. |
| CH000003-0001 | SELF's non-pawn pieces cannot land on the a-file. |
| CH000064 | Every second SELF move must move the same piece/pawn as the previous SELF move. |
| CH000199 | SELF cannot move leftward in its own orientation. |
| CH001025 | SELF cannot move its queen. |
| standard | Ordinary chess. |

The exact reviewed grammars, review IDs, registry hashes and exclusion reason
are in `artifacts/mcts/full-games-value-20261119-v1/challenges.json`. No canonical
registry or older manifest is rewritten. **CH000060 is excluded**: its reviewed
rule makes SELF lose if either player repeats a move vector, allowing an
adversarial opponent to trigger a loss deliberately after only 3-4 plies.
Custom rook rules remain excluded, as requested.

Each 12-game cycle covers the six conditions with SELF as both colors. Both
sides use the current network, held fixed during each collection round.
Self-play has root Dirichlet noise and sampled moves for the first 20 plies,
then greedy play. Rollouts and novelty remain off. Exact masks enforce rule
compliance; learning good moves inside the mask is distinct from learning rules.
A rule loss is a terminal outcome, so "completed" does not mean a successful game.

The GPU performs network inference and gradient updates. Tree operations,
legal-move generation and rule evaluation remain on CPU.

## Policy loss and outcome value loss

The initial policy comes from the same predeclared pilot seed-1 checkpoint as
the policy-only baseline. The new optimizer and replay start fresh. The existing
value head is converted to a full outcome predictor with a neutral initial
output. **Its initial influence on search is zero.**

The loss is:

`0.8 * full_game_policy_CE + 0.2 * auxiliary_policy_CE + 1.0 * value_MSE`

- Full-game policy targets are MCTS visit distributions. Valid targets from
  unfinished games are retained for policy learning.
- Auxiliary policy targets are proven decisions from the checksum-pinned earlier
  endgame training split. After excluding CH000060, this is **480 roots across
  four original challenges**. Existing development/test proof families and board
  groups remain reserved. Queen/ordinary-chess conditions have no auxiliary proofs.
- Value targets come **only from actually completed training games**, with +1 for
  a win, 0 for a draw and -1 for a loss from each position's player-to-move
  perspective. This includes genuine rule-based wins/losses.
- **Cutoffs have no outcome label.** Auxiliary proofs and held-out development
  games never supply value-training targets.

Policy source losses are normalized separately; 80/20 describes loss weights,
not proportions of full games. Value replay samples a condition uniformly, then
one of its completed games uniformly, then a position uniformly. Each condition
retains at most 128 games with at most 32 evenly spaced positions per game.
Policy replay retains at most 10,000 positions.

No completed games means no value update. The trainer saves its evidence and
fails rather than reporting a cutoff-only run as successful value training.
This is Monte Carlo outcome regression, **not TD Q-learning**. The policy/value
loss pattern follows the [AlphaZero paper](https://storage.googleapis.com/deepmind-media/DeepMind.com/Blog/alphazero-shedding-new-light-on-chess-shogi-and-go/alphazero_preprint.pdf);
our small network, fixed knowledge foundation, constrained tasks and development
gate differ substantially from AlphaZero's training system and scale.

## Held-out value checks and controlled search blend

Before optimization, a frozen copy of the initial policy with heuristic-only
search generates **24 development attempts**: four per condition, balanced by
color, using a reserved seed range. Each has a 120-second/400-ply limit; cohort
collection has a one-hour soft cap and counts inside the 22-hour run budget.
Completed games provide fixed development labels. Cutoffs are recorded but
receive no labels. All cohort PGNs, traces and counts are saved separately.

These are **game-held-out, frozen-reference outcomes**. Standard opening boards
necessarily overlap training; we do not claim board-disjoint validation or
optimal winning probabilities. Development samples never enter either optimizer
replay. Duplicate completed development trajectories count once; a training game
matching any held-out trajectory is excluded from both replay buffers. Shared
opening prefixes still overlap. Seeds are disjoint from training and final
evaluation (default final seed 2029112901), and overlap checks fail explicitly.
These checks are
not a blind final playing-strength test.

After every optimization round, evaluate raw neural values, the fixed heuristic,
an always-zero predictor, and a proposed neural/heuristic blend on that same
cohort. MSE averages positions within each game, then games within each condition,
then conditions equally. Calibration bins report predicted versus observed
outcome utility (-1 to +1), not a binary win probability.

The development gate requires:

- At least 24 completed training games and 12 completed development games.
- Both colors represented in every condition, and at least four decisive
  development games in total.
- Neural MSE beating both heuristic and always-zero MSE by more than 0.01.
- No condition's neural MSE exceeding its heuristic MSE by more than 0.05.
- Proposed blended MSE no worse than the heuristic's MSE.

A passing check raises neural search share by **5 percentage points**, up to
**25%**: `search_value = (1 - weight) * heuristic + weight * neural`.
A failed check resets the share to zero. The head continues learning while the
gate is closed. All thresholds and reasons are logged. These starting thresholds
are engineering choices, not statistically proven strength guarantees. Repeated
checks adapt to this development cohort; the independent final matches assess
playing performance. If cohort coverage is insufficient or predictions are poor,
the run may finish with a trained value head and **zero neural search share**.

## Time budget, outputs and graphs

The allocation is 24 hours; the run has a 22-hour soft budget, including cohort
collection and recurring checks. Data/model loading occurs before that loop.
Defaults: 32 simulations per move, depth limit 64, at most 400 plies or 900 seconds
per training game, eight games per launcher round, two replay epochs, batch size 128,
learning rate 0.0001. Limits are checked between searches; final update/save/
figure export can add overhead. The final checkpoint is the fixed training-time
endpoint, never selected using final-test results.

Outputs include `configuration.json`, `initial.pt`, numbered checkpoints at most
hourly, `final.pt`, per-round JSON, `summary.json`, `experience.jsonl`, `games.pgn`
and the `value-validation/` cohort evidence. Checkpoints preserve the actual
neural blend weight. Original parent bytes are not modified.

The live dashboard and final **PDF, PNG, SVG, CSV and HTML** exports include:

- Policy loss, full-game/auxiliary source losses, selected search Q, model changes.
- **Training value MSE**, held-out neural/heuristic/zero MSE, gated neural search
  share, and a final **value calibration figure** (PDF/PNG/SVG).
- Game completions, cutoffs, terminal returns, challenge failures and phase times.
- Final per-condition frozen comparisons after evaluation finishes.

Training PDFs are in `plots/final/`; final evaluation-inclusive PDFs are in
`plots/evaluated/`. Search Q remains selected-edge W/N on changing positions,
not a learned TD Q curve. Weight changes and development MSE do not prove chess
strength. The dashboard refreshes after each round; initial cohort generation
can delay the first training point. Follow the Slurm log during that phase.

## Update and run on Rutgers

First allow the old baseline to save gracefully if job 1331755 is still running:

```bash
scancel --signal=USR1 --batch 1331755
tail -F ~/chess-challenge-agent/logs/chess-full-games-1331755.log
```

Send the signal once. Wait for `Saved full-game training`; Ctrl+C then exits the
log viewer. The existing dependent baseline evaluation 1331759 can run afterward.
Do not overwrite its run directory or reuse its job ID for the new run.

On the **local PC**, transfer the supplied bundle to avoid GitHub password issues:

```powershell
scp "C:\Users\jelan\chess-challenge-agent\artifacts\mcts\full-games-value-20261119-v1\full-games-value-update-v1.bundle" jb2154@ilab4.cs.rutgers.edu:~/chess-full-games-value-update.bundle
ssh jb2154@ilab4.cs.rutgers.edu
```

On the **remote server**, update and activate the existing environment:

```bash
cd ~/chess-challenge-agent
git switch mcts-remote-training
git pull --ff-only "$HOME/chess-full-games-value-update.bundle" mcts-remote-training
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"
mkdir -p logs

srun --account=root --partition=unlimited -G 1 -- \
  "$PYTHON_BIN" -u -B -m pytest -p no:cacheprovider \
  tests/test_mcts_full_game_value.py -vv -s
```

The checks cover outcome signs, cutoff exclusion, actual value-head updates,
held-out isolation, gate failure/ramping, checkpoint restore, frozen comparisons,
PDF exports and CUDA when available. Some tests generate graphs and take minutes.
Use the existing environment; no new CUDA downloads are required. Rutgers rejects
CPU-count requests, so none are included.

After successful checks, submit training and dependent evaluation in the same
terminal. The default parent is the original pilot seed-1 checkpoint, making
policy-only versus policy/value runs comparable from the same initialization:

```bash
unset MCTS_FULL_RUN MCTS_FULL_SECONDS MCTS_FULL_PARENT
ls -lh artifacts/mcts/five-challenge-gpu-20261119T051703Z/seed-2026111801/final.pt

if FULL_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  scripts/train_mcts_full_games.slurm); then
  export MCTS_FULL_RUN="artifacts/mcts/full-games-value-$FULL_JOB_ID"
  EVAL_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
    --dependency="afterok:$FULL_JOB_ID" \
    --export=ALL,MCTS_FULL_RUN="$MCTS_FULL_RUN" \
    scripts/evaluate_mcts_full_games.slurm)
  printf 'Training: %s\nEvaluation: %s\nRun: %s\n' \
    "$FULL_JOB_ID" "$EVAL_JOB_ID" "$MCTS_FULL_RUN"
fi

tail -F "logs/chess-full-games-$FULL_JOB_ID.log"
```

These jobs continue after logout. Keep the printed IDs. For a shorter rehearsal,
set `MCTS_FULL_SECONDS=3600` after the unset command, with awareness that cohort
collection consumes part of that time. New runs are create-only.

## Dashboard and final evaluation

In another **remote** terminal, replace JOB_ID with the new training job ID:

```bash
cd ~/chess-challenge-agent
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
python -B -m chess_app.mcts.reporting \
  --run artifacts/mcts/full-games-value-JOB_ID --serve --port 8768
```

In a **local PC** terminal:

```powershell
ssh -N -L 8768:127.0.0.1:8768 jb2154@ilab4.cs.rutgers.edu
```

Open http://localhost:8768. This port keeps the old baseline viewer separate.
Closing the dashboard does not stop the Slurm jobs.

The independent final evaluation freezes initial and final checkpoints and uses
new seeds, balanced colors, no root noise/novelty, the same frozen heuristic-MCTS
opponent and equal search budgets. It runs five configurations: parent/trained
policy-only, parent/trained MCTS, and **trained MCTS with neural value share forced
to zero**. That extra ablation helps distinguish a value-search effect from a
policy change. The fixed defender always uses heuristic values. The trained
agent's ordinary MCTS configuration preserves the saved gated blend weight.
The new training mix also excludes CH000060, so comparison with the older run
does not isolate the value-loss change alone. The same-policy heuristic-only
evaluation isolates the effect of neural values during search.

Six conditions x six attempts x five configurations = **180 attempts**. This is
a preliminary screen, not a precise strength estimate. Each game has a 300-second/
400-ply limit; evaluation has its own 22-hour soft budget and queue delay. It can
take additional hours after training. There is no promise of a result within a
single day including both jobs.

`evaluation/RESULTS.md`, `results.json`, per-condition JSON and `games.pgn` report
wins, draws, chess losses, rule losses and cutoffs separately. Interrupted coverage
is explicit. All games begin on the standard board; this has limited opening and
opponent coverage. Neither one training seed, small match counts, development
fit nor enforced compliance establishes Elo, strong general chess, or unseen-rule
generalization. Compare scores per condition against the frozen parent and
inspect uncertainty before claiming improvement. Older policy-only runs retain
their original six-challenge manifest and four-configuration evaluation.

Copy the new run back to view the PDFs locally:

```powershell
cd C:\Users\jelan\chess-challenge-agent
scp -r jb2154@ilab4.cs.rutgers.edu:~/chess-challenge-agent/artifacts/mcts/full-games-value-JOB_ID artifacts/mcts/
```

## Evaluate an earlier saved checkpoint

The evaluator also accepts `--checkpoint`, relative to the training run or an
absolute path, plus `--output NEW_DIRECTORY`. It never replaces `final.pt` or
the original `evaluation/` directory. Alternate-checkpoint evaluation requires
an explicit seed and rejects overlap with training, value development and the
original endpoint evaluation. These are exploratory comparisons after inspecting
the endpoint results, not an untouched final test.

For checkpoint 727, after updating the repository, run from the remote login
terminal:

```bash
cd "$HOME/chess-challenge-agent"
export PYTHON_BIN="$HOME/chess-five-gpu-env-20261119/bin/python"
export MCTS_FULL_RUN="artifacts/mcts/full-games-value-1342078"
export MCTS_EVAL_CHECKPOINT="iteration-0727.pt"
export MCTS_EVAL_OUTPUT="$MCTS_FULL_RUN/evaluation-0727-fresh-$(date -u +%Y%m%dT%H%M%SZ)"
export MCTS_EVAL_SEED=2030112001
ls -lh "$MCTS_FULL_RUN/$MCTS_EVAL_CHECKPOINT"

CHECKPOINT_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  scripts/evaluate_mcts_checkpoint.slurm)
printf 'Evaluation job: %s\nResults: %s\n' "$CHECKPOINT_JOB_ID" "$MCTS_EVAL_OUTPUT"
tail -F "logs/chess-checkpoint-eval-$CHECKPOINT_JOB_ID.log"
```

This schedules evaluation only, with the same six conditions, five configurations,
six attempts per condition, 32 simulations and 300-second/400-ply limits as the
endpoint comparison. Parent and candidate share the new seeds and colors. The
candidate uses its own saved neural blend; the heuristic-only ablation forces
that share to zero. No retraining or forced blend change occurs.

When finished, read `$MCTS_EVAL_OUTPUT/RESULTS.md`; PDF/PNG/SVG exports are in
`$MCTS_EVAL_OUTPUT/plots/`. `results.json` records the candidate path, hash,
actual search weights, seeds and coverage. Plot exports include only this
evaluation's match results, alongside the original training diagnostics.
The initial/final checkpoint bytes and endpoint results remain unchanged.

Rankings by development MSE identify value-prediction candidates, not proven
strongest chess players. This is still only six attempts per condition; use
fresh confirmation matches before making a strength claim about a selected model.

## Ordinary-chess ladder

`chess_app.mcts.ladder` benchmarks ordinary chess without challenge handicaps.
The parent, checkpoint 727 and final model each play 20 games against random
legal moves, the frozen heuristic MCTS and Stockfish at Skill Level 0. The
heuristic MCTS additionally plays random and Stockfish, calibrating that baseline.
There are **220 attempts** across eleven matchups. All model/heuristic MCTS agents
use 32 simulations, depth cap 64, no novelty and no root noise. Each model retains
its saved neural blend. Ten named six-ply openings are paired with both colors;
the schedule interleaves matchups within each opening pair. No training occurs.

The external rung uses one Stockfish CPU thread, 16 MiB hash, Skill Level 0,
`UCI_LimitStrength=false`, and 5,000 nodes per move. These limits are fixed across
candidates, not equal work to MCTS and not a human Elo rating. Stockfish skill
weakening uses internal randomization without an exposed reproducible seed.
The executable identity, hash and settings are recorded.

The setup helper downloads the official, pinned
[Stockfish 18 generic Linux x86-64 archive](https://github.com/official-stockfish/Stockfish/releases/tag/sf_18).
It verifies the published SHA256, streams the archive without retaining a second
copy, extracts only the executable/license to a new directory, and verifies an
existing installation before reuse. It does not touch the older ignored teacher
engine or install Python packages. A failed setup directory is retained; choose
a new `--output` rather than overwriting it. The engine needs about 110 MB.

After updating the remote repository, run on the login host:

```bash
cd "$HOME/chess-challenge-agent"
export PYTHON_BIN="$HOME/chess-five-gpu-env-20261119/bin/python"
"$PYTHON_BIN" -B -m chess_app.mcts.ladder setup-stockfish

export MCTS_FULL_RUN="artifacts/mcts/full-games-value-1342078"
unset MCTS_LADDER_OUTPUT
export MCTS_LADDER_STOCKFISH="$PWD/artifacts/mcts/stockfish-ladder-18-linux-v1/stockfish"
if LADDER_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  scripts/evaluate_mcts_ladder.slurm); then
  printf 'Job: %s\nResults: artifacts/mcts/chess-ladder-%s\n' "$LADDER_JOB_ID" "$LADDER_JOB_ID"
  tail -F "logs/chess-ladder-$LADDER_JOB_ID.log"
fi
```

The job has a six-hour cooperative evaluation budget and an eight-hour Slurm
allocation. Games have a 300-second wall limit and up to 400 additional plies
after the opening. Queue delay and game lengths vary. Partial completion is
explicit and all attempted games remain recorded; no synthetic games are added.
This is a 20-game-per-matchup screen, not a precise strength estimate.

Outputs under `artifacts/mcts/chess-ladder-JOB_ID/`:

- `configuration.json`: fixed suite, checkpoint hashes/blends, engine and budgets.
- `games.jsonl`, `games.pgn`, `pairs/*.json`: flushed after each color pair.
- `results.json`, `RESULTS.md`, `scores.csv`: outcomes, errors, completion and scores.
- `plots/ladder_scores.{pdf,png,svg}` and `plots/ladder_outcomes.{pdf,png,svg}`.

Cutoffs remain unresolved; score ranges bound the result if each cutoff becomes
a win or loss. These are **not confidence intervals**. Equal starts, colors and
budgets support controlled comparisons but do not make ten opening pairs an
independent large sample. Standard-chess strength does not establish challenge
competence. The ladder cannot overwrite training or previous evaluation outputs.
