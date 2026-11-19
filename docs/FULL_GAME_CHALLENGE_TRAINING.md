# Full games under six reviewed dataset challenges

This replaces the endgame day-run plan for the user's actual objective: improve
chess play throughout games starting with all 32 pieces, under a subset of
challenge rules. The older five-challenge pilot remains endgame evidence only.
Do not use `train_mcts_five_challenges_day.slurm` for this objective.

The main run uses the **simpler baseline: rollout-free PUCT, training root
Dirichlet noise, and no novelty bonus**. Rollouts and novelty remain optional
comparison features; neither is enabled by the commands in this guide.

## Rules and data

`artifacts/mcts/full-games-20261119-v1/challenges.json` snapshots the exact approved
grammars, text, annotation/review IDs and registry hashes. No canonical data is
rewritten. The six challenges are:

| ID | Rule |
| --- | --- |
| CH000050 | SELF cannot move its king, except castling. |
| CH000003-0001 | SELF's non-pawn pieces cannot land on the a-file. |
| CH000064 | Every second SELF move must use the piece moved on the previous SELF move. |
| CH000060 | Neither player may repeat its previous movement vector on consecutive moves of that player. |
| CH000199 | SELF cannot move leftward in its own orientation. |
| CH001025 | SELF cannot move a queen. Reviewed annotation AN000358 / RV000056. |

Ordinary chess is a seventh training/evaluation condition. Each block of 14
training games covers every condition with SELF as White and Black. All games
begin at `chess.STARTING_FEN`; no short endgame, mate puzzle, custom FEN, or
preplayed opening is substituted. The rules engine preserves history from ply 0.

The exact standalone SELF-only no-rook and pawn-before-rook rules were not found
among reviewed registry annotations. CH000039 forbids **both pawns and rooks**;
that is a different rule. The user chose dataset challenges only, so no custom
rook rules or substitute CH000039 are included.

## What learns

Continue the predeclared pilot seed-1 policy checkpoint, retaining its existing
chess knowledge. Start a new optimizer/replay. MCTS visits on played full-game
trajectories supervise the neural policy by cross-entropy. GPU performs neural
inference and optimization; Python tree operations/rules remain on CPU.

The launcher uses 32 PUCT simulations per move. The neural policy supplies move
priors and the fixed chess heuristic evaluates search leaves. There are no
extra root rollout continuations or novelty bonuses. During self-play, root
Dirichlet noise and stochastic move selection for the first 20 plies provide
exploration; subsequent moves are greedy. Both sides use the current network,
which stays fixed during each two-game collection round. Evaluation is greedy
and uses no training exploration noise. This is a policy-learning baseline
with heuristic values, rather than a complete AlphaZero policy/value system.

Earlier positions are mixed in as **auxiliary proof replay**, not replacement
game starts. The source is the checksum-pinned expanded endgame dataset:
`artifacts/mcts/five-challenges-day-20261119-v1/data/tasks.json`. Only its 600
training roots (120 per original challenge) and their proven reply decisions
enter replay. Its 40 development and 40 test roots remain excluded, along with
their proof-tree board symmetry groups and source families. A new full-game
trajectory reaching a reserved board group is cut off before that input enters
replay. Source files are read-only; mismatched bytes or overlapping splits fail
before training. CH001025 and ordinary chess currently have no auxiliary proofs.

The initial policy objective is **0.8 x full-game cross-entropy + 0.2 x auxiliary
proof cross-entropy**, normalized separately in each minibatch. These are loss
weights, not percentages of games, compute time or exact sampled-position counts.
Auxiliary draws choose one of the original five challenges uniformly, then a
training proof decision uniformly within it. All played games still begin on
the full board. The 80/20 choice is a starting curriculum setting, not an
established optimum. Source losses and auxiliary sample counts are reported
separately; only full-game matches establish full-game performance changes.

The Slurm launcher explicitly sets `--no-rollouts --novelty-weight 0` and
`--auxiliary-fraction 0.2`. Python training defaults also disable rollouts and
novelty. To compare without earlier endgame practice, use
`--auxiliary-fraction 0` in a separate run.

An unfinished trajectory retains its valid MCTS move targets, explicitly marked
policy-only. It has **no terminal outcome/value target** and is never called a
draw. Actual completed games record terminal returns. Position values remain
the fixed heuristic; no learned value head or TD Q-learning is introduced.

This trains better move choices inside exact compliance masks. The mask, rather
than the neural policy, enforces the rules. Neither compliance nor weight changes
alone demonstrate better chess.

### Optional comparisons

The Python trainer retains opt-in features for separate controlled comparisons.
Use the same parent, data, seeds and evaluation procedure, changing one feature
at a time. The main launch script does not enable these flags:

- Rollouts: `--rollout-policy policy --rollout-policy heuristic
  --rollout-policy challenge --rollout-depth 4 --rollout-candidates 2
  --rollout-weight 0.5`. These add up to six guided root continuations, each
  comprising a candidate move and at most four further plies. Their mean scores
  adjust root priors; they never count as additional MCTS visits.
- Novelty: `--novelty-weight 0.03`. This enables a shared, bounded 50,000-entry
  count memory and a `1 / sqrt(1 + visit_count)` bonus on SELF root priors.
  The coefficient decays linearly with elapsed training-budget time, sampled
  before each game. Only real played positions increment counts. Terminal and
  failed states earn no bonus; rollouts and proof replay never increment counts.
  The board/rule key is a heuristic, not an exact complete-history equivalence
  test. Counts reset for a new run. Game outcomes and policy-loss weights remain
  unchanged. Evaluation always disables novelty for every player.

These features have functional checks, but no demonstrated strength improvement
in this full-game setting. Equal-time and equal-search-budget comparisons answer
different questions because rollouts add computation.

## Training budget and outputs

The Slurm training allocation is 24 hours; its loop has a 22-hour soft budget.
Defaults: 32 simulations/move, search depth 64, 400 plies and 900 seconds per
game, two games/round, two replay epochs, learning rate 0.0001, replay cap 10,000.
There is no fixed round count. Limits are checked between searches; an ongoing
search/update/save may overrun slightly. Incomplete games remain cutoffs.

The network stays fixed while a round collects both colors. Each completed
round saves metrics; numbered checkpoints are at most hourly. The final
checkpoint is the preset training-time endpoint, not chosen using final-test
performance. `initial.pt`, `final.pt`, `games.pgn`, `experience.jsonl`,
`configuration.json`, per-round JSON, and `summary.json` preserve the evidence.
An advance scheduler stop saves the final checkpoint cooperatively.

Live dashboard and final PDF/SVG/PNG/CSV exports include policy loss/KL,
selected search Q, weight changes, terminal outcomes/returns, completion,
rule failures, per-challenge completion and measured runtime.
The policy graph separates the full-game, auxiliary and weighted losses.
Optional-feature graphs appear only when enabled: `novelty_bonus.pdf` separates
the visited-state bonus from terminal return, `novelty_weight.pdf` shows the
coefficient's time decay, and `rollouts.pdf` counts actual continuations rather
than MCTS simulations. The simpler baseline omits these inactive panels.
CSV/JSON still records the settings so the run is auditable. Q averages
selected-edge W/N on changing positions from the player-to-move perspective;
it is neither TD Q nor proof of increasing strength. Proven-move agreement is
not applicable to these full starting-board games. The exporter omits the old
endgame witness and mate-accuracy figures for this profile.

## Run on Rutgers

Update the repository to the commit containing this document through Git or the
provided Git bundle. Use the existing GPU Python environment; no dependency
reinstallation or CUDA downloads are needed. From the remote repository root:

If GitHub authentication is still failing, copy the supplied bundle from the
**local PC**:

```powershell
scp "C:\Users\jelan\chess-challenge-agent\artifacts\mcts\full-games-20261119-v1\full-games-update-v3.bundle" jb2154@ilab4.cs.rutgers.edu:~/chess-full-games-baseline-update.bundle
```

Then update on the **remote server** without GitHub authentication:

```bash
cd ~/chess-challenge-agent
git pull --ff-only "$HOME/chess-full-games-baseline-update.bundle" mcts-remote-training
```

Submit training and its dependent evaluation:

```bash
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
export PYTHON_BIN="$VIRTUAL_ENV/bin/python"
mkdir -p logs

# Functional check, including a scripted starting-board game ending in mate.
srun --account=root --partition=unlimited -G 1 -- \
  "$PYTHON_BIN" -B -m pytest -p no:cacheprovider tests/test_mcts_full_game.py -q

# Submission returns immediately. The job continues after logout.
unset MCTS_FULL_RUN
FULL_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  scripts/train_mcts_full_games.slurm)
export MCTS_FULL_RUN="artifacts/mcts/full-games-$FULL_JOB_ID"
printf 'Training job: %s\nRun: %s\n' "$FULL_JOB_ID" "$MCTS_FULL_RUN"

# Queue final evaluation after successful training. This is a separate GPU job,
# with its own queue delay and up to 22-hour evaluation budget.
EVAL_JOB_ID=$(sbatch --parsable --account=root --partition=unlimited \
  --dependency="afterok:$FULL_JOB_ID" \
  --export=ALL,MCTS_FULL_RUN="$MCTS_FULL_RUN" \
  scripts/evaluate_mcts_full_games.slurm)
printf 'Evaluation job: %s\n' "$EVAL_JOB_ID"
tail -F "logs/chess-full-games-$FULL_JOB_ID.log"
```

These are independent job IDs, not the older endgame job. No job is canceled
automatically. If an older endgame day job was submitted, inspect `squeue -u
"$USER"` and decide whether to cancel that specific job before consuming another
GPU allocation.

The default parent is
`artifacts/mcts/five-challenge-gpu-20261119T051703Z/seed-2026111801/final.pt`.
Override `MCTS_FULL_PARENT` only deliberately. To shorten a calibration run,
set `MCTS_FULL_SECONDS=1800` before submission and use a distinct output path.

Dashboard in another **remote** terminal (replace JOB_ID with the printed
training job ID if this shell does not have MCTS_FULL_RUN):

```bash
source "$HOME/chess-five-gpu-env-20261119/bin/activate"
python -B -m chess_app.mcts.reporting \
  --run artifacts/mcts/full-games-JOB_ID --serve --port 8767
```

On the **local PC**, forward that port:

```powershell
ssh -N -L 8767:127.0.0.1:8767 jb2154@ilab4.cs.rutgers.edu
```

Open `http://localhost:8767`. Metrics refresh after a completed round, which can
take up to roughly two game timeouts plus search/update overhead. Game logs and
flushed PGNs provide progress during a round. Closing the dashboard does not
stop Slurm training.

## Playing evaluation and interpretation

The separate evaluation job freezes both `initial.pt` and `final.pt`. Each plays
the same frozen heuristic-MCTS opponent, with the same seeds and search budgets,
both with policy alone and with MCTS. Every game starts on the standard board.
MCTS evaluation inherits the training run's saved rollout settings for both
parent and trained agents and the fixed heuristic opponent, rather than silently
changing search when the model changes. Policy-only candidates remain free of
tree search; their frozen defender has the same search settings in both matches.
For the main baseline, every evaluation search therefore has rollouts disabled.
All six challenges plus ordinary chess get six attempts per configuration,
three with each color: **42 attempts per configuration, 168 total**, unless an
external stop interrupts evaluation. Defaults are 32 simulations, depth 64,
400 plies and 300 seconds per game. This has up to 14 hours of per-game timeout
budgets plus overhead, **not an ETA**. Game endings may be much faster.

`evaluation/results.json`, `evaluation/RESULTS.md`, per-condition JSON and
`evaluation/games.pgn` report wins/draws/losses/cutoffs separately. If evaluation
stops early, it reports incomplete coverage; unattempted games are not fabricated.
The dashboard adds the final comparison when its results file appears. Training
PDFs are in `plots/final/`; evaluation-inclusive PDFs are in `plots/evaluated/`.

More self-play can improve or worsen performance. Compare frozen parent versus
trained agent separately for every challenge and standard chess, including
completion and chess-vs-rule termination reasons. Six attempts per condition is
a preliminary screen, not a precise strength estimate. This is one training
seed on known rules, not unseen-rule generalization, an Elo rating, or proof of
strong human/engine chess. More games/seeds and stronger frozen opponents would
be needed for that claim.

Copy the run back to view the PDFs locally:

```powershell
cd C:\Users\jelan\chess-challenge-agent
scp -r jb2154@ilab4.cs.rutgers.edu:~/chess-challenge-agent/artifacts/mcts/full-games-JOB_ID artifacts/mcts/
```
