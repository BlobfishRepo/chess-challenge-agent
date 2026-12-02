> Historical research record. Commands refer to their original source snapshots,
> not the current training package. See [current training](../../MCTS_TRAINING.md).

# Supervised foundation followed by separately measured RL

The November 30 ordinary-chess pilot was stopped after showing no qualifying
playing improvement and no accepted learned-value search use. Its artifacts
remain evidence of that experiment. This strategy is a new experiment; neither
the recipe nor passing a unit test guarantees stronger play.

## Stop the earlier sequence

The user confirmed the queue is clear after cancelling
`learning-sequence-20261130T203908Z-e7ae09`. Preserve its logs and checkpoints.
Do not resume it with the new source or overwrite its output directory.

## Install the ordinary-chess teacher and submit

Run on the remote login host from the repository root:

```bash
cd ~/chess-challenge-agent
git pull --ff-only origin mcts-remote-training
export PYTHON_BIN="$HOME/chess-five-gpu-env-20261119/bin/python"
"$PYTHON_BIN" -B -m chess_app.mcts.ladder setup-stockfish
bash scripts/submit_learning_pipeline.sh --account=root --partition=unlimited \
  --strategy=foundation-rl \
  --teacher-engine="$PWD/artifacts/mcts/stockfish-ladder-18-linux-v1/stockfish" \
  --port=8775
```

The existing installer downloads the pinned official generic Linux Stockfish 18
archive, checks its SHA256, and creates a new directory. An existing installation
is verified before reuse; an invalid directory is preserved and rejected. No root
installation or Python package changes are needed. Stockfish is an offline
teacher, not an opponent secretly substituted for the neural agent. Engine
labels and retained tactical labels in this new corpus are restricted to ordinary
chess. Custom-rule labels from the older teacher corpus are excluded. The shared
starting checkpoint itself already has older teacher pretraining; disclose that
starting point when interpreting subsequent challenge generalization.

The launcher prints its exact login hostname and SSH forwarding command. Keep
the dashboard host and tunnel destination the same. For example, on your PC,
using an available local port:

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 18775:127.0.0.1:8775 jb2154@YOUR_PRINTED_LOGIN_HOST
```

Open http://localhost:18775. If a local port is occupied, choose another local
number; retain the server port 8775 on the right side. The dashboard has links
to foundation imitation curves, RL runs, and frozen confirmation reports.

## Stages and budgets

This opt-in strategy submits 20 jobs. The legacy strategy remains available for
reproducing earlier runs and is not the command above.

1. CUDA preflight, including both spawned-worker search variants and the new
   foundation/curriculum tests. Failure blocks all later stages.
2. One shared supervised foundation, an eight-hour allocation. Generate up to
   8,192 engine-labelled positions with at least 2,048 new positions required,
   using 100,000 nodes and a five-second limit per labelled position. Generation
   is limited to four hours; fitting to two hours, 50 epochs, or five epochs
   without reserved-objective improvement. CPU engine generation uses two
   threads; the neural optimizer uses the allocated GPU. Actual counts, engine
   identity/hash, depth, node settings and corpus provenance are saved. If the
   minimum corpus cannot be generated, or reserved imitation does not improve,
   stop rather than claiming a successful foundation.
3. Ordinary-chess RL for both variants, each at most eight active hours or
   1,024 training attempts, in a ten-hour allocation. Both start from the same
   selected foundation. Retain the pre-RL `initial.pt` for comparison. The
   optimizer is capped at 64 updates of batch size 128 per frozen round of eight
   games. Calibration and playing checks run every 128 attempts. Existing
   outcome, coverage and numerical guards remain; a continuously closed value
   gate stops after 512 attempts. Learning qualification still requires two
   adequate improving checks and actual positive-blend self-play.
4. Separate frozen confirmation for each ordinary arm. Both must qualify before
   small Core starts. Each confirmation has a ten-hour cooperative budget in a
   twelve-hour allocation, eight workers, and 100 color pairs per condition for
   each of three matchups: candidate versus pre-RL parent, candidate versus
   heuristic, and pre-RL parent versus heuristic. Ordinary chess uses shared,
   seeded legal openings. Challenge pairs retain their complete rule monitors
   and full-board starts. These are development checks, not final test matches.
5. Small-Core RL and confirmation for both variants. Each arm transfers its
   own selected ordinary checkpoint, with new optimizer, replay, calibration and
   stopping counters. Both small-Core confirmations must qualify before full Core.
6. Full-Core RL, up to 72 cumulative active hours per variant in the existing
   four slices. Start each arm from its selected small-Core checkpoint. Further
   slices restore that arm's complete resume state. Run final development
   confirmation after the last slice, including when an early-stopped endpoint
   is forwarded through skipped slices.

Teacher generation, development checks, queue time and confirmation matches
are additional work; the number of self-play attempts is not the total games
played by this workflow. Allocations may serialize under the account node limit.
Resource directives omit explicit CPU counts, as required by this cluster.

## What actually learns

The foundation minimizes supervised move-distribution and value-estimate losses.
It records `rl_verified: false` and `playing_strength_validated: false` even if
teacher imitation improves. Its estimates never become completed-game labels.

RL policy targets are self-play MCTS visits. RL value targets are actual terminal
actor-perspective outcomes. Unfinished games can supply policy targets but never
invented value outcomes. The value gate remains unchanged: the complete learned
evaluator must beat heuristic and zero predictors on fresh calibration before
its value influences search. A larger search blend is not itself a strength result.

Ordinary-chess training mixes full-board starts with later positions from the
training-only engine episodes. It starts from the sparsest quarter of the
available pool and progressively exposes all positions. Curriculum histories
are legally replayed from their original FEN, preserving repetition history and
producing replayable PGNs. No engine moves or labels are injected during RL.
Custom challenge trajectories always start with the full board and full monitor
history. The same ordinary-chess mixture remains present during Core training.

Scope transitions retain weights but reset local learning/evaluation state;
MCTS and hybrid never inherit each other's learned weights. Full-Core slices
preserve optimizer, replay, RNG, calibration, curriculum hash and stopping state.
Changing a curriculum file after checkpointing makes continuation fail clearly.

## What counts as evidence

Adaptive playing checks select the checkpoint. Confirmation uses a frozen
checkpoint, its pre-RL parent, new seeds, both colors, and the same search
backend/time limit for candidate and parent. Against the heuristic, compare
both parent and candidate under the same settings. The heuristic opponent uses
plain heuristic MCTS. The initial default is 0.1 seconds per move, at most 1,024
additional plies and 300 seconds per game; completed work is logged.

The confirmation reports per-condition results and separate ordinary/challenge
flags. It uses conservative pair-level Hoeffding intervals, corrected separately
across scope metrics and per-condition diagnostics. Each applicable scope requires
complete outcomes, at least 30 pairs, and a candidate-versus-parent score lower
bound above 50%, with conditions weighted equally. The observed mean score
against the heuristic must not decrease overall or regress by more than five
points in any condition. Those mean checks are guardrails, not proof of heuristic
improvement: that claim requires its reported difference lower bound above zero.
An already-solved condition need not improve further. Unresolved games remain unresolved; they are not draws
or losses for this analysis. Constant results still have nonzero uncertainty.

These are intentionally demanding progression checks. Failure can mean weak
performance, insufficient coverage, or insufficient evidence; read the report.
They are not an Elo rating, a claim about all chess positions, or an independent
final test. Repeated deterministic challenge starts particularly limit what
repeating seeds can establish. Full-Core test challenges remain untouched for
evaluation after selection, and their results must be reported separately.

To attribute improvement to RL, compare the post-RL checkpoint with `initial.pt`,
not just the earlier weak bootstrap. To claim improvement both with and without
challenges, require evidence in both scope reports and confirm on separate final
evaluation data. A training-loss decrease or a change in weights is insufficient.

## Saved evidence and stopping

If an earlier foundation run stopped at the first 128-position update with
`FileExistsError` for `progress.json`, that was a status-writing bug: an existing
live report was passed to a create-only writer. Progress updates now use atomic
replacement; completed corpus and manifest outputs remain create-only. Pull the
fix and submit a fresh sequence so it snapshots the corrected source. Preserve
the failed sequence. The regression check generates a corpus through both the
128- and 256-position updates and runs during remote preflight.

Foundation outputs include `initial.pt`, `last.pt`, selected `best.pt`, the
numeric teacher corpus and manifest, `history.json`, `metrics.csv`, configuration,
summary, and live progress. The dashboard plots validation policy KL and value
MSE; all imitation results are labelled as supervised diagnostics.

RL saves its existing checkpoints, actual-game PGNs/JSONL, gradients and target
diagnostics, development losses, playing scores, CSV, and final PNG/PDF/SVG plots.
Every curriculum game records its training start ply. Confirmation saves all
games and PGNs plus per-condition intervals, scope flags, seeds, frozen checkpoint
paths and search settings. No confirmation game supplies training labels.

To cancel this new whole sequence, use the manifest printed by its launcher:

```bash
"$PYTHON_BIN" -B -m chess_app.mcts.learning_pipeline cancel --pipeline /printed/pipeline/directory
```

The command prevents queued progression and preserves existing artifacts. A
cancelled run is not qualified by a successful process exit or imitation result.
