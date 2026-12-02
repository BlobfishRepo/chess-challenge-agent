# Reward-machine MCTS experiments

For the selected architecture and direct full-Core training, use
[policy and RM-residual training with frozen NNUE](../../docs/CORE_RM_RESIDUAL_TRAINING.md).
It keeps RM and MCTS, trains the policy and a zero-start RM correction, and
freezes NNUE and the unused legacy critic. The older launchers below remain available.

For the matched, resumable **Core self-play RL** experiments (neural MCTS and
alpha-beta-assisted neural MCTS), use the
[extensive remote training guide](../../docs/CORE_EXTENSIVE_REMOTE_TRAINING.md).
It includes eight-worker collection, ordinary-chess weighting, development-only
stopping, GPU preflight, continuation, live dashboards and final figure exports.

This is a separate chess-playing pipeline. It does not replace `chess_app.rl`
(PPO), the web agent, or `scripts/train_nlp_local.ps1` (language-to-grammar
training). Its checkpoints use a different, validated format.

## Registered full-game training

Select Core by name or ID. Repeat `--dataset` to combine releases; the loader
rejects root or grammar overlap across splits. It samples each distinct
canonical grammar once per split and records all pinned source examples.
No language model is needed. Core has 50 training, 10 validation and 10 test
challenges. Ordinary chess is a separate condition in each schedule.

```powershell
python -B -m chess_app.mcts.full_game train --dataset Core --learn-value --parent artifacts/mcts/remote-bootstrap-v1/final.pt --output runs/core --device cpu
python -B -m chess_app.mcts.full_game evaluate --run runs/core --split train --output runs/core-train-eval --device cpu
python -B -m chess_app.mcts.full_game evaluate --run runs/core --split validation --output runs/core-validation-eval --device cpu
python -B -m chess_app.mcts.full_game evaluate --run runs/core --split test --output runs/core-test-eval --device cpu
```

Training uses only training challenges. The scheduled value-development games
use validation challenges. Evaluation defaults to test for a registered run
and uses the schedule saved with that run. Pass `--dataset Core` and a new
output directory to evaluate a historical full-game run on Core. To evaluate
an alternate checkpoint, pass `--checkpoint`, a new output directory, and a
fresh `--seed`. Without a full-game run directory, use
`python -B -m chess_app.mcts evaluate --dataset Core --split test --agent neural --model checkpoint.pt --games 22 --output runs/core-test.json`.
Use 102 games for train or 22 for validation to cover one color pair per
condition, including ordinary chess.

The full-game `--parent` path starts a fresh optimizer from a compatible
heuristic-value knowledge-policy checkpoint. Generic continuation still uses
`python -B -m chess_app.mcts train --dataset Core --curriculum games --resume runs/source/final.pt --output runs/core-resume`;
its original suite and any resumable optimizer state are still required or
restored as before. Registered generic runs exclude unscoped external replay,
including inherited teacher replay. Full-game proof replay only uses frozen
proofs with a grammar in the registered training split. If no proofs match a
new release, use `--auxiliary-fraction 0`.

The local PowerShell wrapper accepts
`-Dataset Core -Curriculum games -TrainOnly`. For Rutgers, use
`sbatch --export=ALL,MCTS_DATASET=Core scripts/train_mcts_full_games.slurm`;
retain any account/partition arguments required at your site. Evaluation
launchers accept `MCTS_FULL_RUN`, optional `MCTS_DATASET`, `MCTS_EVAL_SPLIT`,
and `MCTS_EVAL_OUTPUT`. Legacy runs can continue to use their pinned
`--manifest`. Existing checkpoint schemas are unchanged. Current evaluation
uses main's rules, including failure when a SEQUENCE is incomplete at game end.

### Parallel games between updates

Full-game training accepts `--game-workers 8 --games-per-iteration 8`. Eight
spawned processes collect games using the same frozen policy and value-search
blend. After all eight return, the parent updates the network and checks the
development gate. The next round receives the new weights and blend. Only the
parent writes replay, PGNs and checkpoints; results enter replay in schedule
order, with the existing challenge/color sequence and per-game seeds.

Worker count and games per update are independent: eight workers with sixteen
games per iteration collect sixteen games before updating. Worker count alone
does not increase games per update. The direct CLI keeps its original defaults
of one worker and two games per update. The Slurm launcher now defaults to eight
workers and eight games per update, controlled by `MCTS_GAME_WORKERS` and
`MCTS_GAMES_PER_UPDATE`. Set those to `1` and `2` for the earlier schedule.

Each worker uses one PyTorch CPU thread and its own inference model on `--device`.
GPU inference is per worker, with separate CUDA contexts; requests are not batched
across games. Allocate CPU and host/GPU memory for the worker count and benchmark
throughput on the intended node. Eight workers do not guarantee eightfold speedup.
Processes persist across rounds, and a round waits for its slowest game. Game and
run deadlines still apply, with cooperative stops checked between searches.

Parallel collection requires `--novelty-weight 0`, the default: the optional
shared novelty ledger remains sequential. Held-out cohort generation and final
evaluation remain sequential. Round reports distinguish collection wall time
(`phase_seconds.self_play`, including worker setup/transfer) from summed game
time (`phase_seconds.self_play_game_seconds`). Cutoffs still carry no value label.

For the optional short multi-policy rollout, reward-audit and training-novelty
experiment, see [MCTS_EXPLORATION_TRIAL.md](../../docs/MCTS_EXPLORATION_TRIAL.md).
Use short trials while new data are pending; all new search advice is off by default.

## Setup

For a Linux GPU server, see [the remote training guide](../../docs/MCTS_REMOTE_TRAINING.md).
It includes branch checkout, a portable trained bootstrap, GPU checks, a smoke
run, longer training, resuming, and validation without the Windows runtime.

Use the existing virtual environment if its dependencies are available. Do not
recreate it or overwrite existing checkpoints. Otherwise install the optional
dependencies in an environment of your choice:

```powershell
.\.venv\Scripts\python.exe -m pip install -r chess_app/mcts/requirements.txt
```

CPU works for diagnostics. `--device cuda` needs a CUDA-enabled PyTorch build;
having an NVIDIA GPU alone does not enable CUDA. Simulation and rule evaluation
remain Python/CPU work. Benchmark before committing to a larger run.

Training can split devices with `--device cuda --inference-device cpu` (PowerShell:
`-Device cuda -InferenceDevice cpu`). Optimization runs on the GPU; each iteration
copies the current weights to CPU for sequential MCTS and policy diagnostics.
This can help small networks when individual GPU calls cost more than CPU inference.
Checkpoints still contain the optimized model and optimizer state.

## Neural evaluator with a heuristic foundation

The optional `SpatialKnowledgePolicyValueNet` keeps the existing heuristic as a fixed
foundation. Zero-initialized heads learn bounded corrections:

```
policy(a) ∝ heuristic_policy(a) × exp(tanh(neural_move_correction(a)))
value = tanh(atanh(heuristic_value) + 0.25 × tanh(neural_value_correction))
```

The board CNN, grammar encoder, and ordered reward-machine encoder condition a
shared scorer over 16 chess features per legal move. This shares knowledge about
captures, attacks, defenses, promotions, checks, and positioning across squares.
The scorer also receives learned source/destination square embeddings and local
CNN features from both squares, so similar move features remain bound to the
actual candidate move and board location.
Initially the evaluator and seeded MCTS visits exactly match the heuristic.
Exact reward-machine history and terminal adjudication remain in the simulator.
These are learned corrections, not a guarantee of improved play.

Generate a new teacher corpus, then train the correction network:

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts.pretrain `
  --output artifacts/mcts/teacher-new --generate-only --positions 1024 --simulations 64
.\.venv\Scripts\python.exe -B -m chess_app.mcts.pretrain `
  --output artifacts/mcts/knowledge-new --corpus artifacts/mcts/teacher-new/teacher.npz `
  --suite artifacts/mcts/teacher-new/positions.json --epochs 24
```

Corpora use episode-disjoint game positions, symmetry-disjoint tactics, and
remove repeated observation groups across splits. `--reserve-manifest` preserves
earlier train/validation assignments when expanding a corpus. Teacher position
values are explicitly labelled search estimates, not real game outcomes. The
selected checkpoint minimizes reserved-set teacher KL + value MSE; this alone
does not establish chess strength. Evaluate standard and challenge games too.

`--policy-scale` and `--value-scale` in pretraining control how far learned
corrections can move the fixed foundation; both settings persist in checkpoints.
A value scale of zero keeps the heuristic value estimate while still learning
move guidance. `--policy-temperature 0.25` sharpens teacher visit targets and
writes a separate numeric replay corpus; the original teacher data stays intact.
These are development hyperparameters and must be checked in actual matches.

Resume with `train --resume .../final.pt` or PowerShell `-Resume .../final.pt`.
The saved training-only teacher corpus is inherited and replayed alongside new
terminal self-play examples. Validation examples never enter optimization.
GPU optimization with `--device cuda --inference-device cpu` is also supported;
the current isolated CUDA runtime can be selected through PYTHONPATH without
modifying the existing virtual environment. Spatial residual checkpoints use
schema v3; earlier residual v2 and plain neural v1 checkpoints continue to load.

## Original bounded pipeline

For the next learning pilot, use the **short curriculum** with training only:

```powershell
.\scripts\train_mcts_local.ps1 -Output artifacts/mcts/short-v1 `
  -Curriculum short -TrainOnly -Iterations 3 -GamesPerIteration 32 `
  -Simulations 16 -Epochs 8 -MaxPlies 4 -MaxGameSeconds 10 -Seed 2027
```

This generates verified king/rook or king/queen endings from the training split:
two-ply defender-to-move endings with an unavoidable mate next turn, and
attacker-to-move endings with a proven three-ply winning plan. The latter use
`WITHIN(4,AND(EQ(ACTOR(T),SELF),CHECKMATE(T)))`. Successful plans end in real
checkmate; unsuccessful plans end under the existing reward machine by ply
four. Neither a wall-time cutoff nor a made-up draw supplies a value label.
Multi-turn play therefore supplies both winning and losing state targets.

The generated tasks are saved in `short_tasks.json`. Their source families
belong to the training split; starting/proven-line positions cannot match held-out
mate groups. If actual play reaches a held-out mate group by another route,
the complete episode is discarded with `cutoff: held_out_overlap`. This is an
initial curriculum, not a comprehensive endgame dataset or proof of chess strength.
Custom `--fen` and nonstandard `--challenge` / rule files are rejected in this
mode because the curriculum supplies its own positions and rules.

Check the training signal before increasing the run:

```powershell
$shortReport = Get-Content artifacts/mcts/short-v1/summary.json -Raw | ConvertFrom-Json
$shortReport.training_signal | ConvertTo-Json -Depth 4
```

Look for most episodes finishing, `completed_short_games` increasing, and both
`value_targets.win` and `value_targets.loss` above zero. `completed_full_games`
will remain zero in this curriculum; full starting-position chess is a later
validation target. The default first iteration uses heuristic MCTS; subsequent
iterations use neural MCTS. `-BootstrapIterations` controls this warm start.
`-TrainOnly` avoids automatically launching lengthy standard-chess matches.

Once this pilot produces useful outcomes, evaluate its checkpoint with the same
settings used for the saved heuristic baseline:

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts validate `
  --agent neural --model artifacts/mcts/short-v1/final.pt `
  --suite artifacts/mcts/short-v1/positions.json --simulations 16 `
  --games 40 --max-plies 160 --max-game-seconds 15 `
  --output artifacts/mcts/short-v1/validation.json
```

Compare that report with
`artifacts/mcts/pilot-20261113-v2/heuristic-strength-validation.json`.
A useful training signal alone does not clear the strength gate. Continue to
larger training only after independent validation improves; these reused seeds
remain development diagnostics. Use a new output name for every run/report.

Every output directory must be **new**. Example wiring/learning experiment:

```powershell
.\scripts\train_mcts_local.ps1 -Output artifacts/mcts/my-pilot `
  -Iterations 3 -GamesPerIteration 16 -Simulations 16 -Epochs 12 `
  -EvalGames 4 -MaxPlies 80 -MaxGameSeconds 10 -Curriculum mixed `
  -Challenge standard,no_queen,capture_within_20,pawn_then_knight
```

The pipeline records data provenance and throughput, trains a fresh network,
then evaluates neural MCTS against random and one-ply material opponents in
both colors. It also plays the explicitly requested challenges. This small
example **cannot pass** the strength gate: four games per opponent are a
diagnostic, not convincing evidence. A failed gate returns exit code 2 and
leaves all evidence available. It never starts a larger training run.

The equivalent Python interface is:

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts pipeline `
  --output artifacts/mcts/my-other-pilot --iterations 3 --games-per-iteration 16 `
  --simulations 16 --epochs 12 --games 4 --max-plies 80 `
  --max-game-seconds 10 `
  --challenge standard --challenge no_queen --challenge capture_within_20
```

For a training-only mate diagnostic, use `train --curriculum mates`. For
full-game-only experience, use `train --curriculum games`. Defaults use 100
verified synthetic positions, split 80/20 by geometric/color symmetry group.
Only the training split generates experience. Validation is observed during
development, so it is not an untouched final test.

## What learns

Each state includes the board, side to move, fixed challenged color, canonical
grammar bytes, ordered reward-machine slots, and chess metadata. A small CNN
with policy and value heads supplies legal-move priors and a side-to-move value.
There is no dependency on Stable Baselines for this network.

The first iteration uses a transparent heuristic-MCTS teacher to bootstrap.
Subsequent iterations use the network's own MCTS for both players. Set
`--bootstrap-iterations 0` to start entirely from neural self-play. Teacher
experience is labeled in every game record; this is not presented as learning
from scratch without chess heuristics.

Search visit distributions train the policy head with masked cross entropy;
actual terminal outcomes train the value head with squared error. Opponent
states receive the opposite outcome label. Rewards are win +1, loss -1, and
draw 0, with challenge failures resolved by the existing game controller.
There is no additional shaping or sum of per-rule completion bonuses.

`mixed` uses three mate-start games followed by one full game in each block of
four. Mate starts always use standard chess. Full games cycle through the
selected grammar challenges. Completing a safety `SEQUENCE` follows existing
reward-machine semantics; the trainer does not silently turn it into a new
mandatory objective. Longer-horizon challenge games can be much harder to learn.

External ply/wall-time limits are **truncations**, never chess draws. The
default per-game wall-time limit is 60 seconds, checked between complete
searches; one search can exceed that limit. Increase `--max-game-seconds`
explicitly for longer experiments. Unfinished games
are logged but discarded from value/policy training rather than assigned fake
outcomes. If most full games truncate, the run has little full-game training
signal; inspect this before increasing the budget. The mixed curriculum does
not by itself establish challenge mastery.
Summary reports count winning/drawn/losing value targets and completed full
games, so an all-positive mate curriculum cannot masquerade as full-game
learning. A run with zero optimizer updates saves its diagnostics, fails, and
does not publish a `final.pt`.

## Exact search semantics

`state.py` is the only adapter to private `ChessGame` state. It independently
copies board stacks, monitors, and mutable lists. Historical events/immutable
ASTs are shared read-only. Branches retain exact repetition, obligations,
deadlines, and previous-event queries. Snapshot-based agents reconstruct and
verify the complete history, rather than restoring just a FEN. There is no
position-only transposition cache that could merge distinct rule histories.
The simulation subclass stops after finding one compliant move when checking
whether any move exists. Terminal and failure cases delegate to `ChessGame`;
differential tests cover all nine reward-machine families. Public action masks
still enumerate every compliant move.

Only the challenged player is compliance-masked. The opponent keeps every
ordinary legal move, including moves that fail the challenge. Search alternates
individual plies, with negated values at each backup. It never uses the PPO
environment's automatic opponent step. Automatic chess draws are supported;
neither side claims optional threefold/50-move draws.

Both heuristic and neural MCTS scan root moves for exact immediate terminal
wins before allocating visits. That cost is included in timings. Consequently,
high mate-in-one accuracy **with search is not evidence of neural learning**.
Training reports separately measure the network's favorite masked move with
no search or terminal scan. Network observations compress history and monitor
state, as in the existing observation schema; exactness belongs to the
simulator, not the learned value approximation. Current input limits remain
eight rules and 512 grammar bytes, rejected explicitly when exceeded.

## Evaluate before scaling

Use the saved split from the run. Equal simulation budgets allow direct
heuristic-versus-neural search comparisons; check wall time too.

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts validate `
  --agent neural --model artifacts/mcts/my-pilot/training/final.pt `
  --suite artifacts/mcts/my-pilot/training/positions.json `
  --simulations 64 --games 40 --max-plies 240 --max-game-seconds 120 `
  --output artifacts/mcts/my-pilot/larger-validation.json
```

The gate requires at least 20 held-out tactical positions with 90% mate accuracy
and at least 40 standard games against **each** baseline, balanced by color.
At least 80% of games must finish, no candidate may return invalid moves, and a
one-sided 95% Hoeffding score bound must exceed 50% against each baseline. The
bound uses color pairs as observations; truncated games earn zero credit but
are still reported separately from losses/draws. Standard pairs share seeded
random four-ply openings, and evaluation seeds default to 100000, separate from
training. Changing validation settings after inspection is development work;
reserve another position set/seeds for a final independent evaluation.

Requested challenge matches are reported separately. Any challenge failure in
that validation blocks the gate and needs inspection; some challenges may be
unwinnable against an adversarial opponent. This gate is deliberately a minimum
readiness check against weak opponents. Passing is not a human rating,
Stockfish-strength claim, or proof of general chess ability. No external engine
is required or downloaded.

Use `evaluate` for a single match report without a gate. `--agent heuristic`,
`neural`, `policy` (network without search), `random`, `material`, and `ppo`
(with its own PPO `--model`) support comparisons. `--opponent` selects random
or material; repeat `--challenge` / `--rules-file` for explicit challenges.
The existing PPO agent supports only the challenged side and is evaluated in
that role.

The standalone search agent also implements the existing move-selector
interface, without registering or replacing an agent in the website:

```python
import chess
from chess_app.core import ChessGame
from chess_app.mcts import MCTSAgent, SearchConfig

game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CASTLE(T))))", chess.WHITE)
agent = MCTSAgent(SearchConfig(simulations=64), seed=2026)
move = agent.choose_move(game.snapshot())
game.submit_move(move)
```

For a trained evaluator, load `PolicyValueNet` with `network.load_checkpoint`
and pass `network.NeuralEvaluator(model)` as the second `MCTSAgent` argument.
Evaluate that checkpoint before choosing it over the heuristic baseline.

## Artifacts and provenance

The pipeline creates:

- `data_status.json`: registry counts, annotation review status, SHA-256 hashes;
  no canonical data changes or claim of external synchronization.
- `benchmark.json`: measured opening-state search throughput.
- `training/positions.json`: the verified, reusable train/validation split.
- `training/configuration.json`: arguments, grammar, semantics, dependencies.
- `training/experience.jsonl`: games, UCI histories, visit targets, value labels,
  truncations, and search times. Completed traces can be reconstructed exactly.
- `training/initial.pt`, `iteration-*.pt`, `final.pt`: independent checkpoints.
- `training/initial_validation.json`, `iteration-*.json`, `summary.json`:
  losses, update counts, policy-only validation, and completed/truncated games.
- `validation.json`: individual games, tactical decisions, gate and failure reasons.

All writes are create-only. A Python `KeyboardInterrupt` during
collection/optimization saves `interrupted.pt`; forced process termination
may leave only earlier checkpoints. `train --resume path/to/final.pt --output NEW_DIRECTORY`
restores model/optimizer state; replay, games, and random state restart. Keep
the same `--suite` for continued split provenance. By default resume loads
`positions.json` beside the checkpoint, and rejects a split whose fingerprint
differs from its checkpoint. No training/evaluation command
edits `data/` or automatically consumes unreviewed annotation labels. New run
files here are intentionally not added to `.gitignore`; review the generated
checkpoints/experience before deciding how to retain them.

Standalone utilities:

The optional stronger offline teacher labels ordinary chess with a supplied UCI
engine, while retaining exact reward-machine MCTS labels for temporal challenges.
Vanilla Stockfish labels are explicitly rejected for constrained games. Corpus
splits deduplicate boards across grammar and SELF identities, with prior reserved
boards taking precedence. This is separate from canonical `data/` and existing
experiments. Obtain Stockfish from https://stockfishchess.org/download/ and retain
its license/source information with any redistributed binary.

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts.engine_teacher `
  --engine PATH_TO_STOCKFISH.exe --output artifacts/mcts/engine-corpus-NEW `
  --suite PATH_TO_ORIGINAL/positions.json `
  --rm-corpus PATH_TO_ORIGINAL/teacher.npz `
  --rm-manifest PATH_TO_ORIGINAL/teacher-manifest.json --positions 2048

# Use the separate CUDA runtime environment when training on the RTX 4050.
.\.venv\Scripts\python.exe -B -m chess_app.mcts.pretrain `
  --corpus artifacts/mcts/engine-corpus-NEW/teacher.npz `
  --suite artifacts/mcts/engine-corpus-NEW/positions.json `
  --output artifacts/mcts/engine-pilot-NEW --engine-residual --device cuda --epochs 60 --patience 12
```

Engine policy targets are softmaxes of all legal root-move centipawn scores;
value targets are the best line's WDL expectation rescaled to [-1, 1]. They are
supervised estimates rather than recorded game outcomes. New checkpoint v4
retains the spatial v3 architecture and exact zero-correction starting behavior,
with policy/value correction limits 4.0/1.0 to learn larger teacher corrections.
Old checkpoint formats and bounds are unchanged. The playing agent does not
invoke Stockfish. `evaluate_matches(..., opponent_factory=...)` supports direct
MCTS-versus-MCTS development matches without adding product agent choices.
Imitation loss alone cannot authorize promotion: compare completed games,
unfinished games, invalid moves and RM failures with a matched heuristic control.
`--patience` stops unproductive epochs using the reserved imitation objective;
the best reserved checkpoint is retained regardless of the stopping setting.
The search adapter shares frozen rule definitions during monitor copies while
deep-copying all mutable progress and obligations. It inherits the authoritative
transition, preview and finalization logic; the live controller is unchanged.

```powershell
.\.venv\Scripts\python.exe -B -m chess_app.mcts data-status
.\.venv\Scripts\python.exe -B -m chess_app.mcts benchmark `
  --simulations 32 --output artifacts/mcts/benchmark-new.json
```

Tests cover branch isolation, deadline and repetition preservation, distinct
rule histories on equal boards, both colors, opponent-triggered failures,
adversarial value backup, masks, cutoffs, real gradient updates, checkpoints,
resume, and conservative gate behavior. Run with bytecode/cache writing
disabled to preserve existing ignored local files:

```powershell
$mctsTestTemp = Join-Path $env:TEMP ('chess-mcts-tests-' + [guid]::NewGuid().ToString('N'))
.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider --basetemp $mctsTestTemp
```
