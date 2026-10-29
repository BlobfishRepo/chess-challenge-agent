# Challenge-aware PPO

This is the first trainable agent: `sb3-contrib` MaskablePPO, a small board CNN,
a grammar encoder, and a single-learner Gymnasium environment wrapping
`ChessGame`. It trains against a seeded random or one-ply material opponent.
The default challenge is **do not move your queen**. Natural-language translation
and temporal/objective challenges are separate future work.

For the next learning diagnostic, see [the mate-in-one experiment](MATE_IN_ONE.md):
one-decision tasks, a fixed 80/20 position split, and initial/random baselines.

## Install

From the repository root, use a clean Python 3.10+ environment. On Windows with
Anaconda, use a separate virtual environment to avoid conflicts between bundled
OpenMP runtimes. If `.venv` already exists, use that environment or choose a new
environment directory rather than recreating it over an existing environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r chess_app/rl/requirements.txt
```

For the `python` commands below, use `.\.venv\Scripts\python.exe` explicitly,
or activate the environment with `.\.venv\Scripts\Activate.ps1` first.
A PowerShell prompt showing `(base)` normally still selects Anaconda's base
Python. Creating a virtual environment does not activate it automatically.

If training exits with `OMP: Error #15` / duplicate `libiomp5md.dll`, run it with
the isolated environment above. Do not enable `KMP_DUPLICATE_LIB_OK` to suppress
the error; it leaves conflicting runtimes loaded and can cause crashes or
incorrect results. See [Intel's description of the duplicate-runtime error](https://community.intel.com/t5/Intel-oneAPI-Math-Kernel-Library/Windows-libiomp5md-reports-multiple-initialisation/m-p/1361874/highlight/true).

The RL dependencies are optional. Existing random-agent and data-collection code
does not import PyTorch, Gymnasium, or Stable Baselines. Install collection
dependencies separately when running its tooling.

## First training run

Run these commands from the repository root:

```powershell
python -m chess_app.rl.train --timesteps 100000 --output runs/first-agent
```

For a quick wiring check, rather than a meaningful strength experiment:

```powershell
python -m chess_app.rl.train --timesteps 128 --n-steps 64 --batch-size 32 --n-epochs 1 --max-steps 8 --eval-episodes 2 --eval-every 0 --checkpoint-every 0 --output runs/smoke
```

CPU and one PyTorch thread are the defaults for this small network. Use
`--device cuda` if you have a compatible PyTorch GPU installation and have
measured a benefit. `--num-envs` uses several environments in one process;
it is not multiprocessing. Timesteps count **learner decisions**, each normally
followed by an opponent reply. PPO rounds training to complete rollouts of
`num-envs * n-steps`, which must be divisible by `batch-size`.

Each run creates a **new** directory; an existing directory is refused. Its
contents include:

- `configuration.json`: arguments, gold grammar, dependency versions, encoding versions.
- `progress.csv`: PPO losses, episode statistics, and training progress.
- `final_model.zip`: trained weights and model settings.
- `evaluation.json`: final PPO and masked-random baseline results on the same evaluation setup.
- `checkpoints/`: periodic checkpoints, controlled by `--checkpoint-every`.
- `best/best_model.zip` and `eval/evaluations.npz`: periodic mask-aware evaluation,
  controlled by `--eval-every`.

Ctrl+C during training saves `interrupted_model.zip` when a model is available.
Run artifacts under the root `runs/` directory are Git-ignored. No canonical
files under `data/` are read or modified by training.

To continue a checkpoint, select a new output directory and use compatible
settings. The requested timesteps are **additional** decisions. This restores
model/optimizer state, not the exact in-progress games or random-number state.

```powershell
python -m chess_app.rl.train --resume runs/first-agent/final_model.zip --timesteps 100000 --output runs/continued
```

## Challenges and opponents

Built-in names:

| Name | Restriction |
| --- | --- |
| `standard` | Ordinary chess |
| `no_queen` | SELF cannot move its queen |
| `no_castling` | SELF cannot castle |
| `no_captures` | SELF cannot capture |
| `pawn_captures_only` | SELF can capture only with pawns |
| `opponent_no_check` | SELF loses if OPP gives check |

Repeat `--challenge` to sample uniformly from several challenges each episode.
Use `--color white`, `--color black`, or the default `--color random`.

```powershell
python -m chess_app.rl.train --challenge no_queen --challenge no_castling --opponent material --timesteps 100000 --output runs/multiple
```

Use `--rules-file path/to/custom.grammar` for your own newline-separated `FORBID`
rules. Each file is one challenge, named after the filename without its
extension. Files and presets may be combined. Multiple rules within a file all
apply together; file names and selected preset names must be unique. A future
NLP translator can supply the same rules through `ChallengeSpec(name, text)`.

Rules are parsed and type-checked before training. Unsupported functions are
rejected. Grammar is serialized with canonical whitespace into at most 512 ASCII
bytes; longer challenges are rejected, never truncated. Names are labels for
logging; the policy receives the grammar itself, not a challenge ID.

## Evaluate

```powershell
python -m chess_app.rl.evaluate --model runs/first-agent/final_model.zip --episodes 100 --output runs/first-agent/test-results.json
python -m chess_app.rl.evaluate --agent random --episodes 100 --output runs/first-agent/random-results.json
python -m chess_app.rl.evaluate --agent material --episodes 100 --opponent material
```

Supply the same `--challenge` / `--rules-file`, `--opponent`, `--color`, and
`--max-steps` to compare models fairly. Standalone evaluation defaults to
`no_queen`; it does not infer your intended evaluation challenges from a saved
model. Keep final evaluation seeds separate from training and model selection.

Evaluation defaults to alternating White/Black for each challenge, then moves
to the next challenge. Choose at least `2 * number_of_challenges` episodes to
cover every challenge in both colors. Reports include per-game seeds, color,
challenge, termination reason, opponent-triggered failures, and per-challenge
summaries. Truncations are **not** counted as draws. Score is calculated only
over completed games, and completion/truncation counts are reported alongside it.
New JSON output files are created exclusively; existing reports are refused.

The short example only establishes that training works. It does not establish
playing strength. Compare against both baselines over longer games and multiple
training seeds before claiming improvement.

## Watch the trained agent play

The console viewer loads a saved model, prints the board after each individual
turn, and identifies the moves in SAN and UCI notation. Uppercase pieces are
White; lowercase pieces are Black. It does not train or change the checkpoint.

```powershell
python -u -m chess_app.rl.play --model runs/first-agent/final_model.zip --challenge no_queen --step
python -u -m chess_app.rl.play --model runs/first-agent/final_model.zip --challenge no_queen --delay 0.5 --color black
```

With `--step`, press Enter for each following turn. Without it, `--delay`
controls automatic playback. Set `--opponent material` for the other baseline;
use `--sample` to sample moves from the policy rather than always choosing its
favorite. Use the same challenge you trained/evaluated on for an initial check.
The viewer accepts `--rules-file` for a custom challenge and `--max-plies` for a
viewing cutoff. A cutoff leaves the game unfinished and is not called a draw.

## Use the trained agent in a game

```python
import chess
from chess_app.agents import RandomAgent
from chess_app.agents.ppo_agent import PPOAgent
from chess_app.core import ChessGame

game = ChessGame(
    "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), EQ(TYPE(MAN(T)), QUEEN))))",
    challenged_color=chess.WHITE,
)
agent = PPOAgent.load("runs/first-agent/final_model.zip")
opponent = RandomAgent()
while not game.is_over:
    state = game.snapshot()
    player = agent if state.turn == game.challenged_color else opponent
    game.submit_move(player.choose_move(state))
print(game.result)
```

`PPOAgent` plays SELF. It supplies the current mask on every prediction, returns
a UCI move, and checks that the prediction belongs to the allowed moves.

## Semantics and extension points

- `encoding.py` defines a fixed 4,672-action layout in absolute White-oriented
  coordinates, including castling, en passant, and all promotions. Action IDs
  never depend on the current list of legal moves.
- `observations.py` provides 12 piece planes plus an en-passant plane; metadata
  includes turn, SELF color, castling rights, clocks, and repetition indicators.
  Snapshots preserve the original FEN and complete move sequence so enforcement
  retains exact repetition history. The policy receives only repetition
  summaries, not the complete historical position-count map.
- `features.py` combines a board CNN, ordered byte-level grammar features, and
  metadata. It is an initial task encoder; compositional generalization is an
  experimental question, not a guarantee.
- `env.py` supplies the authoritative mask and rewards: win `+1`, loss `-1`, draw
  `0`, nonterminal `0`. Opponents retain all ordinary legal moves, including
  moves triggering SELF's failure. No reward shaping is used.
- Empty compliant masks cause challenge losses through `ChessGame`. Setups
  that terminate before the first learner decision are rejected during reset
  with a descriptive error; they are not silently resampled. Use another FEN,
  challenge, or learner color. Both colors are probed before training starts.
- An external `--max-steps` cutoff is a truncation, so PPO can bootstrap its
  value estimate. Natural endings take precedence over this cutoff. Neither
  side claims optional threefold/50-move draws; automatic chess draws remain.
- A caller submitting a masked-out action gets an `invalid_action` terminal
  loss without changing the board. Correct masked PPO should never do this.
- Checkpoints carry action/observation schema versions. Changing the schema
  requires an explicit version bump and may require retraining. Adding a rule
  supported by the existing vocabulary does not change action/observation shapes.
  Temporal objectives will require evaluator/monitor state and observation changes.

## Tests

```powershell
python -m pytest tests -q
```

If Windows reports access denied for the shared `pytest-of-*` temp folder, use a
new temp location for this run. Disabling the cache also avoids writing an
existing cache created by another Windows account. Do not reuse the basetemp
path for personal files: pytest manages its contents.

```powershell
$testTemp = Join-Path $env:TEMP ("chess-tests-" + [guid]::NewGuid().ToString("N"))
python -m pytest tests -q -p no:cacheprovider --basetemp $testTemp
```

`tests/test_rl.py` covers action round trips, special moves, grammar conditioning,
history preservation, opponent-triggered failure, no-compliant-move loss, draws,
Black starts, Gymnasium compatibility, reproducible evaluation, and a real small
PPO update with checkpoint save/load/resume. RL tests skip when their optional
dependencies are unavailable.

Algorithm reference: [SB3-Contrib MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html).
