# Challenge-aware PPO

This is the first trainable agent: `sb3-contrib` MaskablePPO, a small board CNN,
a grammar encoder, and a single-learner Gymnasium environment wrapping
`ChessGame`. It trains against a seeded random or one-ply material opponent.
Observation schema v3 includes each independent Grammar v1.1.0 Reward Machine's
family, status, and structural progress. The default challenge is **do not move
your queen**.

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
| `achieve_capture` | SELF must capture before the game ends |
| `capture_within_20` | SELF must capture within 20 plies |
| `pawn_then_knight` | SELF must move a pawn and then a knight |
| `castle_before_check` | SELF must castle before giving check |
| `answer_capture` | Answer each opponent capture with a capture |

Repeat `--challenge` to sample uniformly from several challenges each episode.
Use `--color white`, `--color black`, or the default `--color random`.

```powershell
python -m chess_app.rl.train --challenge no_queen --challenge no_castling --opponent material --timesteps 100000 --output runs/multiple
```

Use `--rules-file path/to/custom.grammar` for your own canonical `CHALLENGE(...)`.
Each file is one challenge, named after the filename without its
extension. Files and presets may be combined. Multiple rules within a file all
apply together; file names and selected preset names must be unique. A future
NLP translator can supply the same rules through `ChallengeSpec(name, text)`.

Rules are parsed and type-checked before training. Unsupported functions are
rejected. Grammar is serialized with canonical whitespace into at most 512 ASCII
bytes; longer challenges are rejected, never truncated. Names are labels for
logging; the policy receives the grammar itself, not a challenge ID. PPO supports
at most eight independent top-level rules and rejects larger challenges rather
than silently dropping monitor state.

For the checkpoint automatically offered by the website, train into the default
deployment directory:

```powershell
.\.venv\Scripts\python.exe -m chess_app.rl.train `
  --challenge no_queen --challenge no_castling --challenge achieve_capture `
  --challenge capture_within_20 --challenge pawn_then_knight `
  --opponent material --color random --timesteps 100000 `
  --n-steps 512 --batch-size 256 --n-epochs 4 --gamma 0.995 `
  --progress-reward-scale 0.05 --eval-every 10000 --checkpoint-every 10000 `
  --eval-episodes 20 --device cuda --seed 2026 --output runs/web-ppo-v1
```

Every output directory must be new. Use another directory name for another run,
then set `CHESS_PPO_MODEL` to its `final_model.zip` before starting the website.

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
- `features.py` combines a board CNN, ordered byte-level grammar features,
  metadata, and a shared per-rule Reward Machine encoder. It is an initial task
  encoder; compositional generalization is an experimental question, not a guarantee.
- `env.py` supplies the authoritative mask and rewards: win `+1`, loss `-1`, draw
  `0`. Optional potential-based structural progress shaping defaults to `0.05`;
  use `--progress-reward-scale 0` to disable it. Triggered and recurring rules
  are deliberately not shaped. Correctness always comes from deterministic
  Reward Machine transitions, never from shaping. Opponents retain all ordinary
  legal moves, including moves triggering SELF's failure.
- Empty compliant masks cause challenge losses through `ChessGame`. Setups
  that terminate before the first learner decision are rejected during reset
  with a descriptive error; they are not silently resampled. Use another FEN,
  challenge, or learner color. Both colors are probed before training starts.
- An external `--max-steps` cutoff is a truncation, so PPO can bootstrap its
  value estimate. Natural endings take precedence over this cutoff. Neither
  side claims optional threefold/50-move draws; automatic chess draws remain.
- A caller submitting a masked-out action gets an `invalid_action` terminal
  loss without changing the board. Correct masked PPO should never do this.
- Checkpoints carry action/observation schema versions. Schema v3 is incompatible
  with older PPO checkpoints and requires retraining. Adding rules within the
  fixed eight-slot limit does not change observation shapes.

## Website deployment

Start the website normally and select **Reward-machine PPO** for the challenged
color. The default checkpoint is `runs/web-ppo-v1/final_model.zip`. To deploy a
different compatible checkpoint in PowerShell:

```powershell
$env:CHESS_PPO_MODEL = "runs/my-run/final_model.zip"
$env:CHESS_PPO_DEVICE = "cuda"  # optional; CPU is the web default
.\run_website.cmd
```

The checkpoint is loaded lazily on first use and cached. The API rejects PPO on
the unchallenged side and reports missing or incompatible checkpoints clearly.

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
