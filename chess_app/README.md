# Chess backend

The `chess_app` package is independent of UI and data collection. Challenges
are newline-separated formal rules, parsed and type-checked before play.

```python
import chess

from chess_app.agents import RandomAgent
from chess_app.core import ChessGame

game = ChessGame(
    "CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))",
    challenged_color=chess.WHITE,
)
white = RandomAgent()
black = RandomAgent()

while not game.is_over:
    agent = white if game.snapshot().turn == chess.WHITE else black
    game.submit_move(agent.choose_move(game.snapshot()))

print(game.result)
```

Human frontends should display `game.snapshot()` and pass a selected UCI move
to `game.submit_move()`. Snapshots contain both standard legal moves and
challenge-compliant moves; a UI may still allow a human to attempt any standard
legal move. The controller remains authoritative and turns a forbidden attempt
into a loss.

Public grammar helpers are exported by `chess_app.grammar`: `parse_rule`,
`parse_challenge`, `validate_rule`, `validate_challenge`, evaluation helpers,
and `compliant_legal_moves`. `ChessGame.claim_draw()` handles claimable 50-move
and threefold draws. Automatic terminal states are resolved on construction and
after each committed move.

The controller tracks challenge progress and move history through reward
machines, including temporal rules and objectives checked at game end.
See the [grammar guide](../docs/GRAMMAR_V1_1.md) for the rule semantics.

## Train the MCTS agent

From the repository root, select the registered Core release with `--dataset Core`:

```powershell
python -B -m chess_app.mcts.full_game train --dataset Core --learn-value --parent artifacts/mcts/remote-bootstrap-v1/final.pt --output runs/core --device cpu
```

Use a new output directory for each run. Omit `--learn-value` for policy-only
training. On Slurm, submit the existing launcher with
`sbatch --export=ALL,MCTS_DATASET=Core scripts/train_mcts_full_games.slurm`
and your site's account and partition options. The
[MCTS workflow guide](mcts/README.md#registered-full-game-training) covers
dependencies, checkpoints, resume, split evaluation, and the historical
`--manifest` option.

An optional [masked-PPO agent and training setup](rl/README.md) is available in
`chess_app/rl/`. Install its separate requirements to train, evaluate, or load a
policy. Snapshots now also include parsed rules and replayable move history;
existing five-argument snapshot construction remains supported.
