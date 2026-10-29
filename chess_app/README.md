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

Current challenge state is intentionally turn-local. Objective rules, natural
language conversion, reward machines, and UI code are not part of this version.

An optional [masked-PPO agent and training setup](rl/README.md) is available in
`chess_app/rl/`. Install its separate requirements to train, evaluate, or load a
policy. Snapshots now also include parsed rules and replayable move history;
existing five-argument snapshot construction remains supported.
