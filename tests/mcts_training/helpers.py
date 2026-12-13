"""Small complete trajectories collected through the isolated training package."""
from types import SimpleNamespace

import chess

from chess_app.core import ChessGame
from chess_app.mcts_training.train import collect_game


def completed_game():
    class Foolsmate:
        novelty = None
        novelty_weight = 0

        def __init__(self):
            self.moves = iter(("f2f3", "e7e5", "g2g4", "d8h4"))

        def search(self, *_args, **_kwargs):
            move = next(self.moves)
            return SimpleNamespace(move=move, policy={move: 1.}, seconds=0.,
                                   value=0., diagnostics={"selected_q": 0.})

    return collect_game(ChessGame("CHALLENGE()", chess.WHITE), Foolsmate(),
                        max_plies=10, seed=123, knowledge=True, keep_cutoff_policy=True)
