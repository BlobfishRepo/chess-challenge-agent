from types import SimpleNamespace

import chess

from chess_app.core import TerminationReason
from chess_app.mcts_training.core_stockfish_eval import StockfishOpponent, schedule
from chess_app.mcts_training.mirrored_game import MirroredChallengeGame
from chess_app.mcts_training.state import clone_game
from chess_app.rl.challenges import PRESETS


def test_mirrored_search_filters_the_opponent_and_preserves_both_monitors():
    game = MirroredChallengeGame(PRESETS["no_queen"], chess.WHITE)
    game.submit_move("e2e4")
    game.submit_move("e7e5")
    clone = clone_game(game)
    clone.submit_move("g1f3")
    assert "d8h4" in clone.snapshot().legal_moves
    assert "d8h4" not in clone.snapshot().compliant_moves
    result = clone.submit_move("d8h4")
    assert not result.committed and result.result.winner == chess.WHITE
    assert result.result.reason == TerminationReason.CHALLENGE_VIOLATION
    assert clone.rule_losers == ("opponent",)
    assert len(game.history) == 2 and not game.is_over


def test_opponent_events_can_still_fail_the_other_sides_rule():
    game = MirroredChallengeGame(PRESETS["opponent_no_check"], chess.BLACK,
                                 "4k3/8/8/8/8/8/3Q4/K7 w - - 0 1")
    assert "d2e2" in game.snapshot().compliant_moves
    result = game.submit_move("d2e2")
    assert result.committed and result.result.winner == chess.WHITE
    assert game.rule_losers == ("candidate",)


def test_stockfish_and_random_branch_share_the_compliant_move_pool():
    game = MirroredChallengeGame(PRESETS["no_queen"], chess.BLACK)
    for move in ("e2e4", "e7e5", "g1f3"):
        game.submit_move(move)
    state = game.snapshot()

    class Engine:
        def play(self, board, limit, *, root_moves, game):
            assert len(board.move_stack) == 3 and limit.nodes == 5000 and game is not None
            assert {move.uci() for move in root_moves} == set(state.compliant_moves)
            return SimpleNamespace(move=root_moves[0])

    engine_move = StockfishOpponent(Engine(), 5000, 1., 37).choose_move(state)
    random_move = StockfishOpponent(None, 5000, 0., 37).choose_move(state)
    assert engine_move in state.compliant_moves and random_move in state.compliant_moves
    assert random_move == StockfishOpponent(None, 5000, 0., 37).choose_move(state)


def test_schedule_matches_colors_and_checkpoints_on_the_same_seed():
    plan = {"pairs": 2, "conditions": [{"split": "train"}, {"split": "validation"}], "mode": "both-constrained",
            "seed": 50, "rungs": [{"label": "1320"}], "options": {},
            "candidates": [{"label": "Initial"}, {"label": "Trained"}]}
    tasks = list(schedule(plan))
    assert len({task[0] for task in tasks}) == len(tasks) == 16
    assert [(task[3]["label"], task[6], task[7]) for task in tasks[:4]] == [
        ("Initial", chess.WHITE, 50), ("Initial", chess.BLACK, 50),
        ("Trained", chess.WHITE, 50), ("Trained", chess.BLACK, 50),
    ]
