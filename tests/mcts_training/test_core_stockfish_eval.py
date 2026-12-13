from pathlib import Path
from types import SimpleNamespace

import chess
import torch

from chess_app.core import TerminationReason
from chess_app.mcts_training.core_stockfish_eval import StockfishOpponent, make_plan, schedule
from chess_app.mcts_training.ladder import file_hash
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


def test_policy_only_matches_full_test_schedule_without_loading_residuals(tmp_path, monkeypatch):
    class Engine:
        id = {"name": "Stockfish fixture"}
        options = {"UCI_Elo": SimpleNamespace(min=1320, max=3190)}

        def configure(self, options):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda *_args, **_kwargs: Engine())
    for name in ("nnue", "stockfish", "rm-initial.pt", "rm-final.pt"):
        (tmp_path / name).write_text(name)
    torch.save({}, tmp_path / "initial.pt")
    torch.save({"metadata": {"rm_residual_sha256": file_hash(tmp_path / "rm-final.pt")}}, tmp_path / "final.pt")
    args = SimpleNamespace(registry=Path("data/registry"), mode="candidate-only", policy_only=False,
                           nnue=tmp_path / "nnue", stockfish=tmp_path / "stockfish", run=tmp_path, trained="final",
                           nodes=5000, simulations=256, game_seconds=900, max_plies=1536, pairs=1, seed=50)
    full_plan = make_plan(args)
    assert all(candidate["residual"] for candidate in full_plan["candidates"])
    # The checkpoint can still advertise its original sidecar. The diagnostic never opens either one.
    (tmp_path / "rm-final.pt").write_text("Unusable residual")
    args.policy_only = True
    diagnostic = make_plan(args)
    assert all(candidate["residual"] is None for candidate in diagnostic["candidates"])
    assert all(not name.endswith(("rm-final.pt", "rm-initial.pt")) for name in diagnostic["input_hashes"])

    def setups(plan):
        return [(game_id, condition["name"], candidate["policy"], rung, color, seed, options)
                for game_id, _, condition, candidate, rung, _, color, seed, options in schedule(plan)
                if condition["split"] == "test"]

    assert setups(diagnostic) == setups(full_plan)
    assert len(setups(diagnostic)) == 240
    args.uci_elo_only = True
    short_plan = make_plan(args)
    short_setups = [(game_id, name, policy, rung["label"], color, seed, options)
                    for game_id, name, policy, rung, color, seed, options in setups(short_plan)]
    assert short_setups == [(game_id, name, policy, rung["label"], color, seed, options)
                            for game_id, name, policy, rung, color, seed, options in setups(diagnostic)
                            if rung["p"] == 1.]
    assert len(short_setups) == 120
