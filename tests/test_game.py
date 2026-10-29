import random

import chess
import pytest

from chess_app.agents import RandomAgent
from chess_app.core import ChessGame, TerminationReason


def test_empty_challenge_and_illegal_move():
    game = ChessGame()
    assert len(game.legal_moves()) == len(game.compliant_moves()) == 20
    with pytest.raises(ValueError, match="illegal"):
        game.submit_move("e2e5")


def test_self_violation_is_rejected_but_opponent_violation_is_committed():
    self_game = ChessGame("CHALLENGE(FORBID(CAPTURE(T)))", chess.WHITE, "4k3/8/8/8/8/8/4p3/4K3 w - - 0 1")
    outcome = self_game.submit_move("e1e2")
    assert not outcome.committed and outcome.result.winner == chess.BLACK
    assert self_game.board.piece_at(chess.E2).color == chess.BLACK

    opponent_game = ChessGame("CHALLENGE(FORBID(EQ(ACTOR(T), OPP)))", chess.WHITE)
    opponent_game.submit_move("e2e4")
    outcome = opponent_game.submit_move("e7e5")
    assert outcome.committed and outcome.result.winner == chess.BLACK


def test_multiple_simultaneous_rules_reported():
    game = ChessGame("CHALLENGE(FORBID(CAPTURE(T)),FORBID(EQ(TO(T),e2)))", chess.WHITE,
                     "4k3/8/8/8/8/8/4p3/4K3 w - - 0 1")
    result = game.submit_move("e1e2").result
    assert len(result.violated_rules) == 2


def test_violation_overrides_checkmate():
    game = ChessGame("CHALLENGE(FORBID(CHECK(T)))", chess.WHITE, "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    outcome = game.submit_move("g6g7")
    assert not outcome.committed
    assert outcome.result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_no_compliant_moves_is_distinct_from_no_legal_moves():
    game = ChessGame("CHALLENGE(FORBID(EQ(ACTOR(T), SELF)))", chess.WHITE)
    assert game.result.reason == TerminationReason.NO_COMPLIANT_MOVES
    assert game.result.winner == chess.BLACK
    mate = ChessGame(fen="7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert mate.result.reason == TerminationReason.CHECKMATE
    stale = ChessGame(fen="7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")
    assert stale.result.reason == TerminationReason.STALEMATE


def test_insufficient_material_and_seventy_five_move_rule():
    insufficient = ChessGame(fen="4k3/8/8/8/8/8/8/4K3 w - - 0 1")
    assert insufficient.result.reason == TerminationReason.INSUFFICIENT_MATERIAL
    seventy_five = ChessGame(fen="4k2r/8/8/8/8/8/8/R3K3 w - - 150 76")
    assert seventy_five.result.reason == TerminationReason.SEVENTY_FIVE_MOVES


def test_fifty_move_claim():
    game = ChessGame(fen="4k2r/8/8/8/8/8/8/R3K3 w - - 100 51")
    assert game.claim_draw().reason == TerminationReason.FIFTY_MOVES


def test_threefold_claim_and_fivefold_automatic():
    game = ChessGame()
    cycle = ("g1f3", "g8f6", "f3g1", "f6g8")
    for move in cycle * 2:
        game.submit_move(move)
    assert game.claim_draw().reason == TerminationReason.THREEFOLD_REPETITION

    auto = ChessGame()
    for move in cycle * 4:
        auto.submit_move(move)
    assert auto.result.reason == TerminationReason.FIVEFOLD_REPETITION


def test_random_agent_uses_compliant_mask_and_snapshot_is_defensive():
    game = ChessGame("CHALLENGE(FORBID(EQ(FROM(T), e2)))", chess.WHITE)
    snapshot = game.snapshot()
    assert "e2e4" in snapshot.legal_moves and "e2e4" not in snapshot.compliant_moves
    agent = RandomAgent(random.Random(1))
    assert agent.choose_move(snapshot) in snapshot.compliant_moves
    board = game.board
    board.push(next(iter(board.legal_moves)))
    assert game.board.fen() != board.fen()


def test_random_agents_integrate_for_several_plies():
    game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T), SELF), CAPTURE(T))))", chess.WHITE)
    agents = {chess.WHITE: RandomAgent(random.Random(2)), chess.BLACK: RandomAgent(random.Random(3))}
    for _ in range(12):
        if game.is_over:
            break
        state = game.snapshot()
        outcome = game.submit_move(agents[state.turn].choose_move(state))
        assert outcome.committed
