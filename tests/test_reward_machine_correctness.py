import chess
import pytest

from chess_app.core import ChessGame, TerminationReason
from chess_app.grammar import (
    EvaluationContext, EvaluationError, ValidationError, compile_reward_machines,
    evaluate_expression, parse_challenge, validate_challenge,
)


def _expression(source: str):
    return parse_challenge(f"CHALLENGE(FORBID({source}))").rules[0].expression


def _play(game: ChessGame, *moves: str) -> None:
    for move in moves:
        assert game.submit_move(move).committed


def test_when_tracks_overlapping_triggers_and_one_event_satisfies_all():
    spec = "CHALLENGE(WHEN(OR(EQ(TO(T),e4),EQ(TO(T),e5)),EQ(TO(T),f3)))"
    game = ChessGame(spec, chess.WHITE)
    _play(game, "e2e4", "e7e5")
    progress = dict(game.snapshot().challenge_progress[0].progress)
    assert progress["obligation_count"] == 2
    assert "b1c3" not in game.snapshot().compliant_moves
    before = game.board.fen(), game.history, game.snapshot().challenge_progress
    assert game.submit_move("b1c3").committed is False
    assert (game.board.fen(), game.history, game.snapshot().challenge_progress) == before

    passing = ChessGame(spec, chess.WHITE)
    _play(passing, "e2e4", "e7e5", "g1f3")
    assert dict(passing.snapshot().challenge_progress[0].progress)["obligation_count"] == 0


def test_when_triggering_event_never_satisfies_its_new_obligation():
    game = ChessGame("CHALLENGE(WHEN(EQ(TO(T),e4),EQ(TO(T),e4)))", chess.WHITE)
    _play(game, "e2e4")
    assert dict(game.snapshot().challenge_progress[0].progress)["obligation_count"] == 1


def test_within_after_overlaps_boundary_and_trigger_order():
    spec = "CHALLENGE(WITHIN_AFTER(2,OR(EQ(TO(T),e4),EQ(TO(T),e5)),EQ(TO(T),f3)))"
    game = ChessGame(spec, chess.WHITE)
    _play(game, "e2e4", "e7e5")
    assert dict(game.snapshot().challenge_progress[0].progress)["deadlines"] == (3, 4)
    _play(game, "g1f3")  # The first deadline is inclusive and B clears both.
    assert dict(game.snapshot().challenge_progress[0].progress)["deadlines"] == ()

    simultaneous = ChessGame("CHALLENGE(WITHIN_AFTER(1,EQ(TO(T),e4),EQ(TO(T),e4)))", chess.WHITE)
    _play(simultaneous, "e2e4")
    assert dict(simultaneous.snapshot().challenge_progress[0].progress)["deadlines"] == (2,)
    assert chess.Move.from_uci("e7e5") in simultaneous.legal_moves()
    # It is an opponent move, so it commits and then expires the obligation.
    result = simultaneous.submit_move("e7e5")
    assert result.committed and result.result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_partial_values_defined_comparisons_and_short_circuit():
    context = EvaluationContext(chess.Board(), chess.Move.from_uci("e2e4"), chess.WHITE)
    assert evaluate_expression(_expression("NOT(DEFINED(PREVIOUS_TURN(T,SELF)))"), context)
    assert evaluate_expression(_expression("NOT(DEFINED(CAPTURED_TYPE(T)))"), context)
    assert not evaluate_expression(_expression("EQ(CAPTURED_TYPE(T),PAWN)"), context)
    assert evaluate_expression(_expression("NEQ(CAPTURED_TYPE(T),PAWN)"), context)
    assert not evaluate_expression(_expression(
        "AND(DEFINED(PREVIOUS_TURN(T,SELF)),EQ(TO(PREVIOUS_TURN(T,SELF)),e4))"), context)
    assert evaluate_expression(_expression("OR(EQ(TO(T),e4),EQ(MOD(1,0),0))"), context, validate=False)
    with pytest.raises(EvaluationError, match="undefined"):
        evaluate_expression(_expression("EQ(TO(PREVIOUS_TURN(T,SELF)),e4)"), context)


def test_static_validation_rejects_bad_defined_and_literal_zero_modulo():
    with pytest.raises(ValidationError, match="partial"):
        validate_challenge(parse_challenge("CHALLENGE(FORBID(DEFINED(TO(T))))"))
    with pytest.raises(ValidationError, match="literal zero"):
        validate_challenge(parse_challenge("CHALLENGE(FORBID(EQ(MOD(4,0),0)))"))


def test_flat_history_and_nested_historical_expression():
    game = ChessGame("CHALLENGE(ACHIEVE(EQ(COUNT_EVENTS(DEFINED(PREVIOUS_TURN(T,SELF))),1)))", chess.WHITE)
    _play(game, "e2e4", "e7e5", "g1f3")
    assert game.snapshot().challenge_progress[0].satisfied
    assert all(not event.history for event in game._events)

    board = chess.Board()
    first = EvaluationContext(board, chess.Move.from_uci("g1f3"), chess.WHITE, turn_index=1)
    board = first.post_board
    second = EvaluationContext(board, chess.Move.from_uci("g8f6"), chess.WHITE, turn_index=2)
    board = second.post_board
    third = EvaluationContext(board, chess.Move.from_uci("f3g1"), chess.WHITE, turn_index=3,
                              player_turn_index=2, history=(first, second))
    nested = _expression("EQ(TO(PREVIOUS_TURN(PREVIOUS_TURN(T,SELF),SELF)),f3)")
    # The previous SELF event has no earlier SELF predecessor.
    with pytest.raises(EvaluationError, match="undefined"):
        evaluate_expression(nested, third)


def test_preview_is_non_mutating_and_pending_objective_is_not_masked():
    game = ChessGame("CHALLENGE(ACHIEVE(CAPTURE(T)),BEFORE(EQ(TO(T),e4),EQ(TO(T),f3)))", chess.WHITE)
    before = game.board.fen(), game.history, game.snapshot().challenge_progress
    moves = game.compliant_moves()
    assert chess.Move.from_uci("e2e4") in moves
    assert chess.Move.from_uci("g1f3") not in moves
    assert (game.board.fen(), game.history, game.snapshot().challenge_progress) == before


def test_initial_terminal_position_finalizes_objectives_once():
    game = ChessGame("CHALLENGE(ACHIEVE(CAPTURE(T)))", chess.WHITE,
                     "7k/6Q1/6K1/8/8/8/8/8 b - - 0 1")
    assert game.result.reason == TerminationReason.CHALLENGE_VIOLATION
    first = game.snapshot().challenge_progress
    second = game.snapshot().challenge_progress
    assert first == second and first[0].failed


def test_terminal_preview_masks_move_that_wins_chess_but_fails_objective():
    game = ChessGame("CHALLENGE(ACHIEVE(CAPTURE(T)))", chess.WHITE,
                     "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    assert "g6g7" not in game.snapshot().compliant_moves
    before = game.board.fen()
    outcome = game.submit_move("g6g7")
    assert not outcome.committed and game.board.fen() == before


def test_monitor_preview_and_finalize_do_not_repeat_rewards():
    challenge = validate_challenge(parse_challenge("CHALLENGE(ACHIEVE(EQ(TO(T),e4)))"))
    monitor = compile_reward_machines(challenge)
    event = EvaluationContext(chess.Board(), chess.Move.from_uci("e2e4"), chess.WHITE)
    before = monitor.progress
    assert monitor.preview(event).after[0].reward == 1.0
    assert monitor.progress == before
    assert monitor.transition(event)[0].reward == 1.0
    monitor.finalize(None, event)
    assert monitor.finalize(None, event)[0].reward == 0.0
