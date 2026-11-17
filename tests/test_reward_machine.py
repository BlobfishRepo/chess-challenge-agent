import chess
import pytest

from chess_app.core import ChessGame, TerminationReason
from chess_app.grammar import (
    EvaluationContext, EvaluationError, ParseError, challenge_text, evaluate_expression,
    parse_challenge, validate_challenge,
)


def game(spec: str, fen: str | None = None) -> ChessGame:
    return ChessGame(spec, chess.WHITE, fen)


def play(current: ChessGame, *moves: str) -> None:
    for move in moves:
        assert current.submit_move(move).committed


def test_canonical_root_round_trip_and_legacy_rejection():
    source = " CHALLENGE( FORBID(CAPTURE(T)), ACHIEVE(CHECK(T)) ) "
    parsed = validate_challenge(parse_challenge(source))
    assert challenge_text(parsed) == "CHALLENGE(FORBID(CAPTURE(T)),ACHIEVE(CHECK(T)))"
    assert parse_challenge(challenge_text(parsed)) == parsed
    with pytest.raises(ParseError):
        parse_challenge("FORBID CAPTURE(T)")
    with pytest.raises(ParseError):
        parse_challenge("FORBID(CAPTURE(T))")


@pytest.mark.parametrize("source", [
    "CHALLENGE(ACHIEVE(CAPTURE(T)))",
    "CHALLENGE(AT_END(CHECKMATE(T)))",
    "CHALLENGE(BEFORE(EQ(TO(T),e4),EQ(TO(T),e5)))",
    "CHALLENGE(SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5)))",
    "CHALLENGE(WHEN(EQ(TO(T),e4),EQ(TO(T),f3)))",
    "CHALLENGE(WITHIN(3,CHECK(T)))",
    "CHALLENGE(WITHIN_AFTER(2,CAPTURE(T),CHECK(T)))",
    "CHALLENGE(EACH_BLOCK(4,ACHIEVE(CAPTURE(T))))",
])
def test_all_rule_types_validate(source):
    assert validate_challenge(parse_challenge(source))


def test_achievement_is_permanent_and_terminal_failure_overrides_win():
    achieved = game("CHALLENGE(ACHIEVE(EQ(TO(T),e4)))")
    play(achieved, "e2e4")
    assert achieved.snapshot().challenge_progress[0].satisfied
    play(achieved, "e7e5")
    assert achieved.snapshot().challenge_progress[0].satisfied

    failed = game("CHALLENGE(ACHIEVE(CAPTURE(T)))", "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    outcome = failed.submit_move("g6g7")
    assert not outcome.committed and outcome.result.reason == TerminationReason.CHALLENGE_VIOLATION
    assert outcome.result.winner == chess.BLACK


def test_at_end_is_checked_only_on_self_win():
    passing = game("CHALLENGE(AT_END(CHECKMATE(T)))", "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    assert passing.submit_move("g6g7").result.reason == TerminationReason.CHECKMATE
    failing = game("CHALLENGE(AT_END(CAPTURE(T)))", "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    assert failing.submit_move("g6g7").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_before_sequence_and_unrelated_events():
    before = game("CHALLENGE(BEFORE(EQ(TO(T),e4),EQ(TO(T),e5)))")
    play(before, "g1f3")
    assert not before.is_over
    assert before.submit_move("e7e5").result.reason == TerminationReason.CHALLENGE_VIOLATION

    sequence = game("CHALLENGE(SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5),EQ(TO(T),f3)))")
    play(sequence, "g1h3", "g8h6", "e2e4", "e7e5", "h3f4")
    assert sequence.snapshot().challenge_progress[0].progress == (("stage", 2), ("total", 3))
    assert sequence.snapshot().challenge_progress[0].pending
    assert sequence.submit_move("h6f5").committed


def test_sequence_repeated_earlier_stage_is_ignored():
    current = game("CHALLENGE(SEQUENCE(EQ(ACTOR(T),SELF),EQ(TO(T),e5)))")
    play(current, "e2e4", "a7a6", "g1f3")
    progress = current.snapshot().challenge_progress[0]
    assert not progress.failed and progress.pending
    assert progress.progress == (("stage", 1), ("total", 2))


def test_incomplete_sequence_rejects_self_win_at_finalization():
    current = ChessGame(
        "CHALLENGE(SEQUENCE(EQ(TO(T),e5),EQ(TO(T),e6)))",
        chess.BLACK,
    )
    play(current, "f2f3", "e7e5", "g2g4")
    outcome = current.submit_move("d8h4")
    assert not outcome.committed
    assert outcome.result.reason == TerminationReason.CHALLENGE_VIOLATION
    assert outcome.result.winner == chess.WHITE


def test_completed_sequence_allows_successful_self_win():
    current = ChessGame(
        "CHALLENGE(SEQUENCE(EQ(TO(T),e5),CHECKMATE(T)))",
        chess.BLACK,
    )
    play(current, "f2f3", "e7e5", "g2g4")
    outcome = current.submit_move("d8h4")
    assert outcome.committed
    assert outcome.result.reason == TerminationReason.CHECKMATE
    progress = current.snapshot().challenge_progress[0]
    assert progress.satisfied and not progress.pending and not progress.failed


def test_when_next_self_turn_and_repeated_obligations():
    spec = "CHALLENGE(WHEN(EQ(TO(T),e4),EQ(TO(T),f3)))"
    passing = game(spec)
    play(passing, "e2e4", "e7e5", "g1f3")
    assert not passing.is_over and not passing.snapshot().challenge_progress[0].pending
    failing = game(spec)
    play(failing, "e2e4", "e7e5")
    result = failing.submit_move("b1c3").result
    assert result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_within_and_within_after_deadline_boundaries():
    within = game("CHALLENGE(WITHIN(3,EQ(TO(T),f3)))")
    play(within, "e2e4", "e7e5", "g1f3")
    assert within.snapshot().challenge_progress[0].satisfied
    late = game("CHALLENGE(WITHIN(2,EQ(TO(T),f3)))")
    play(late, "e2e4")
    assert late.submit_move("e7e5").result.reason == TerminationReason.CHALLENGE_VIOLATION

    triggered = game("CHALLENGE(WITHIN_AFTER(2,EQ(TO(T),e4),EQ(TO(T),f3)))")
    play(triggered, "e2e4", "e7e5", "g1f3")
    assert not triggered.is_over
    missed = game("CHALLENGE(WITHIN_AFTER(2,EQ(TO(T),e4),EQ(TO(T),f3)))")
    play(missed, "e2e4", "e7e5")
    assert missed.submit_move("b1c3").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_each_block_complete_blocks_only():
    spec = "CHALLENGE(EACH_BLOCK(2,ACHIEVE(EQ(ACTOR(T),SELF))))"
    passing = game(spec)
    play(passing, "e2e4", "e7e5", "g1f3")
    assert not passing.is_over  # second block is incomplete
    failing = game("CHALLENGE(EACH_BLOCK(2,ACHIEVE(EQ(TO(T),a1))))")
    play(failing, "e2e4")
    assert failing.submit_move("e7e5").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_turn_history_counting_previous_turn_and_distinct_monitor_histories():
    first = game("CHALLENGE(ACHIEVE(EQ(TO(T),f3)))")
    play(first, "g1f3", "g8f6", "f3g1", "f6g8")
    second = game("CHALLENGE(ACHIEVE(EQ(TO(T),f3)))")
    play(second, "b1c3", "b8c6", "c3b1", "c6b8")
    assert first.board.board_fen() == second.board.board_fen()
    assert first.snapshot().challenge_progress != second.snapshot().challenge_progress

    board=chess.Board(); move=chess.Move.from_uci("e2e4")
    e1=EvaluationContext(board,move,chess.WHITE,turn_index=1,player_turn_index=1)
    board2=e1.post_board; e2=EvaluationContext(board2,chess.Move.from_uci("e7e5"),chess.WHITE,turn_index=2,player_turn_index=1,history=(e1,))
    expr=parse_challenge("CHALLENGE(FORBID(AND(EQ(TURN_NUMBER(T),2),EQ(PLAYER_TURN_NUMBER(T),1),EQ(TO(PREVIOUS_TURN(T,SELF)),e4))))").rules[0].expression
    assert evaluate_expression(expr,e2)


def test_en_passant_promotion_castling_checkmate_and_quantifier_scope():
    cases=[
        ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1","e5d6","EN_PASSANT(T)"),
        ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1","e1g1","CASTLE(T)"),
        ("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1","g6g7","CHECKMATE(T)"),
        ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1","a7a8q","EQ(TYPE(MAN(T)),PAWN)"),
    ]
    for fen,uci,condition in cases:
        board=chess.Board(fen); ctx=EvaluationContext(board,chess.Move.from_uci(uci),chess.WHITE)
        expr=parse_challenge(f"CHALLENGE(FORBID({condition}))").rules[0].expression
        assert evaluate_expression(expr,ctx)
    ctx=EvaluationContext(chess.Board(),chess.Move.from_uci("e2e4"),chess.WHITE)
    quantified=parse_challenge("CHALLENGE(FORBID(FORALL(man,MANS(SELF,PAWN),DEFENDED(man))))").rules[0].expression
    assert isinstance(evaluate_expression(quantified,ctx),bool)
    with pytest.raises(Exception):
        validate_challenge(parse_challenge("CHALLENGE(FORBID(EXISTS(T,MANS(SELF,PAWN),DEFENDED(T))))"))


@pytest.mark.parametrize("fen,uci", [
    (chess.STARTING_FEN, "e2e4"),
    ("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1", "e4d5"),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q"),
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
])
def test_man_turn_is_post_move_reference_for_all_move_kinds(fen,uci):
    context = EvaluationContext(chess.Board(fen), chess.Move.from_uci(uci), chess.WHITE)
    source = ("CHALLENGE(FORBID(AND(EQ(SQUARE(MAN(T)),TO(T)),"
              "OR(ATTACKED(MAN(T)),NOT(ATTACKED(MAN(T)))),"
              "OR(DEFENDED(MAN(T)),NOT(DEFENDED(MAN(T)))))))")
    expression = validate_challenge(parse_challenge(source)).rules[0].expression
    assert evaluate_expression(expression, context)


def test_man_turn_preserves_pre_move_type_on_promotion():
    board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
    context = EvaluationContext(board, chess.Move.from_uci("a7a8q"), chess.WHITE)
    expression = parse_challenge(
        "CHALLENGE(FORBID(EQ(TYPE(MAN(T)),PAWN)))"
    ).rules[0].expression
    assert evaluate_expression(expression, context)


def test_attacked_and_defended_accept_man_turn_runtime_reference():
    attacked_board = chess.Board("4k3/8/8/8/4p3/8/8/4K1N1 w - - 0 1")
    attacked = EvaluationContext(attacked_board, chess.Move.from_uci("g1f3"), chess.WHITE)
    attacked_expr = parse_challenge(
        "CHALLENGE(FORBID(ATTACKED(MAN(T))))"
    ).rules[0].expression
    assert evaluate_expression(attacked_expr, attacked)

    defended = EvaluationContext(chess.Board(), chess.Move.from_uci("g1f3"), chess.WHITE)
    defended_expr = parse_challenge(
        "CHALLENGE(FORBID(DEFENDED(MAN(T))))"
    ).rules[0].expression
    assert evaluate_expression(defended_expr, defended)


def test_man_turn_rejects_inconsistent_missing_post_move_man():
    board = chess.Board()
    move = chess.Move.from_uci("e2e4")
    post = board.copy(stack=False)
    post.push(move)
    post.remove_piece_at(move.to_square)
    context = EvaluationContext(board, move, chess.WHITE, post_board=post)
    expression = parse_challenge(
        "CHALLENGE(FORBID(ATTACKED(MAN(T))))"
    ).rules[0].expression
    with pytest.raises(EvaluationError, match="does not exist"):
        evaluate_expression(expression, context)


def test_extended_vocabulary_history_counts_board_counts_and_arithmetic():
    board=chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    event=EvaluationContext(board,chess.Move.from_uci("e4d5"),chess.WHITE)
    source=("CHALLENGE(FORBID(AND(EQ(CAPTURED_TYPE(T),PAWN),"
            "EQ(COUNT_MANS(SELF,KING),1),EQ(ADD(SUB(7,2),MOD(5,2)),6),"
            "EXISTS(man,MANS(SELF,KING),EQ(TYPE(man),KING)),"
            "EQ(COUNT_EVENTS(CAPTURE(T)),1),EVER_OCCURRED(CAPTURE(T)))))")
    expression=parse_challenge(source).rules[0].expression
    assert evaluate_expression(expression,event)


def test_mans_and_count_mans_accept_documented_type_groups():
    context=EvaluationContext(chess.Board(),chess.Move.from_uci("e2e4"),chess.WHITE)
    source=("CHALLENGE(FORBID(AND(EQ(COUNT_MANS(SELF,PIECE),8),"
            "EQ(COUNT_MANS(SELF,ALL),16),"
            "EXISTS(man,MANS(SELF,PIECE),EQ(TYPE(man),KING)))))")
    expression=parse_challenge(source).rules[0].expression
    assert evaluate_expression(expression,context)


def test_mans_group_supports_undefended_non_pawn_challenge():
    source="CHALLENGE(FORBID(EXISTS(m,MANS(SELF,PIECE),NOT(DEFENDED(m)))))"
    challenge=validate_challenge(parse_challenge(source))
    context=EvaluationContext(chess.Board(),chess.Move.from_uci("e2e4"),chess.WHITE)
    assert isinstance(evaluate_expression(challenge.rules[0].expression,context),bool)


def test_claimed_draw_finalizes_pending_achievement():
    current=game("CHALLENGE(ACHIEVE(CAPTURE(T)))")
    cycle=("g1f3","g8f6","f3g1","f6g8")
    play(current,*(cycle*2))
    result=current.claim_draw()
    assert result.reason==TerminationReason.CHALLENGE_VIOLATION and result.winner==chess.BLACK


def test_hypothetical_forbid_mask_does_not_mutate_state_and_opponent_can_trigger():
    current=game("CHALLENGE(FORBID(EQ(TO(T),e4)))")
    before=current.board.fen(); state=current.snapshot()
    assert "e2e4" not in state.compliant_moves and current.board.fen()==before and not current.history
    opponent=game("CHALLENGE(FORBID(AND(EQ(ACTOR(T),OPP),EQ(TO(T),e5))))")
    play(opponent,"e2e4")
    outcome=opponent.submit_move("e7e5")
    assert outcome.committed and outcome.result.reason==TerminationReason.CHALLENGE_VIOLATION
