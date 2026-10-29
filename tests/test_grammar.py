import chess
import pytest

from chess_app.grammar import (
    EvaluationContext, FunctionCall, Literal, ParseError, Rule, Symbol,
    ValidationError, evaluate_expression, parse_challenge, parse_rule,
    validate_rule,
)
from chess_app.grammar.registry import ValueType
from chess_app.grammar.validator import validate_expression


def context(fen: str, uci: str, self_color=chess.WHITE) -> EvaluationContext:
    board = chess.Board(fen)
    return EvaluationContext(board, chess.Move.from_uci(uci), self_color)


def expression(source: str):
    return parse_rule(f"FORBID({source})").expression


def value(source: str, ctx: EvaluationContext):
    return evaluate_expression(expression(source), ctx)


def test_ast_is_immutable_and_structural():
    rule = Rule("FORBID", (FunctionCall("CAPTURE", (Symbol("T"),)),))
    assert rule == parse_rule("FORBID(CAPTURE(T))")
    with pytest.raises(Exception):
        rule.kind = "OTHER"


def test_parser_multiple_rules_numbers_whitespace_and_errors():
    challenge = parse_challenge("CHALLENGE(FORBID(CAPTURE(T)),FORBID(GT(ABS(-2.5),2)))")
    assert len(challenge.rules) == 2
    assert challenge.rules[1].expression.args[0].args[0] == Literal(-2.5)
    with pytest.raises(ParseError, match="CHALLENGE"):
        parse_challenge("FORBID(CAPTURE(T))")
    with pytest.raises(ParseError, match="trailing"):
        parse_rule("FORBID(CAPTURE(T)) junk")
    with pytest.raises(ParseError, match="expected '\\)'"):
        parse_rule("FORBID(CAPTURE(T)")
    with pytest.raises(ParseError, match="nesting"):
        parse_rule("FORBID(NOT(NOT(NOT(CAPTURE(T)))))", max_depth=2)


@pytest.mark.parametrize("source", [
    "CAPTURE(T)", "EQ(TYPE(MAN(T)), QUEEN)", "GT(RANK(TO(T)), 4)",
    "IN(TYPE(MAN(T)), PIECE)", "AND(CAPTURE(T), NOT(CHECK(T)))",
])
def test_valid_rules(source):
    assert validate_rule(parse_rule(f"FORBID({source})"))


@pytest.mark.parametrize(("source", "message"), [
    ("FROM(T)", "requires Boolean"),
    ("AND(CAPTURE(T), FROM(T))", "argument 2"),
    ("NOPE(T)", "unknown function"),
    ("CAPTURE(SELF)", "expects Turn"),
    ("NOT(CAPTURE(T), CHECK(T))", "exactly 1"),
    ("AND(CAPTURE(T))", "at least 2"),
    ("EQ(SELF, PAWN)", "matching types"),
    ("IN(TYPE(MAN(T)), QUEEN)", "ManTypeGroup"),
])
def test_invalid_rules(source, message):
    with pytest.raises(ValidationError, match=message):
        validate_rule(parse_rule(f"FORBID({source})"))


def test_literal_and_symbol_types():
    assert validate_expression(expression("EQ(FILE(e4), E)")) == ValueType.BOOLEAN
    assert validate_expression(expression("EQ(COLOR(e4), LIGHT)")) == ValueType.BOOLEAN
    with pytest.raises(ValidationError, match="unknown symbol"):
        validate_expression(Symbol("true"))


def test_turn_man_spatial_and_numeric_functions():
    ctx = context(chess.STARTING_FEN, "e2e4")
    assert value("EQ(ACTOR(T), SELF)", ctx)
    assert value("EQ(TYPE(MAN(T)), PAWN)", ctx)
    assert value("EQ(FROM(T), e2)", ctx)
    assert value("EQ(TO(T), e4)", ctx)
    assert value("EQ(FILE(TO(T)), E)", ctx)
    assert value("EQ(RANK(TO(T)), 4)", ctx)
    assert value("EQ(DISTANCE(a1, h8), 7)", ctx)
    assert value("EQ(DELTA_FILE(T), 0)", ctx)
    assert value("EQ(DELTA_RANK(T), 2)", ctx)
    assert value("EQ(ABS(-2.5), 2.5)", ctx)
    assert value("AND(NOT(CAPTURE(T)), OR(GT(4, 3), LT(4, 3)))", ctx)
    assert value("GTE(4, 4)", ctx) and value("LTE(4, 4)", ctx)
    assert value("NEQ(PAWN, QUEEN)", ctx)
    assert value("IN(KING, PIECE)", ctx) and value("IN(PAWN, ALL)", ctx)
    assert value("IN(BISHOP, MINOR)", ctx) and value("IN(ROOK, MAJOR)", ctx)
    assert value("EQ(COLOR(a1), DARK)", ctx)
    assert value("EQ(COLOR(a2), LIGHT)", ctx)


def test_capture_en_passant_castle_promotion_check_and_board_immutability():
    capture = context("4k3/8/8/8/8/8/4p3/4K3 w - - 0 1", "e1e2")
    assert value("CAPTURE(T)", capture)
    ep = context("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6")
    assert value("CAPTURE(T)", ep)
    castle = context("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1")
    assert value("CASTLE(T)", castle) and value("EQ(TYPE(MAN(T)), KING)", castle)
    promotion = context("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8q")
    assert value("EQ(TYPE(MAN(T)), PAWN)", promotion)
    check = context("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1", "e2e7")
    before = check.board.fen()
    assert value("CHECK(T)", check)
    assert check.board.fen() == before


def test_black_displacements_reverse_both_axes_and_opponent_semantics():
    ctx = context("4k3/8/8/8/8/8/7p/4K3 b - - 0 1", "h2h1q", chess.WHITE)
    assert value("EQ(ACTOR(T), OPP)", ctx)
    assert value("EQ(DELTA_RANK(T), 1)", ctx)
    diag = context("4k3/8/8/8/8/8/7r/4K3 b - - 0 1", "h2g2", chess.WHITE)
    assert value("EQ(DELTA_FILE(T), 1)", diag)
