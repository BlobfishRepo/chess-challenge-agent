"""Runtime evaluation of validated challenges against python-chess moves."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import chess

from chess_app.grammar.ast import Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.validator import validate_challenge, validate_expression, validate_rule


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    """A turn and its pre-move board, viewed from the challenged player."""

    board: chess.Board
    move: chess.Move
    self_color: chess.Color

    def __post_init__(self) -> None:
        if self.move not in self.board.legal_moves:
            raise ValueError(f"move {self.move.uci()} is not legal in the supplied position")

    @property
    def actor(self) -> chess.Color:
        return self.board.turn


@dataclass(frozen=True, slots=True)
class ChallengeEvaluation:
    violated_rules: tuple[Rule, ...]

    @property
    def violated(self) -> bool:
        return bool(self.violated_rules)


MAN_TYPES = {
    "PAWN": chess.PAWN, "KNIGHT": chess.KNIGHT, "BISHOP": chess.BISHOP,
    "ROOK": chess.ROOK, "QUEEN": chess.QUEEN, "KING": chess.KING,
}
GROUPS = {
    "MINOR": frozenset((chess.KNIGHT, chess.BISHOP)),
    "MAJOR": frozenset((chess.ROOK, chess.QUEEN)),
    "PIECE": frozenset((chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)),
    "ALL": frozenset(range(chess.PAWN, chess.KING + 1)),
}


def _after(context: EvaluationContext) -> chess.Board:
    board = context.board.copy(stack=False)
    board.push(context.move)
    return board


def _delta(context: EvaluationContext, coordinate: Callable[[chess.Square], int]) -> int:
    change = coordinate(context.move.to_square) - coordinate(context.move.from_square)
    return change if context.actor == chess.WHITE else -change


def _evaluate_call(name: str, args: tuple[Any, ...], context: EvaluationContext) -> Any:
    if name == "ACTOR": return context.actor
    if name == "MAN": return context.board.piece_at(context.move.from_square)
    if name == "FROM": return context.move.from_square
    if name == "TO": return context.move.to_square
    if name == "CAPTURE": return context.board.is_capture(context.move)
    if name == "CHECK": return _after(context).is_check()
    if name == "CASTLE": return context.board.is_castling(context.move)
    if name == "TYPE": return args[0].piece_type
    if name == "FILE": return chess.square_file(args[0])
    if name == "RANK": return chess.square_rank(args[0]) + 1
    if name == "COLOR": return bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[args[0]])
    if name == "DISTANCE":
        return max(abs(chess.square_file(args[0]) - chess.square_file(args[1])), abs(chess.square_rank(args[0]) - chess.square_rank(args[1])))
    if name == "DELTA_FILE": return _delta(context, chess.square_file)
    if name == "DELTA_RANK": return _delta(context, chess.square_rank)
    if name == "AND": return all(args)
    if name == "OR": return any(args)
    if name == "NOT": return not args[0]
    if name == "EQ": return args[0] == args[1]
    if name == "NEQ": return args[0] != args[1]
    if name == "GT": return args[0] > args[1]
    if name == "LT": return args[0] < args[1]
    if name == "GTE": return args[0] >= args[1]
    if name == "LTE": return args[0] <= args[1]
    if name == "IN": return args[0] in args[1]
    if name == "ABS": return abs(args[0])
    raise ValueError(f"no evaluator registered for {name!r}")


def evaluate_expression(expression: Expression, context: EvaluationContext, *, validate: bool = True) -> Any:
    if validate:
        validate_expression(expression)
    if isinstance(expression, Literal):
        if isinstance(expression.value, str):
            return chess.parse_square(expression.value)
        return expression.value
    if isinstance(expression, Symbol):
        if expression.name == "T": return context
        if expression.name == "SELF": return context.self_color
        if expression.name == "OPP": return not context.self_color
        if expression.name in MAN_TYPES: return MAN_TYPES[expression.name]
        if expression.name in GROUPS: return GROUPS[expression.name]
        if expression.name in "ABCDEFGH" and len(expression.name) == 1: return ord(expression.name) - ord("A")
        if expression.name == "LIGHT": return True
        if expression.name == "DARK": return False
        raise ValueError(f"unknown symbol {expression.name!r}")
    args = tuple(evaluate_expression(arg, context, validate=False) for arg in expression.args)
    return _evaluate_call(expression.name, args, context)


def evaluate_rule(rule: Rule, context: EvaluationContext) -> bool:
    validate_rule(rule)
    return bool(evaluate_expression(rule.expression, context, validate=False))


def evaluate_challenge(rules: tuple[Rule, ...] | list[Rule], context: EvaluationContext) -> ChallengeEvaluation:
    validated = validate_challenge(rules)
    return ChallengeEvaluation(tuple(rule for rule in validated if evaluate_rule(rule, context)))


def compliant_legal_moves(board: chess.Board, rules: tuple[Rule, ...] | list[Rule], self_color: chess.Color) -> tuple[chess.Move, ...]:
    validated = validate_challenge(rules)
    return tuple(move for move in board.legal_moves if not evaluate_challenge(validated, EvaluationContext(board, move, self_color)).violated)
