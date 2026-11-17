"""Typed expression evaluation over immutable chess transition events."""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Callable

import chess

from chess_app.grammar.ast import Challenge, Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.validator import validate_challenge, validate_expression, validate_rule


class EvaluationError(ValueError):
    """An expression was valid statically but is undefined for this event."""


class _Undefined:
    __slots__ = ()
    def __repr__(self) -> str: return "UNDEFINED"


UNDEFINED = _Undefined()


@dataclass(frozen=True, slots=True)
class ManRef:
    square: chess.Square
    piece: chess.Piece


@dataclass(frozen=True, slots=True)
class EvaluationContext:
    board: chess.Board
    move: chess.Move
    self_color: chess.Color
    post_board: chess.Board | None = None
    turn_index: int = 1
    player_turn_index: int = 1
    # Stored events are flat. Prefix histories are attached only to temporary
    # evaluation views during historical queries.
    history: tuple[EvaluationContext, ...] = ()
    terminal: bool = False
    winner: chess.Color | None = None

    def __post_init__(self) -> None:
        if self.move not in self.board.legal_moves:
            raise ValueError(f"move {self.move.uci()} is not legal in the supplied position")
        if self.post_board is None:
            after = self.board.copy(stack=False)
            after.push(self.move)
            object.__setattr__(self, "post_board", after)

    @property
    def actor(self) -> chess.Color: return self.board.turn
    def without_history(self) -> EvaluationContext: return replace(self, history=()) if self.history else self


TurnEvent = EvaluationContext


@dataclass(frozen=True, slots=True)
class ChallengeEvaluation:
    violated_rules: tuple[Rule, ...]
    @property
    def violated(self) -> bool: return bool(self.violated_rules)


MAN_TYPES = {"PAWN": chess.PAWN, "KNIGHT": chess.KNIGHT, "BISHOP": chess.BISHOP,
             "ROOK": chess.ROOK, "QUEEN": chess.QUEEN, "KING": chess.KING}
GROUPS = {"MINOR": frozenset((chess.KNIGHT, chess.BISHOP)),
          "MAJOR": frozenset((chess.ROOK, chess.QUEEN)),
          "PIECE": frozenset((chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN, chess.KING)),
          "ALL": frozenset(range(chess.PAWN, chess.KING + 1))}


def _require_defined(value: Any, operation: str) -> Any:
    if value is UNDEFINED:
        raise EvaluationError(f"{operation} cannot consume an undefined value; guard it with DEFINED(...)")
    return value


def _delta(context: EvaluationContext, coordinate: Callable[[chess.Square], int]) -> int:
    change = coordinate(context.move.to_square) - coordinate(context.move.from_square)
    return change if context.actor == chess.WHITE else -change


def _turn(value: Any, operation: str) -> EvaluationContext:
    value = _require_defined(value, operation)
    if not isinstance(value, EvaluationContext): raise EvaluationError(f"{operation} expects a turn")
    return value


def _evaluate_call(name: str, args: tuple[Any, ...], context: EvaluationContext) -> Any:
    turn_functions = {"ACTOR", "MAN", "FROM", "TO", "CAPTURE", "CHECK", "CASTLE", "CHECKMATE",
                      "EN_PASSANT", "CAPTURED_TYPE", "TURN_NUMBER", "PLAYER_TURN_NUMBER",
                      "DELTA_FILE", "DELTA_RANK"}
    turn = _turn(args[0], name) if args and name in turn_functions else context
    if name == "ACTOR": return turn.actor
    if name == "MAN":
        piece = turn.board.piece_at(turn.move.from_square)
        if piece is None or turn.post_board.piece_at(turn.move.to_square) is None:
            raise EvaluationError("MAN referenced a moving man that does not exist on the post-move board")
        return ManRef(turn.move.to_square, piece)
    if name == "FROM": return turn.move.from_square
    if name == "TO": return turn.move.to_square
    if name == "CAPTURE": return turn.board.is_capture(turn.move)
    if name == "CHECK": return turn.post_board.is_check()
    if name == "CASTLE": return turn.board.is_castling(turn.move)
    if name == "CHECKMATE": return turn.post_board.is_checkmate()
    if name == "EN_PASSANT": return turn.board.is_en_passant(turn.move)
    if name == "CAPTURED_TYPE":
        square = (turn.move.to_square if not turn.board.is_en_passant(turn.move) else
                  chess.square(chess.square_file(turn.move.to_square), chess.square_rank(turn.move.from_square)))
        piece = turn.board.piece_at(square)
        return UNDEFINED if piece is None else piece.piece_type
    if name == "TURN_NUMBER": return turn.turn_index
    if name == "PLAYER_TURN_NUMBER": return turn.player_turn_index
    if name == "PREVIOUS_TURN":
        base = _turn(args[0], name)
        candidates = context.history + ((context.without_history(),) if context.turn_index < base.turn_index else ())
        return next((event for event in reversed(candidates)
                     if event.turn_index < base.turn_index and event.actor == args[1]), UNDEFINED)
    if name == "TYPE":
        value = _require_defined(args[0], name)
        return value.piece.piece_type if isinstance(value, ManRef) else value.piece_type
    if name == "FILE": return chess.square_file(_require_defined(args[0], name))
    if name == "RANK": return chess.square_rank(_require_defined(args[0], name)) + 1
    if name == "COLOR": return bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[_require_defined(args[0], name)])
    if name == "DISTANCE":
        left, right = (_require_defined(value, name) for value in args)
        return max(abs(chess.square_file(left) - chess.square_file(right)),
                   abs(chess.square_rank(left) - chess.square_rank(right)))
    if name == "DELTA_FILE": return _delta(turn, chess.square_file)
    if name == "DELTA_RANK": return _delta(turn, chess.square_rank)
    if name == "DEFINED": return args[0] is not UNDEFINED
    if name == "EQ": return False if any(value is UNDEFINED for value in args) else args[0] == args[1]
    if name == "NEQ": return True if any(value is UNDEFINED for value in args) else args[0] != args[1]
    if name in {"GT", "LT", "GTE", "LTE"}:
        left, right = (_require_defined(value, name) for value in args)
        if name == "GT": return left > right
        if name == "LT": return left < right
        if name == "GTE": return left >= right
        return left <= right
    if name == "IN":
        left, right = (_require_defined(value, name) for value in args)
        return left in right
    if name == "ABS": return abs(_require_defined(args[0], name))
    if name == "ADD": return _require_defined(args[0], name) + _require_defined(args[1], name)
    if name == "SUB": return _require_defined(args[0], name) - _require_defined(args[1], name)
    if name == "MOD":
        left, right = (_require_defined(value, name) for value in args)
        if right == 0: raise EvaluationError("MOD divisor cannot be zero")
        return left % right
    if name in {"MANS", "COUNT_MANS"}:
        requested_types = args[1] if isinstance(args[1], frozenset) else frozenset((args[1],))
        men = tuple(ManRef(square, piece) for square, piece in context.post_board.piece_map().items()
                    if piece.color == args[0] and piece.piece_type in requested_types)
        return len(men) if name == "COUNT_MANS" else men
    if name == "SQUARE": return _require_defined(args[0], name).square
    if name in {"ATTACKED", "DEFENDED"}:
        man = _require_defined(args[0], name)
        by = not man.piece.color if name == "ATTACKED" else man.piece.color
        return context.post_board.is_attacked_by(by, man.square)
    raise EvaluationError(f"no evaluator registered for {name!r}")


def evaluate_expression(expression: Expression, context: EvaluationContext, *, validate: bool = True,
                        bindings: dict[str, Any] | None = None) -> Any:
    if validate: validate_expression(expression)
    bindings = bindings or {}
    if isinstance(expression, Literal):
        return chess.parse_square(expression.value) if isinstance(expression.value, str) else expression.value
    if isinstance(expression, Symbol):
        if expression.name in bindings: return bindings[expression.name]
        if expression.name == "T": return context
        if expression.name == "SELF": return context.self_color
        if expression.name == "OPP": return not context.self_color
        if expression.name in MAN_TYPES: return MAN_TYPES[expression.name]
        if expression.name in GROUPS: return GROUPS[expression.name]
        if len(expression.name) == 1 and expression.name in "ABCDEFGH": return ord(expression.name) - ord("A")
        if expression.name == "LIGHT": return True
        if expression.name == "DARK": return False
        raise EvaluationError(f"unknown symbol {expression.name!r}")
    if expression.name == "AND":
        for argument in expression.args:
            value = evaluate_expression(argument, context, validate=False, bindings=bindings)
            if not bool(_require_defined(value, "AND")): return False
        return True
    if expression.name == "OR":
        for argument in expression.args:
            value = evaluate_expression(argument, context, validate=False, bindings=bindings)
            if bool(_require_defined(value, "OR")): return True
        return False
    if expression.name == "NOT":
        value = evaluate_expression(expression.args[0], context, validate=False, bindings=bindings)
        return not bool(_require_defined(value, "NOT"))
    if expression.name in {"EVER_OCCURRED", "COUNT_EVENTS"}:
        values: list[bool] = []
        events = context.history + (context.without_history(),)
        for index, event in enumerate(events):
            view = replace(event, history=events[:index])
            value = evaluate_expression(expression.args[0], view, validate=False, bindings=bindings)
            values.append(bool(_require_defined(value, expression.name)))
        return any(values) if expression.name == "EVER_OCCURRED" else sum(values)
    if expression.name in {"EXISTS", "FORALL"}:
        collection = _require_defined(evaluate_expression(expression.args[1], context, validate=False, bindings=bindings), expression.name)
        values = (bool(_require_defined(evaluate_expression(expression.args[2], context, validate=False,
                  bindings={**bindings, expression.args[0].name: item}), expression.name)) for item in collection)
        return any(values) if expression.name == "EXISTS" else all(values)
    args = tuple(evaluate_expression(argument, context, validate=False, bindings=bindings) for argument in expression.args)
    return _evaluate_call(expression.name, args, context)


def evaluate_rule(rule: Rule, context: EvaluationContext) -> bool:
    validate_rule(rule)
    if rule.kind != "FORBID": raise ValueError("stateful rules require a RewardMachine")
    return bool(evaluate_expression(rule.expression, context, validate=False))


def evaluate_challenge(challenge: Challenge, context: EvaluationContext) -> ChallengeEvaluation:
    validated = validate_challenge(challenge)
    return ChallengeEvaluation(tuple(rule for rule in validated.rules
                                     if rule.kind == "FORBID" and evaluate_rule(rule, context)))


def compliant_legal_moves(board: chess.Board, challenge: Challenge, self_color: chess.Color,
                          history: tuple[EvaluationContext, ...] = ()) -> tuple[chess.Move, ...]:
    """Compatibility helper for stateless callers; ChessGame uses monitor preview."""
    validated = validate_challenge(challenge)
    return tuple(move for move in board.legal_moves if not evaluate_challenge(
        validated, EvaluationContext(board, move, self_color, turn_index=len(history) + 1, history=history)).violated)
