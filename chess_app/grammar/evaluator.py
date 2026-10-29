"""Typed expression evaluation over immutable chess transition events."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Any, Callable
import chess
from chess_app.grammar.ast import Challenge, Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.validator import validate_challenge, validate_expression, validate_rule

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
    history: tuple[EvaluationContext, ...] = ()
    terminal: bool = False
    winner: chess.Color | None = None
    def __post_init__(self) -> None:
        if self.move not in self.board.legal_moves: raise ValueError(f"move {self.move.uci()} is not legal in the supplied position")
        if self.post_board is None:
            after=self.board.copy(stack=False); after.push(self.move); object.__setattr__(self,"post_board",after)
    @property
    def actor(self) -> chess.Color: return self.board.turn

TurnEvent = EvaluationContext

@dataclass(frozen=True, slots=True)
class ChallengeEvaluation:
    violated_rules: tuple[Rule, ...]
    @property
    def violated(self) -> bool: return bool(self.violated_rules)

MAN_TYPES={"PAWN":chess.PAWN,"KNIGHT":chess.KNIGHT,"BISHOP":chess.BISHOP,"ROOK":chess.ROOK,"QUEEN":chess.QUEEN,"KING":chess.KING}
GROUPS={"MINOR":frozenset((chess.KNIGHT,chess.BISHOP)),"MAJOR":frozenset((chess.ROOK,chess.QUEEN)),"PIECE":frozenset((chess.KNIGHT,chess.BISHOP,chess.ROOK,chess.QUEEN,chess.KING)),"ALL":frozenset(range(chess.PAWN,chess.KING+1))}

def _delta(c:EvaluationContext,coordinate:Callable[[chess.Square],int])->int:
    change=coordinate(c.move.to_square)-coordinate(c.move.from_square); return change if c.actor==chess.WHITE else -change
def _turn(value:Any)->EvaluationContext:
    if not isinstance(value,EvaluationContext): raise ValueError("no matching previous turn exists")
    return value

def _evaluate_call(name:str,args:tuple[Any,...],c:EvaluationContext)->Any:
    t=_turn(args[0]) if args and name in {"ACTOR","MAN","FROM","TO","CAPTURE","CHECK","CASTLE","CHECKMATE","EN_PASSANT","CAPTURED_TYPE","TURN_NUMBER","PLAYER_TURN_NUMBER","DELTA_FILE","DELTA_RANK"} else c
    if name=="ACTOR": return t.actor
    if name=="MAN": return t.board.piece_at(t.move.from_square)
    if name=="FROM": return t.move.from_square
    if name=="TO": return t.move.to_square
    if name=="CAPTURE": return t.board.is_capture(t.move)
    if name=="CHECK": return t.post_board.is_check()
    if name=="CASTLE": return t.board.is_castling(t.move)
    if name=="CHECKMATE": return t.post_board.is_checkmate()
    if name=="EN_PASSANT": return t.board.is_en_passant(t.move)
    if name=="CAPTURED_TYPE":
        square=t.move.to_square if not t.board.is_en_passant(t.move) else chess.square(chess.square_file(t.move.to_square),chess.square_rank(t.move.from_square)); piece=t.board.piece_at(square)
        return None if piece is None else piece.piece_type
    if name=="TURN_NUMBER": return t.turn_index
    if name=="PLAYER_TURN_NUMBER": return t.player_turn_index
    if name=="PREVIOUS_TURN": return next((e for e in reversed(c.history) if e.actor==args[1]),None)
    if name=="TYPE": return args[0].piece.piece_type if isinstance(args[0],ManRef) else args[0].piece_type
    if name=="FILE": return chess.square_file(args[0])
    if name=="RANK": return chess.square_rank(args[0])+1
    if name=="COLOR": return bool(chess.BB_LIGHT_SQUARES & chess.BB_SQUARES[args[0]])
    if name=="DISTANCE": return max(abs(chess.square_file(args[0])-chess.square_file(args[1])),abs(chess.square_rank(args[0])-chess.square_rank(args[1])))
    if name=="DELTA_FILE": return _delta(t,chess.square_file)
    if name=="DELTA_RANK": return _delta(t,chess.square_rank)
    if name=="AND": return all(args)
    if name=="OR": return any(args)
    if name=="NOT": return not args[0]
    if name=="EQ": return args[0]==args[1]
    if name=="NEQ": return args[0]!=args[1]
    if name=="GT": return args[0]>args[1]
    if name=="LT": return args[0]<args[1]
    if name=="GTE": return args[0]>=args[1]
    if name=="LTE": return args[0]<=args[1]
    if name=="IN": return args[0] in args[1]
    if name=="ABS": return abs(args[0])
    if name=="ADD": return args[0]+args[1]
    if name=="SUB": return args[0]-args[1]
    if name=="MOD":
        if args[1]==0: raise ValueError("MOD divisor cannot be zero")
        return args[0]%args[1]
    if name in {"MANS","COUNT_MANS"}:
        men=tuple(ManRef(s,p) for s,p in c.post_board.piece_map().items() if p.color==args[0] and p.piece_type==args[1]); return len(men) if name=="COUNT_MANS" else men
    if name=="SQUARE": return args[0].square
    if name in {"ATTACKED","DEFENDED"}:
        man=args[0]; by=not man.piece.color if name=="ATTACKED" else man.piece.color; return c.post_board.is_attacked_by(by,man.square)
    raise ValueError(f"no evaluator registered for {name!r}")

def evaluate_expression(expression:Expression,context:EvaluationContext,*,validate:bool=True,bindings:dict[str,Any]|None=None)->Any:
    if validate: validate_expression(expression)
    bindings=bindings or {}
    if isinstance(expression,Literal): return chess.parse_square(expression.value) if isinstance(expression.value,str) else expression.value
    if isinstance(expression,Symbol):
        if expression.name in bindings: return bindings[expression.name]
        if expression.name=="T": return context
        if expression.name=="SELF": return context.self_color
        if expression.name=="OPP": return not context.self_color
        if expression.name in MAN_TYPES: return MAN_TYPES[expression.name]
        if expression.name in GROUPS: return GROUPS[expression.name]
        if len(expression.name)==1 and expression.name in "ABCDEFGH": return ord(expression.name)-ord("A")
        if expression.name=="LIGHT": return True
        if expression.name=="DARK": return False
        raise ValueError(f"unknown symbol {expression.name!r}")
    if expression.name in {"EVER_OCCURRED","COUNT_EVENTS"}:
        values=[bool(evaluate_expression(expression.args[0],e,validate=False,bindings=bindings)) for e in context.history+(context,)]
        return any(values) if expression.name=="EVER_OCCURRED" else sum(values)
    if expression.name in {"EXISTS","FORALL"}:
        collection=evaluate_expression(expression.args[1],context,validate=False,bindings=bindings)
        values=(bool(evaluate_expression(expression.args[2],context,validate=False,bindings={**bindings,expression.args[0].name:item})) for item in collection)
        return any(values) if expression.name=="EXISTS" else all(values)
    args=tuple(evaluate_expression(a,context,validate=False,bindings=bindings) for a in expression.args)
    return _evaluate_call(expression.name,args,context)

def evaluate_rule(rule:Rule,context:EvaluationContext)->bool:
    validate_rule(rule)
    if rule.kind!="FORBID": raise ValueError("stateful rules require a RewardMachine")
    return bool(evaluate_expression(rule.expression,context,validate=False))
def evaluate_challenge(challenge:Challenge,context:EvaluationContext)->ChallengeEvaluation:
    validated=validate_challenge(challenge); return ChallengeEvaluation(tuple(r for r in validated.rules if r.kind=="FORBID" and evaluate_rule(r,context)))
def compliant_legal_moves(board:chess.Board,challenge:Challenge,self_color:chess.Color,history:tuple[EvaluationContext,...]=())->tuple[chess.Move,...]:
    validated=validate_challenge(challenge)
    return tuple(m for m in board.legal_moves if not evaluate_challenge(validated,EvaluationContext(board,m,self_color,turn_index=len(history)+1,history=history)).violated)
