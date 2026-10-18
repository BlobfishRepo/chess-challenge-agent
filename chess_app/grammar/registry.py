"""Central type and function registry for the challenge language."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ValueType(str, Enum):
    TURN = "Turn"
    PLAYER = "Player"
    MAN = "Man"
    MAN_TYPE = "ManType"
    MAN_TYPE_GROUP = "ManTypeGroup"
    SQUARE = "Square"
    FILE = "File"
    NUMBER = "Number"
    BOOLEAN = "Boolean"
    SQUARE_COLOR = "SquareColor"


@dataclass(frozen=True, slots=True)
class FunctionSpec:
    argument_types: tuple[ValueType, ...]
    return_type: ValueType
    variadic: bool = False
    min_args: int | None = None
    same_type: bool = False


FUNCTIONS: dict[str, FunctionSpec] = {
    "ACTOR": FunctionSpec((ValueType.TURN,), ValueType.PLAYER),
    "MAN": FunctionSpec((ValueType.TURN,), ValueType.MAN),
    "FROM": FunctionSpec((ValueType.TURN,), ValueType.SQUARE),
    "TO": FunctionSpec((ValueType.TURN,), ValueType.SQUARE),
    "CAPTURE": FunctionSpec((ValueType.TURN,), ValueType.BOOLEAN),
    "CHECK": FunctionSpec((ValueType.TURN,), ValueType.BOOLEAN),
    "CASTLE": FunctionSpec((ValueType.TURN,), ValueType.BOOLEAN),
    "TYPE": FunctionSpec((ValueType.MAN,), ValueType.MAN_TYPE),
    "FILE": FunctionSpec((ValueType.SQUARE,), ValueType.FILE),
    "RANK": FunctionSpec((ValueType.SQUARE,), ValueType.NUMBER),
    "COLOR": FunctionSpec((ValueType.SQUARE,), ValueType.SQUARE_COLOR),
    "DISTANCE": FunctionSpec((ValueType.SQUARE, ValueType.SQUARE), ValueType.NUMBER),
    "DELTA_FILE": FunctionSpec((ValueType.TURN,), ValueType.NUMBER),
    "DELTA_RANK": FunctionSpec((ValueType.TURN,), ValueType.NUMBER),
    "AND": FunctionSpec((ValueType.BOOLEAN,), ValueType.BOOLEAN, variadic=True, min_args=2),
    "OR": FunctionSpec((ValueType.BOOLEAN,), ValueType.BOOLEAN, variadic=True, min_args=2),
    "NOT": FunctionSpec((ValueType.BOOLEAN,), ValueType.BOOLEAN),
    "EQ": FunctionSpec((), ValueType.BOOLEAN, min_args=2, same_type=True),
    "NEQ": FunctionSpec((), ValueType.BOOLEAN, min_args=2, same_type=True),
    "GT": FunctionSpec((ValueType.NUMBER, ValueType.NUMBER), ValueType.BOOLEAN),
    "LT": FunctionSpec((ValueType.NUMBER, ValueType.NUMBER), ValueType.BOOLEAN),
    "GTE": FunctionSpec((ValueType.NUMBER, ValueType.NUMBER), ValueType.BOOLEAN),
    "LTE": FunctionSpec((ValueType.NUMBER, ValueType.NUMBER), ValueType.BOOLEAN),
    "IN": FunctionSpec((ValueType.MAN_TYPE, ValueType.MAN_TYPE_GROUP), ValueType.BOOLEAN),
    "ABS": FunctionSpec((ValueType.NUMBER,), ValueType.NUMBER),
}

SYMBOL_TYPES: dict[str, ValueType] = {
    "T": ValueType.TURN, "SELF": ValueType.PLAYER, "OPP": ValueType.PLAYER,
    "PAWN": ValueType.MAN_TYPE, "KNIGHT": ValueType.MAN_TYPE,
    "BISHOP": ValueType.MAN_TYPE, "ROOK": ValueType.MAN_TYPE,
    "QUEEN": ValueType.MAN_TYPE, "KING": ValueType.MAN_TYPE,
    "MINOR": ValueType.MAN_TYPE_GROUP, "MAJOR": ValueType.MAN_TYPE_GROUP,
    "PIECE": ValueType.MAN_TYPE_GROUP, "ALL": ValueType.MAN_TYPE_GROUP,
    "LIGHT": ValueType.SQUARE_COLOR, "DARK": ValueType.SQUARE_COLOR,
    **{letter: ValueType.FILE for letter in "ABCDEFGH"},
}
