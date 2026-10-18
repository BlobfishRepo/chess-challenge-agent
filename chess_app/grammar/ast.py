"""Generic immutable syntax tree nodes for challenge specifications."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypeAlias


@dataclass(frozen=True, slots=True)
class Symbol:
    name: str


@dataclass(frozen=True, slots=True)
class Literal:
    value: int | float | str


@dataclass(frozen=True, slots=True)
class FunctionCall:
    name: str
    args: tuple[Expression, ...]


Expression: TypeAlias = Symbol | Literal | FunctionCall


@dataclass(frozen=True, slots=True)
class Rule:
    kind: str
    expression: Expression
