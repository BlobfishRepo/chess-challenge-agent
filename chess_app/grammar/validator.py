"""Static type validation for parsed challenge expressions."""

from __future__ import annotations

import re

from chess_app.grammar.ast import Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.registry import FUNCTIONS, SYMBOL_TYPES, ValueType

_SQUARE = re.compile(r"^[a-h][1-8]$")


class ValidationError(ValueError):
    pass


def validate_expression(expression: Expression) -> ValueType:
    if isinstance(expression, Literal):
        if isinstance(expression.value, bool):
            return ValueType.BOOLEAN
        if isinstance(expression.value, (int, float)):
            return ValueType.NUMBER
        if isinstance(expression.value, str) and _SQUARE.fullmatch(expression.value):
            return ValueType.SQUARE
        raise ValidationError(f"unsupported literal {expression.value!r}")
    if isinstance(expression, Symbol):
        try:
            return SYMBOL_TYPES[expression.name]
        except KeyError as error:
            raise ValidationError(f"unknown symbol {expression.name!r}") from error
    if not isinstance(expression, FunctionCall):
        raise ValidationError(f"unsupported AST node {type(expression).__name__}")
    try:
        spec = FUNCTIONS[expression.name]
    except KeyError as error:
        raise ValidationError(f"unknown function {expression.name!r}") from error
    actual = tuple(validate_expression(argument) for argument in expression.args)
    if spec.same_type:
        if len(actual) != 2:
            raise ValidationError(f"{expression.name} expects exactly 2 arguments, got {len(actual)}")
        if actual[0] != actual[1]:
            raise ValidationError(f"{expression.name} arguments must have matching types, got {actual[0].value} and {actual[1].value}")
    elif spec.variadic:
        minimum = spec.min_args or 0
        if len(actual) < minimum:
            raise ValidationError(f"{expression.name} expects at least {minimum} arguments, got {len(actual)}")
        expected = spec.argument_types[0]
        for index, item in enumerate(actual, 1):
            if item != expected:
                raise ValidationError(f"{expression.name} argument {index} expects {expected.value}, got {item.value}")
    else:
        if len(actual) != len(spec.argument_types):
            raise ValidationError(f"{expression.name} expects exactly {len(spec.argument_types)} arguments, got {len(actual)}")
        for index, (item, expected) in enumerate(zip(actual, spec.argument_types), 1):
            if item != expected:
                raise ValidationError(f"{expression.name} argument {index} expects {expected.value}, got {item.value}")
    return spec.return_type


def validate_rule(rule: Rule) -> Rule:
    if rule.kind != "FORBID":
        raise ValidationError(f"unsupported rule kind {rule.kind!r}")
    result = validate_expression(rule.expression)
    if result != ValueType.BOOLEAN:
        raise ValidationError(f"FORBID requires Boolean expression, got {result.value}")
    return rule


def validate_challenge(rules: tuple[Rule, ...] | list[Rule]) -> tuple[Rule, ...]:
    return tuple(validate_rule(rule) for rule in rules)
