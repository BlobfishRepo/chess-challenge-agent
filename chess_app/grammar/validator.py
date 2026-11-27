"""Static type validation for parsed challenge expressions."""

from __future__ import annotations

import re

from chess_app.grammar.ast import Challenge, Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.registry import FUNCTIONS, SYMBOL_TYPES, ValueType

_SQUARE = re.compile(r"^[a-h][1-8]$")


class ValidationError(ValueError):
    pass


def validate_expression(expression: Expression, bindings: dict[str, ValueType] | None = None) -> ValueType:
    bindings = bindings or {}
    if isinstance(expression, Literal):
        if isinstance(expression.value, bool):
            return ValueType.BOOLEAN
        if isinstance(expression.value, (int, float)):
            return ValueType.NUMBER
        if isinstance(expression.value, str) and _SQUARE.fullmatch(expression.value):
            return ValueType.SQUARE
        raise ValidationError(f"unsupported literal {expression.value!r}")
    if isinstance(expression, Symbol):
        if expression.name in bindings: return bindings[expression.name]
        try:
            return SYMBOL_TYPES[expression.name]
        except KeyError as error:
            raise ValidationError(f"unknown symbol {expression.name!r}") from error
    if not isinstance(expression, FunctionCall):
        raise ValidationError(f"unsupported AST node {type(expression).__name__}")
    if expression.name in {"EVER_OCCURRED", "COUNT_EVENTS"}:
        if len(expression.args) != 1 or validate_expression(expression.args[0], bindings) != ValueType.BOOLEAN:
            raise ValidationError(f"{expression.name} expects one Boolean expression")
        return ValueType.BOOLEAN if expression.name == "EVER_OCCURRED" else ValueType.NUMBER
    if expression.name in {"EXISTS", "FORALL"}:
        if len(expression.args) != 3 or not isinstance(expression.args[0], Symbol):
            raise ValidationError(f"{expression.name} expects variable, collection, condition")
        variable = expression.args[0].name
        if variable in SYMBOL_TYPES or variable in bindings:
            raise ValidationError(f"variable {variable!r} shadows an existing binding or reserved symbol")
        if validate_expression(expression.args[1], bindings) != ValueType.MAN_COLLECTION:
            raise ValidationError(f"{expression.name} argument 2 expects ManCollection")
        if validate_expression(expression.args[2], {**bindings, variable: ValueType.MAN}) != ValueType.BOOLEAN:
            raise ValidationError(f"{expression.name} argument 3 expects Boolean")
        return ValueType.BOOLEAN
    if expression.name == "DEFINED":
        if len(expression.args) != 1:
            raise ValidationError("DEFINED expects exactly 1 argument")
        actual = validate_expression(expression.args[0], bindings)
        if actual not in {ValueType.OPTIONAL_TURN, ValueType.OPTIONAL_MAN_TYPE}:
            raise ValidationError("DEFINED expects a partial expression")
        return ValueType.BOOLEAN
    try:
        spec = FUNCTIONS[expression.name]
    except KeyError as error:
        raise ValidationError(f"unknown function {expression.name!r}") from error
    actual = tuple(validate_expression(argument, bindings) for argument in expression.args)
    if expression.name in {"MANS", "COUNT_MANS"}:
        if len(actual) != 2:
            raise ValidationError(f"{expression.name} expects exactly 2 arguments, got {len(actual)}")
        if actual[0] != ValueType.PLAYER:
            raise ValidationError(f"{expression.name} argument 1 expects Player, got {actual[0].value}")
        if actual[1] not in {ValueType.MAN_TYPE, ValueType.MAN_TYPE_GROUP}:
            raise ValidationError(
                f"{expression.name} argument 2 expects ManType or ManTypeGroup, got {actual[1].value}")
        return spec.return_type
    if (expression.name == "MOD" and len(expression.args) == 2
            and isinstance(expression.args[1], Literal) and expression.args[1].value == 0):
        raise ValidationError("MOD divisor cannot be the literal zero")
    underlying = {ValueType.OPTIONAL_TURN: ValueType.TURN, ValueType.OPTIONAL_MAN_TYPE: ValueType.MAN_TYPE}
    if spec.same_type:
        if len(actual) != 2:
            raise ValidationError(f"{expression.name} expects exactly 2 arguments, got {len(actual)}")
        comparable = tuple(underlying.get(item, item) for item in actual)
        if comparable[0] != comparable[1]:
            raise ValidationError(f"{expression.name} arguments must have matching types, got {actual[0].value} and {actual[1].value}")
    elif spec.variadic:
        minimum = spec.min_args or 0
        if len(actual) < minimum:
            raise ValidationError(f"{expression.name} expects at least {minimum} arguments, got {len(actual)}")
        expected = spec.argument_types[0]
        for index, item in enumerate(actual, 1):
            if underlying.get(item, item) != expected:
                raise ValidationError(f"{expression.name} argument {index} expects {expected.value}, got {item.value}")
    else:
        if len(actual) != len(spec.argument_types):
            raise ValidationError(f"{expression.name} expects exactly {len(spec.argument_types)} arguments, got {len(actual)}")
        for index, (item, expected) in enumerate(zip(actual, spec.argument_types), 1):
            if underlying.get(item, item) != expected:
                raise ValidationError(f"{expression.name} argument {index} expects {expected.value}, got {item.value}")
    return spec.return_type


def validate_rule(rule: Rule) -> Rule:
    arities = {"FORBID": (1, 1), "ACHIEVE": (1, 1), "AT_END": (1, 1), "BEFORE": (2, 2), "SEQUENCE": (2, None), "WHEN": (2, 2), "WITHIN": (2, 2), "WITHIN_AFTER": (3, 3), "EACH_BLOCK": (2, 2)}
    if rule.kind not in arities: raise ValidationError(f"unsupported rule kind {rule.kind!r}")
    low, high = arities[rule.kind]
    if len(rule.args) < low or (high is not None and len(rule.args) > high):
        raise ValidationError(f"{rule.kind} expects {'at least ' + str(low) if high is None else 'exactly ' + str(low)} arguments")
    if rule.kind in {"WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}:
        first = rule.args[0]
        if not isinstance(first, Literal) or not isinstance(first.value, int) or first.value < 1:
            raise ValidationError(f"{rule.kind} requires a positive integer ply count")
    if rule.kind == "EACH_BLOCK" and not isinstance(rule.args[1], Rule):
        raise ValidationError("EACH_BLOCK requires a nested ACHIEVE rule")
    for index, arg in enumerate(rule.args):
        if isinstance(arg, Rule):
            if rule.kind != "EACH_BLOCK" or index != 1 or arg.kind != "ACHIEVE":
                raise ValidationError("nested rules are only allowed as EACH_BLOCK(n,ACHIEVE(condition))")
            validate_rule(arg)
        elif index == 0 and rule.kind in {"WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}: continue
        elif validate_expression(arg) != ValueType.BOOLEAN:
            raise ValidationError(f"{rule.kind} argument {index + 1} requires Boolean")
    return rule


def validate_challenge(challenge: Challenge) -> Challenge:
    if not isinstance(challenge, Challenge): raise ValidationError("expected Challenge AST root")
    return Challenge(tuple(validate_rule(rule) for rule in challenge.rules))
