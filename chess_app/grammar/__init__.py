"""Public formal-challenge grammar API."""

from chess_app.grammar.ast import Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.evaluator import (
    ChallengeEvaluation,
    EvaluationContext,
    evaluate_challenge,
    evaluate_expression,
    evaluate_rule,
    compliant_legal_moves,
)
from chess_app.grammar.parser import ParseError, parse_challenge, parse_rule
from chess_app.grammar.validator import ValidationError, validate_challenge, validate_expression, validate_rule

__all__ = [
    "ChallengeEvaluation", "EvaluationContext", "Expression", "FunctionCall",
    "Literal", "ParseError", "Rule", "Symbol", "ValidationError",
    "compliant_legal_moves", "evaluate_challenge", "evaluate_expression",
    "evaluate_rule", "parse_challenge", "parse_rule", "validate_challenge",
    "validate_expression", "validate_rule",
]
