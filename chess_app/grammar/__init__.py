"""Public formal-challenge grammar API."""

from chess_app.grammar.ast import Challenge, Expression, FunctionCall, Literal, Rule, Symbol
from chess_app.grammar.evaluator import (
    ChallengeEvaluation, EvaluationError, UNDEFINED,
    EvaluationContext, TurnEvent,
    evaluate_challenge,
    evaluate_expression,
    evaluate_rule,
    compliant_legal_moves,
)
from chess_app.grammar.parser import ParseError, parse_challenge, parse_rule
from chess_app.grammar.validator import ValidationError, validate_challenge, validate_expression, validate_rule
from chess_app.grammar.serializer import challenge_text, expression_text, rule_text
from chess_app.grammar.reward_machine import ChallengeMonitor, PreviewResult, RewardMachine, RuleProgress, compile_reward_machines

__all__ = [
    "Challenge", "ChallengeEvaluation", "EvaluationContext", "EvaluationError", "UNDEFINED", "TurnEvent", "Expression", "FunctionCall",
    "Literal", "ParseError", "Rule", "Symbol", "ValidationError",
    "compliant_legal_moves", "evaluate_challenge", "evaluate_expression",
    "evaluate_rule", "parse_challenge", "parse_rule", "validate_challenge",
    "validate_expression", "validate_rule", "challenge_text", "expression_text", "rule_text",
    "ChallengeMonitor", "PreviewResult", "RewardMachine", "RuleProgress", "compile_reward_machines",
]
