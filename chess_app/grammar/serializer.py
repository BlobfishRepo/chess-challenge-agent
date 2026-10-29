"""Canonical compact serialization for grammar v1.1.0."""
from __future__ import annotations
import math
from typing import Any
from chess_app.grammar.ast import Challenge, FunctionCall, Literal, Rule, Symbol

def expression_text(node: Any) -> str:
    if isinstance(node, Symbol): return node.name
    if isinstance(node, Literal):
        if isinstance(node.value, float) and (not math.isfinite(node.value) or "e" in str(node.value).lower()):
            raise ValueError("Grammar numbers must be finite and serialize without exponent notation")
        return str(node.value)
    if isinstance(node, FunctionCall): return f"{node.name}({','.join(expression_text(a) for a in node.args)})"
    raise ValueError(f"Unsupported grammar node: {type(node).__name__}")

def rule_text(rule: Rule) -> str:
    return f"{rule.kind}({','.join(rule_text(a) if isinstance(a, Rule) else expression_text(a) for a in rule.args)})"

def challenge_text(challenge: Challenge) -> str:
    return f"CHALLENGE({','.join(rule_text(rule) for rule in challenge.rules)})"
