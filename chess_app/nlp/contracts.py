"""Versioned translation contract and deterministic compilation boundary."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any

from chess_app.grammar import FunctionCall, Literal, Rule, Symbol, parse_rule, validate_rule

GRAMMAR_VERSION = "1.0.0"
PIPELINE_VERSION = 1
# Matches the existing PPO observation contract; NLP does not import the RL stack.
MAX_GRAMMAR_BYTES = 512
STATUSES = {"translated", "ambiguous", "unsupported"}


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\u2019", "'").strip()).casefold()


def text_hash(text: str) -> str:
    """Hash the exact source text, so edits invalidate annotations."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def expression_text(node: Any) -> str:
    if isinstance(node, Symbol):
        return node.name
    if isinstance(node, Literal):
        if isinstance(node.value, float) and not math.isfinite(node.value):
            raise ValueError("Grammar numbers must be finite")
        rendered = str(node.value)
        if isinstance(node.value, float) and "e" in rendered.lower():
            raise ValueError("Grammar numbers must serialize without exponent notation")
        return rendered
    if isinstance(node, FunctionCall):
        return node.name + "(" + ",".join(expression_text(arg) for arg in node.args) + ")"
    raise ValueError(f"Unsupported grammar node: {type(node).__name__}")


def rule_text(rule: Rule) -> str:
    return rule.kind + " " + expression_text(rule.expression)


@dataclass(frozen=True)
class TranslationResult:
    status: str
    rules: tuple[str, ...] = ()
    reason: str = ""
    assumptions: tuple[str, ...] = ()
    grammar_version: str = GRAMMAR_VERSION

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"Unknown translation status: {self.status!r}")
        if self.grammar_version != GRAMMAR_VERSION:
            raise ValueError(f"Unsupported grammar version: {self.grammar_version!r}")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")
        for name in ("rules", "assumptions"):
            value = getattr(self, name)
            if not isinstance(value, tuple) or any(not isinstance(item, str) for item in value):
                raise ValueError(f"{name} must be a tuple of strings")
        if self.status == "translated":
            if not self.rules:
                raise ValueError("A translated restriction must contain at least one FORBID rule")
            compiled = tuple(validate_rule(parse_rule(text)) for text in self.rules)
            canonical = tuple(rule_text(rule) for rule in compiled)
            if len("\n".join(canonical).encode("ascii")) > MAX_GRAMMAR_BYTES:
                raise ValueError(f"Grammar exceeds the {MAX_GRAMMAR_BYTES}-byte PPO limit")
            object.__setattr__(self, "rules", canonical)
        elif self.rules or self.assumptions or not self.reason.strip():
            raise ValueError("Rejected translations require a reason and no rules or assumptions")

    @property
    def grammar(self) -> str:
        return "\n".join(self.rules)

    def compile(self) -> tuple[Rule, ...]:
        if self.status != "translated":
            raise ValueError(f"Cannot compile a {self.status} result")
        return tuple(validate_rule(parse_rule(text)) for text in self.rules)

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "grammar_version": self.grammar_version,
                "rules": list(self.rules), "assumptions": list(self.assumptions), "reason": self.reason}

    @classmethod
    def from_dict(cls, data: Any) -> TranslationResult:
        fields = {"status", "grammar_version", "rules", "assumptions", "reason"}
        if not isinstance(data, dict) or set(data) != fields:
            raise ValueError(f"Translation JSON must contain exactly {sorted(fields)}")
        if not isinstance(data["rules"], list) or not isinstance(data["assumptions"], list):
            raise ValueError("rules and assumptions must be JSON arrays")
        return cls(data["status"], tuple(data["rules"]), data["reason"],
                   tuple(data["assumptions"]), data["grammar_version"])


def model_target(result: TranslationResult) -> str:
    """A compact seq2seq target, avoiding JSON punctuation/tokenizer ambiguity."""
    if result.assumptions:
        raise ValueError("Resolve assumptions before creating a supervised target")
    body = result.grammar if result.status == "translated" else result.reason
    return result.status.upper() + "\n" + body


def parse_model_output(text: str) -> TranslationResult:
    # Tokenizers may normalize newlines. FORBID still delimits individual rules.
    match = re.fullmatch(r"\s*(TRANSLATED|AMBIGUOUS|UNSUPPORTED)\s+(.+?)\s*", text, re.DOTALL)
    if not match:
        raise ValueError("Model output must start with TRANSLATED, AMBIGUOUS, or UNSUPPORTED")
    status, body = match.group(1).lower(), match.group(2)
    if status == "translated":
        from chess_app.grammar import parse_challenge, validate_challenge
        rules = validate_challenge(parse_challenge(body))
        return TranslationResult(status, tuple(rule_text(rule) for rule in rules))
    return TranslationResult(status, reason=body)


def meaning_key(result: TranslationResult) -> str:
    """Syntactic reference identity, not a theorem of logical equivalence."""
    return json.dumps([result.status, sorted(set(result.rules))], separators=(",", ":"))
