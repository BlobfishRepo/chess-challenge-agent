"""Matched constrained/unconstrained evaluation for positive grammar examples."""

from __future__ import annotations

from statistics import mean, median
import re
import time
from typing import Any, Iterable

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import TranslationResult

_TRANSLATED = re.compile(r"\s*TRANSLATED(?:\s+|(?=CHALLENGE\s*\())(.+?)\s*", re.DOTALL)


def _assess(raw: str, expected: str) -> dict[str, Any]:
    match = _TRANSLATED.fullmatch(raw)
    syntax_valid = static_valid = exact_match = False
    if match:
        try:
            parsed = parse_challenge(match.group(1))
            syntax_valid = True
            try:
                canonical = challenge_text(validate_challenge(parsed))
                static_valid = True
                exact_match = canonical == expected
            except ValueError:
                pass
        except ValueError:
            pass
    return {"syntax_valid": syntax_valid, "static_valid": static_valid, "exact_match": exact_match}


def compare_decoding(translator, rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Evaluate both modes on the same ordered, translated reference rows."""
    examples = []
    for row in rows:
        expected_result = TranslationResult.from_dict(row["target"])
        if expected_result.status != "translated": continue
        item = {"example_id": row.get("example_id"), "text": row["text"], "expected": expected_result.grammar}
        for constrained in (False, True):
            started = time.perf_counter()
            diagnostic = translator.inspect(row["text"], constrained=constrained)
            latency = time.perf_counter() - started
            raw = diagnostic.get("raw_generation") or ""
            item["constrained" if constrained else "unconstrained"] = {
                **_assess(raw, expected_result.grammar), "latency_seconds": latency,
                "finished": bool(diagnostic.get("finished")),
                "failure": diagnostic.get("validation_error"),
                "constraint_failure": bool(diagnostic.get("constraint_failure")),
                "output_characters": len(raw), "raw_generation": raw,
            }
        examples.append(item)
    modes = {}
    for mode in ("unconstrained", "constrained"):
        values = [row[mode] for row in examples]
        count = len(values)
        modes[mode] = {
            "examples": count,
            "syntax_validity_rate": mean(row["syntax_valid"] for row in values) if values else 0.0,
            "static_validation_rate": mean(row["static_valid"] for row in values) if values else 0.0,
            "exact_match_accuracy": mean(row["exact_match"] for row in values) if values else 0.0,
            "mean_generation_latency_seconds": mean(row["latency_seconds"] for row in values) if values else 0.0,
            "median_generation_latency_seconds": median(row["latency_seconds"] for row in values) if values else 0.0,
            "failure_count": sum(bool(row["failure"]) for row in values),
            "truncation_count": sum(not row["finished"] for row in values),
            "constraint_failure_count": sum(row["constraint_failure"] for row in values),
            "mean_output_characters": mean(row["output_characters"] for row in values) if values else 0.0,
        }
    return {"metrics": modes, "examples": examples,
            "limitations": "Exact match is canonical syntactic identity, not semantic equivalence. Only translated references are compared."}
