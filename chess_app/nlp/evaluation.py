"""Translation metrics against explicit labels and legal-move reference behavior."""

from __future__ import annotations

from collections import Counter
from statistics import mean
from typing import Callable, Protocol

from chess_app.grammar import EvaluationContext, evaluate_challenge
from chess_app.nlp.contracts import TranslationResult, meaning_key
from chess_app.nlp.dataset import validate_example, validate_fixture


class Translator(Protocol):
    def translate(self, text: str) -> TranslationResult: ...


def evaluate_examples(rows: list[dict], translator: Translator, *,
                      progress: Callable[[int, dict], None] | None = None) -> dict:
    if not rows:
        raise ValueError("Cannot evaluate an empty dataset")
    details = []
    for index, row in enumerate(rows, 1):
        if progress is not None:
            progress(index, row)
        # Carry the same registry-only fixture exceptions through evaluation.
        # Rows without fixtures still contribute to canonical metrics.
        validate_example(row, allow_registry_legacy=True, allow_registry_nlp_machine_checked=True)
        expected = TranslationResult.from_dict(row["target"])
        prediction = None
        error = None
        try:
            prediction = translator.translate(row["text"])
            if not isinstance(prediction, TranslationResult):
                raise ValueError("Translator did not return TranslationResult")
        except ValueError as problem:
            error = str(problem)
        actual_status = prediction.status if prediction else "invalid"
        valid_translation = prediction is not None and prediction.status == "translated"
        reference_rules = expected.compile() if expected.status == "translated" else ()
        candidate_rules = prediction.compile() if valid_translation else ()
        fixture_results = []
        behavior = []
        positions: set[tuple[str, bool]] = set()
        for case in row["fixtures"]:
            board, move, color = validate_fixture(case)
            predicted_violation = evaluate_challenge(candidate_rules, EvaluationContext(board, move, color)).violated if valid_translation else None
            fixture_results.append({**case, "predicted_violated": predicted_violation,
                                    "correct": predicted_violation == case["violated"]})
            position = (board.fen(), color)
            if position in positions:
                continue
            positions.add(position)
            for legal_move in board.legal_moves:
                context = EvaluationContext(board, legal_move, color)
                wanted = evaluate_challenge(reference_rules, context).violated
                got = evaluate_challenge(candidate_rules, context).violated if valid_translation else None
                behavior.append({"reference_violated": wanted, "correct": got == wanted})
        forbidden_recall = _class_accuracy(behavior, True)
        allowed_accuracy = _class_accuracy(behavior, False)
        balanced_accuracy = _average([value for value in (forbidden_recall, allowed_accuracy) if value is not None])
        details.append({"example_id": row["example_id"], "group_id": row["group_id"], "text": row["text"],
                        "expected": expected.to_dict(), "prediction": prediction.to_dict() if prediction else None,
                        "error": error, "actual_status": actual_status, "status_correct": actual_status == expected.status,
                        "canonical_match": prediction is not None and meaning_key(prediction) == meaning_key(expected),
                        "fixtures": fixture_results, "legal_move_comparisons": len(behavior),
                        "behavior_accuracy": mean(item["correct"] for item in behavior) if behavior else None,
                        "forbidden_move_recall": forbidden_recall,
                        "allowed_move_accuracy": allowed_accuracy,
                        "balanced_behavior_accuracy": balanced_accuracy})
    return {"metrics": summarize_details(details), "details": details,
            "limitations": "Behavior agreement is sampled, not proof of equivalence. Seed references and the template baseline share developer design; seed scores are wiring diagnostics."}


def summarize_details(details: list[dict]) -> dict:
    confusion = Counter(f"{row['expected']['status']}->{row['actual_status']}" for row in details)
    supported = [row for row in details if row["expected"]["status"] == "translated"]
    rejected = [row for row in details if row["expected"]["status"] != "translated"]
    fixtures = [case for row in supported for case in row["fixtures"]]
    return {"examples": len(details), "status_accuracy": mean(row["status_correct"] for row in details),
              "canonical_match_rate": mean(row["canonical_match"] for row in details),
              "invalid_outputs": sum(row["error"] is not None for row in details),
              "supported_examples": len(supported), "rejected_examples": len(rejected),
              "executable_rate_on_supported": _average([row["prediction"] is not None and row["prediction"]["status"] == "translated" for row in supported]),
              "false_acceptance_rate": _average([row["prediction"] is not None and row["prediction"]["status"] == "translated" for row in rejected]),
              "fixture_count": len(fixtures), "fixture_accuracy": _average([case["correct"] for case in fixtures]),
              "macro_behavior_accuracy": _average([row["behavior_accuracy"] for row in supported]),
              "macro_balanced_behavior_accuracy": _average([row["balanced_behavior_accuracy"] for row in supported]),
              "macro_forbidden_move_recall": _average([row["forbidden_move_recall"] for row in supported if row["forbidden_move_recall"] is not None]),
              "macro_allowed_move_accuracy": _average([row["allowed_move_accuracy"] for row in supported if row["allowed_move_accuracy"] is not None]),
              "status_confusion": dict(confusion)}


def _average(values: list) -> float | None:
    # Fixture-backed behavior is unavailable for valid grammar rows without move
    # fixtures. Missing evidence is neither success nor failure.
    available = [value for value in values if value is not None]
    return mean(available) if available else None


def _class_accuracy(behavior: list[dict], violated: bool) -> float | None:
    return _average([item["correct"] for item in behavior if item["reference_violated"] == violated])
