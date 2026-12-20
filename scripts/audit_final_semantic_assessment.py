"""Conservatively audit the supplied 287-target semantic assessment."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path

from chess_app.grammar import parse_challenge
from chess_app.grammar.ast import Challenge, FunctionCall, Literal, Rule, Symbol
from chess_app.nlp.io import write_json


ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data_collection/inbox/final-expanded-semantic-assessment-reviewed.json"
OUTPUT = ROOT / "artifacts/nlp/final-expanded-semantic-audit-v1"
BASE = ROOT / "artifacts/nlp/expanded-final-benchmark-v1/semantic-assessment-export.json"
TEMPORAL = ROOT / "artifacts/nlp/expanded-test-temporal-v2/semantic-assessment-export.json"
CATEGORIES = ("Exact", "Equivalent", "Minor Error", "Partial Translation", "Major Error")


def normalized(node, bindings=None, counter=None):
    """Canonicalize only transformations proven safe by the production evaluator."""
    bindings = {} if bindings is None else bindings
    counter = [0] if counter is None else counter
    if isinstance(node, Challenge):
        return ("CHALLENGE", tuple(sorted((normalized(rule, bindings, counter) for rule in node.rules), key=repr)))
    if isinstance(node, Rule):
        return ("RULE", node.kind, tuple(normalized(arg, bindings, counter) for arg in node.args))
    if isinstance(node, Literal):
        return ("LITERAL", type(node.value).__name__, node.value)
    if isinstance(node, Symbol):
        return ("BOUND", bindings[node.name]) if node.name in bindings else ("SYMBOL", node.name)
    if node.name in {"EXISTS", "FORALL"} and isinstance(node.args[0], Symbol):
        marker = counter[0]; counter[0] += 1
        child_bindings = {**bindings, node.args[0].name: marker}
        return (node.name, ("BINDER", marker), normalized(node.args[1], bindings, counter),
                normalized(node.args[2], child_bindings, counter))
    args = [normalized(arg, bindings, counter) for arg in node.args]
    if node.name in {"AND", "OR"}:
        flat = []
        for arg in args:
            if isinstance(arg, tuple) and arg and arg[0] == node.name:
                flat.extend(arg[1:])
            else:
                flat.append(arg)
        return (node.name, *sorted(flat, key=repr))
    if node.name in {"EQ", "NEQ"}:
        args.sort(key=repr)
    return (node.name, *args)


def grammar_norm(value: dict) -> object | None:
    if not value or value.get("status") != "translated" or len(value.get("rules", [])) != 1:
        return None
    try:
        return normalized(parse_challenge(value["rules"][0]))
    except (TypeError, ValueError):
        return None


def source_rows() -> list[dict]:
    rows = []
    for path in (BASE, TEMPORAL):
        rows.extend(json.loads(path.read_text(encoding="utf-8"))["rows"])
    return rows


def aggregate(rows: list[dict]) -> dict:
    result = {}
    populations = ("natural", "synthetic_familiar", "synthetic_held_out",
                   "synthetic_held_out_temporal_supplement")
    for model in sorted({row["checkpoint_name"] for row in rows}):
        result[model] = {}
        model_rows = [row for row in rows if row["checkpoint_name"] == model]
        for population in populations:
            selected = [row for row in model_rows if row["population"] == population]
            counts = Counter(row["semantic_category"] for row in selected)
            result[model][population] = {
                "total": len(selected), "counts": {name: counts[name] for name in CATEGORIES},
                "semantic_correct": counts["Exact"] + counts["Equivalent"],
                "correct_or_locally_repairable": counts["Exact"] + counts["Equivalent"] + counts["Minor Error"],
                "static_valid": sum(row["static_valid"] for row in selected),
                "executable": sum(row["executable"] for row in selected),
                "canonical_match": sum(row["canonical_match"] for row in selected),
                "latency_seconds": sum(row["latency_seconds"] for row in selected),
            }
        held = [row for row in model_rows if row["population"] in
                {"synthetic_held_out", "synthetic_held_out_temporal_supplement"}]
        counts = Counter(row["semantic_category"] for row in held)
        result[model]["synthetic_held_out_combined"] = {
            "total": len(held), "counts": {name: counts[name] for name in CATEGORIES},
            "semantic_correct": counts["Exact"] + counts["Equivalent"],
            "correct_or_locally_repairable": counts["Exact"] + counts["Equivalent"] + counts["Minor Error"],
            "static_valid": sum(row["static_valid"] for row in held),
            "executable": sum(row["executable"] for row in held),
            "canonical_match": sum(row["canonical_match"] for row in held),
            "latency_seconds": sum(row["latency_seconds"] for row in held),
        }
    return result


def main() -> int:
    supplied_bytes = INPUT.read_bytes()
    supplied = json.loads(supplied_bytes.decode("utf-8"))
    original_rows = supplied["rows"]
    sources = source_rows()
    source_index = {(row["dataset_id"], row["example_id"], row["checkpoint_name"]): row for row in sources}
    integrity_errors = []
    immutable_fields = ("population", "challenge_id", "text_variant_id", "natural_language", "reference",
                        "raw_generation", "predicted", "validation_error", "static_valid", "executable",
                        "canonical_match", "latency_seconds")
    for row in original_rows:
        key = (row["dataset_id"], row["example_id"], row["checkpoint_name"])
        source = source_index.get(key)
        if source is None:
            integrity_errors.append({"key": key, "error": "missing source prediction"})
            continue
        changed = [field for field in immutable_fields if row.get(field) != source.get(field)]
        if changed:
            integrity_errors.append({"key": key, "error": "prediction fields differ", "fields": changed})
    if len(original_rows) != 1148 or len(source_index) != 1148:
        integrity_errors.append({"error": "prediction count mismatch", "assessment": len(original_rows),
                                 "source": len(source_index)})

    audited = deepcopy(original_rows)
    changes = []
    unsupported_equivalences = []
    for row in audited:
        old = row["semantic_category"]
        new = old
        reason = None
        if row["canonical_match"]:
            new = "Exact"; reason = "Saved canonical match; standardized reference grammar matches."
        elif not row["static_valid"] or not row["executable"]:
            new = "Major Error"; reason = "Non-valid or non-executable output under the production evaluator."
        else:
            reference_norm = grammar_norm(row["reference"])
            predicted_norm = grammar_norm(row["predicted"])
            if reference_norm is not None and reference_norm == predicted_norm:
                new = "Equivalent"
                reason = ("Production-AST equivalence after only associative/commutative AND/OR normalization, "
                          "alpha-renaming, symmetric equality, and independent top-level rule reordering.")
            elif old == "Equivalent":
                unsupported_equivalences.append({
                    "dataset_id": row["dataset_id"], "example_id": row["example_id"],
                    "checkpoint_name": row["checkpoint_name"], "explanation": row["semantic_explanation"],
                    "reference": row["reference"], "predicted": row["predicted"],
                })
        if new != old:
            changes.append({
                "dataset_id": row["dataset_id"], "population": row["population"],
                "example_id": row["example_id"], "checkpoint_name": row["checkpoint_name"],
                "old_category": old, "new_category": new, "justification": reason,
            })
            row["semantic_category"] = new
            row["semantic_explanation"] = reason
            row["semantic_reviewer"] = "Codex semantic audit"
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "preliminary-normalization-audit.json", {
        "schema": "semantic-normalization-audit-v1", "input_sha256": sha256(supplied_bytes).hexdigest(),
        "integrity_errors": integrity_errors, "automatic_changes": changes,
        "equivalence_claims_requiring_targeted_review": unsupported_equivalences,
    })
    write_json(OUTPUT / "preliminary-audited-assessment.json", {
        **{key: value for key, value in supplied.items() if key != "rows"}, "rows": audited,
    })
    write_json(OUTPUT / "preliminary-statistics.json", aggregate(audited))
    print(json.dumps({"rows": len(audited), "integrity_errors": len(integrity_errors),
                      "automatic_changes": len(changes),
                      "unsupported_equivalences": len(unsupported_equivalences)}, indent=2))
    return 1 if integrity_errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
