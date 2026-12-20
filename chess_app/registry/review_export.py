"""Deterministic export of existing translations for external human review."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from chess_app.grammar import parse_challenge, validate_challenge
from chess_app.nlp.contracts import text_hash

from .storage import RegistrySnapshot
from .validation import validate_registry


def _pretty_grammar(grammar: str) -> str:
    lines: list[str] = []; token: list[str] = []; indent = 0
    def flush() -> None:
        value = "".join(token).strip()
        if value: lines.append("  " * indent + value)
        token.clear()
    for character in grammar:
        if character == "(":
            token.append(character); flush(); indent += 1
        elif character == ",":
            flush()
        elif character == ")":
            flush(); indent -= 1; lines.append("  " * indent + character)
        else: token.append(character)
    flush()
    return "\n".join(lines)


def _is_synthetic(snapshot: RegistrySnapshot, annotation: dict[str, Any],
                  challenge: dict[str, Any], examples: list[dict[str, Any]]) -> bool:
    return (challenge.get("source") == "synthetic"
            or str(challenge.get("generation_method", "")).startswith("synthetic")
            or annotation.get("provenance") == "deterministic_synthetic"
            or any(str(row.get("generation_method", "")).startswith("synthetic") for row in examples))


def build_annotation_review_export(snapshot: RegistrySnapshot) -> dict[str, Any]:
    challenges = {row["challenge_id"]: row for row in snapshot.challenges}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    examples_by_annotation: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for example in snapshot.examples: examples_by_annotation[example["annotation_id"]].append(example)
    valid: list[dict[str, Any]] = []
    parse_results: dict[str, tuple[bool, str | None]] = {}
    for annotation in snapshot.annotations:
        if annotation.get("annotation_state") == "superseded" or annotation.get("status") != "translated": continue
        try:
            validate_challenge(parse_challenge(annotation.get("grammar")))
            parse_results[annotation["annotation_id"]] = (True, None)
        except (TypeError, ValueError) as error:
            parse_results[annotation["annotation_id"]] = (False, str(error)); continue
        challenge = challenges[annotation["challenge_id"]]
        if not _is_synthetic(snapshot, annotation, challenge,
                             examples_by_annotation.get(annotation["annotation_id"], [])):
            valid.append(annotation)
    selected_challenges = {row["challenge_id"] for row in valid}
    exported = [row for row in snapshot.annotations
                if row.get("annotation_state") != "superseded" and row.get("status") == "translated"
                and row.get("challenge_id") in selected_challenges]
    for annotation in exported:
        if annotation["annotation_id"] not in parse_results:
            try:
                validate_challenge(parse_challenge(annotation.get("grammar")))
                parse_results[annotation["annotation_id"]] = (True, None)
            except (TypeError, ValueError) as error:
                parse_results[annotation["annotation_id"]] = (False, str(error))
    by_identity: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for annotation in exported: by_identity[annotation["challenge_id"]].append(annotation)
    roots: dict[str, list[str]] = defaultdict(list)
    for challenge_id in selected_challenges:
        roots[challenges[challenge_id]["root_id"]].append(challenge_id)
    root_records = []
    for root_id in sorted(roots):
        root = challenges[root_id]
        identities = []
        for challenge_id in sorted(roots[root_id]):
            challenge = challenges[challenge_id]
            annotations = []
            for annotation in sorted(by_identity[challenge_id], key=lambda row: row["annotation_id"]):
                variant = variants[annotation["text_variant_id"]]
                parse_valid, parse_error = parse_results[annotation["annotation_id"]]
                annotations.append({
                    "annotation_id": annotation["annotation_id"],
                    "text_variant_id": annotation["text_variant_id"],
                    "annotation_text": variant["text"],
                    "grammar": annotation["grammar"],
                    "grammar_pretty": _pretty_grammar(annotation["grammar"]),
                    "assumptions": annotation.get("assumptions") or [],
                    "notes": annotation.get("notes") or "",
                    "provenance": annotation.get("provenance"),
                    "review_status": annotation.get("review_status"),
                    "human_reviewed": annotation.get("human_reviewed"),
                    "reviewer": annotation.get("reviewer"),
                    "annotation_state": annotation.get("annotation_state") or "legacy_active",
                    "supersedes_annotation_id": annotation.get("supersedes_annotation_id"),
                    "superseded_by_annotation_ids": sorted(
                        row["annotation_id"] for row in snapshot.annotations
                        if row.get("supersedes_annotation_id") == annotation["annotation_id"]),
                    "revision_number": annotation.get("revision_number") or 1,
                    "parse_type_check": {"valid": parse_valid, "error": parse_error},
                    "review_hashes": {"text_sha256": text_hash(variant["text"]),
                                      "grammar_sha256": text_hash(annotation["grammar"])},
                    "training_examples": examples_by_annotation.get(annotation["annotation_id"], []),
                })
            identities.append({
                "challenge_id": challenge_id,
                "parent_id": challenge.get("parent_id"),
                "original_challenge_text": root["challenge_text"],
                "derived_challenge_text": challenge["challenge_text"] if challenge_id != root_id else None,
                "challenge_text": challenge["challenge_text"],
                "generation_method": challenge.get("generation_method"),
                "annotations": annotations,
            })
        root_records.append({"root_challenge_id": root_id, "root_challenge_text": root["challenge_text"],
                             "challenge_identities": identities})
    grammar_groups: dict[str, list[str]] = defaultdict(list)
    assumption_ids = []; invalid = []
    for annotation in exported:
        grammar_groups[annotation["grammar"]].append(annotation["annotation_id"])
        if annotation.get("assumptions"): assumption_ids.append(annotation["annotation_id"])
        valid_parse, error = parse_results[annotation["annotation_id"]]
        if not valid_parse: invalid.append({"annotation_id": annotation["annotation_id"], "error": error})
    competing = []
    for record in root_records:
        identity_groups = []
        for identity in record["challenge_identities"]:
            ids = [item["annotation_id"] for item in identity["annotations"]]
            if len(ids) > 1:
                identity_groups.append({"challenge_id": identity["challenge_id"],
                                        "annotation_count": len(ids), "annotation_ids": ids})
        if identity_groups:
            competing.append({"root_challenge_id": record["root_challenge_id"],
                              "challenge_identities": identity_groups})
    derived = [{"root_challenge_id": record["root_challenge_id"], "challenge_id": identity["challenge_id"],
                "parent_id": identity["parent_id"], "derived_challenge_text": identity["derived_challenge_text"]}
               for record in root_records for identity in record["challenge_identities"] if identity["parent_id"]]
    integrity = validate_registry(snapshot)
    return {
        "artifact": "annotation_human_review_export_v1",
        "selection": "active translated annotations on non-synthetic identities having at least one valid translation",
        "counts": {"root_challenges": len(root_records), "challenge_identities": len(selected_challenges),
                   "exported_annotations": len(exported), "valid_annotations": len(valid),
                   "invalid_competing_annotations": len(invalid),
                   "training_example_links": sum(len(examples_by_annotation[a["annotation_id"]]) for a in exported)},
        "summary": {
            "roots_with_multiple_annotations": competing,
            "identical_grammar_annotations": [
                {"grammar": grammar, "annotation_ids": ids, "count": len(ids)}
                for grammar, ids in sorted(grammar_groups.items()) if len(ids) > 1],
            "derived_variants": derived,
            "annotations_with_assumptions": sorted(assumption_ids),
            "invalid_annotations": invalid,
            "registry_errors": integrity["errors"], "registry_warnings": integrity["warnings"],
        },
        "roots": root_records,
    }


def build_approval_template(snapshot: RegistrySnapshot, annotation_ids: list[str]) -> dict[str, Any]:
    """Create hash-bound rows while leaving the human decision fields blank."""
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    rows = []
    for annotation_id in dict.fromkeys(annotation_ids):
        annotation = annotations.get(annotation_id)
        if annotation is None: raise ValueError(f"Unknown annotation: {annotation_id}")
        if annotation.get("annotation_state") == "superseded": raise ValueError(f"Superseded annotation: {annotation_id}")
        if annotation.get("status") != "translated" or not annotation.get("grammar"):
            raise ValueError(f"Approval template requires a translated annotation: {annotation_id}")
        validate_challenge(parse_challenge(annotation["grammar"]))
        variant = variants[annotation["text_variant_id"]]
        rows.append({"approval_id": None, "annotation_id": annotation_id, "reviewer": None,
                     "approved_at": None, "text_sha256": text_hash(variant["text"]),
                     "grammar_sha256": text_hash(annotation["grammar"]),
                     "review_context": {"challenge_id": annotation["challenge_id"],
                                        "text": variant["text"], "grammar": annotation["grammar"]}})
    return {"schema": "annotation-approval-template-v1", "count": len(rows),
            "instructions": "After human semantic review, fill approval_id, reviewer, and timezone-aware approved_at. Approval remains atomic.",
            "approvals": rows}
