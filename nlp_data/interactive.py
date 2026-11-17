"""Dependency-free interactive interface for the NLP registry workflow."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Callable

from chess_app.registry.storage import RegistrySnapshot, load_registry
from chess_app.registry.validation import validate_registry


Input = Callable[[str], str]
Output = Callable[[str], None]


def _emit_json(value: object, output: Output) -> None:
    output(json.dumps(value, indent=2, ensure_ascii=False))


def format_main_menu() -> str:
    return (
        "\nNLP Data Registry\n\n"
        "1. Import translations or corrections\n"
        "2. Validate data\n"
        "3. Inspect challenge\n"
        "4. Inspect recent imports\n"
        "5. Exit"
    )


def inspect_challenge(snapshot: RegistrySnapshot, challenge_id: str) -> dict[str, Any]:
    """Build a read-only challenge, annotation, and revision-history view."""
    challenge_id = challenge_id.strip().upper()
    challenge = next((row for row in snapshot.challenges
                      if row.get("challenge_id") == challenge_id), None)
    if challenge is None:
        raise ValueError(f"Unknown challenge: {challenge_id}")
    variants = [row for row in snapshot.text_variants
                if row.get("challenge_id") == challenge_id]
    canonical = [row for row in variants if row.get("variant_type") == "canonical"]
    annotations = [row for row in snapshot.annotations
                   if row.get("challenge_id") == challenge_id]
    active = [row for row in annotations
              if row.get("annotation_state") != "superseded"]

    def annotation_view(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "annotation_id": row.get("annotation_id"),
            "text_variant_id": row.get("text_variant_id"),
            "status": row.get("status"),
            "grammar": row.get("grammar"),
            "assumptions": row.get("assumptions") or [],
            "annotation_state": row.get("annotation_state") or "legacy_active",
            "revision_number": row.get("revision_number") or 1,
            "supersedes_annotation_id": row.get("supersedes_annotation_id"),
            "import_batch": row.get("import_batch"),
            "source_reference": row.get("source_reference"),
            "review_status": row.get("review_status"),
            "notes": row.get("notes") or "",
        }

    return {
        "challenge_id": challenge_id,
        "canonical_text": challenge.get("challenge_text"),
        "canonical_variants": [
            {"text_variant_id": row.get("text_variant_id"), "text": row.get("text")}
            for row in canonical
        ],
        "active_annotations": [annotation_view(row) for row in active],
        "revision_history": [annotation_view(row) for row in annotations],
    }


def inspect_imports(snapshot: RegistrySnapshot, limit: int = 10) -> dict[str, Any]:
    """Summarize applied imports using provenance already stored on annotations."""
    batches: dict[str, list[dict[str, Any]]] = {}
    order: list[str] = []
    for annotation in snapshot.annotations:
        reference = annotation.get("source_reference") or {}
        batch_id = annotation.get("import_batch") or reference.get("batch_id")
        if not batch_id:
            continue
        if batch_id not in batches:
            batches[batch_id] = []
            order.append(batch_id)
        batches[batch_id].append(annotation)
    recent = []
    for batch_id in reversed(order[-limit:]):
        rows = batches[batch_id]
        recent.append({
            "batch_id": batch_id,
            "annotation_count": len(rows),
            "status_counts": dict(Counter(row.get("status") for row in rows)),
            "annotation_ids": [row.get("annotation_id") for row in rows],
            "import_ids": [
                (row.get("source_reference") or {}).get("import_id") for row in rows
                if (row.get("source_reference") or {}).get("import_id")
            ],
            "replacement_count": sum(bool(row.get("supersedes_annotation_id")) for row in rows),
        })
    return {
        "recent_applied_batches": recent,
        "note": "Only applied imports are persisted; dry-run reports are not stored.",
    }


def run_interactive(
    *,
    registry_root: Path,
    repository_root: Path,
    batch_operation: Callable[[str, Path, str, bool], tuple[dict, int]],
    input_func: Input = input,
    output: Output = print,
) -> int:
    """Run the menu until explicitly exited or input is closed."""
    while True:
        output(format_main_menu())
        try:
            choice = input_func("Select an option: ").strip()
        except (EOFError, KeyboardInterrupt):
            output("\nExiting.")
            return 0
        try:
            if choice == "1":
                supplied = input_func("Translation JSON/JSONL file (blank to cancel): ").strip()
                if not supplied:
                    output("[CANCELLED] No file selected.")
                    continue
                batch_id = input_func("Batch ID (blank to cancel): ").strip()
                if not batch_id:
                    output("[CANCELLED] Batch ID is required.")
                    continue
                path = Path(supplied)
                report, _ = batch_operation("import-translations", path, batch_id, False)
                output("[DRY RUN] No registry files were changed.")
                _emit_json(report, output)
                if report.get("invalid_count"):
                    output("[ERROR] Invalid rows must be fixed before this batch can be applied.")
                    continue
                confirmation = input_func("Type APPLY to write this batch, or press Enter to cancel: ").strip()
                if confirmation != "APPLY":
                    output("[CANCELLED] Dry-run complete; nothing was applied.")
                    continue
                applied, code = batch_operation("import-translations", path, batch_id, True)
                _emit_json(applied, output)
                output("[OK] Import applied." if code == 0 else "[ERROR] Import was not applied.")
            elif choice == "2":
                report = validate_registry(load_registry(registry_root), repository_root)
                _emit_json(report, output)
                output("[OK] Registry validation passed." if report["valid"]
                       else "[ERROR] Registry validation failed.")
            elif choice == "3":
                challenge_id = input_func("Challenge ID: ").strip()
                _emit_json(inspect_challenge(load_registry(registry_root), challenge_id), output)
            elif choice == "4":
                _emit_json(inspect_imports(load_registry(registry_root)), output)
            elif choice == "5":
                output("Exiting.")
                return 0
            else:
                output("[ERROR] Please enter a number from 1 to 5.")
        except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
            output(f"[ERROR] {error}")
