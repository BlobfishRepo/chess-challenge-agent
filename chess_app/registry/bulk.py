"""Simple validated batch imports into the central NLP registry."""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import normalize_text, text_hash
from .approvals import annotation_review_hashes, record_approval
from .datasets import next_prefixed_id
from .operations import add_annotation
from .storage import RegistryPaths, RegistrySnapshot, write_registry
from .validation import validate_registry


def load_batch(path: Path) -> list[dict[str, Any]]:
    if path.suffix.casefold() == ".jsonl":
        rows = []
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip(): continue
                value = json.loads(line)
                if not isinstance(value, dict): raise ValueError(f"{path}:{number} must contain an object")
                rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError("Batch JSON must be an array of objects")
    return value


load_annotation_batch = load_batch


def _variant(snapshot: RegistrySnapshot, challenge_id: str, supplied: Any) -> dict[str, Any]:
    candidates = [row for row in snapshot.text_variants if row.get("challenge_id") == challenge_id]
    if isinstance(supplied, str) and supplied:
        match = next((row for row in candidates if row.get("text_variant_id") == supplied), None)
        if match is None: raise ValueError("text_variant_id is unknown or belongs to another challenge")
        return match
    canonical = [row for row in candidates if row.get("variant_type") == "canonical"]
    if len(canonical) != 1: raise ValueError("challenge does not have exactly one canonical text variant")
    return canonical[0]


def _source_annotation(snapshot: RegistrySnapshot, challenge_id: str, supplied: Any) -> dict[str, Any]:
    active = [row for row in snapshot.annotations if row.get("challenge_id") == challenge_id
              and row.get("status") == "translated" and row.get("annotation_state") != "superseded"
              and row.get("grammar")]
    if isinstance(supplied, str) and supplied:
        match = next((row for row in active if row.get("annotation_id") == supplied), None)
        if match is None: raise ValueError("source_annotation_id is not an active translated annotation for this challenge")
        return match
    if len({row["grammar"] for row in active}) != 1:
        raise ValueError("challenge does not have one unambiguous active grammar; provide source_annotation_id")
    return active[0]


def _duplicate_ids(rows: list[dict[str, Any]]) -> set[str]:
    values = [row.get("import_id") for row in rows if isinstance(row.get("import_id"), str)]
    return {value for value, count in Counter(values).items() if count > 1}


def _canonical(grammar: Any) -> str | None:
    if not isinstance(grammar, str) or not grammar.strip(): return None
    return challenge_text(validate_challenge(parse_challenge(grammar)))


def _report(batch_id: str, rows: list[dict], created: list[dict], reused: list[dict], invalid: list[dict],
            result: RegistrySnapshot) -> dict[str, Any]:
    integrity = validate_registry(result)
    if not integrity["valid"]: raise ValueError(f"Import would invalidate registry: {integrity['errors'][:5]}")
    return {"batch_id": batch_id, "input_count": len(rows), "created_count": len(created),
            "reused_count": len(reused), "invalid_count": len(invalid), "created": created,
            "reused": reused, "invalid": invalid, "integrity": integrity}


def import_annotations(snapshot: RegistrySnapshot, rows: list[dict[str, Any]], *, batch_id: str,
                       apply: bool = False, registry_root: Path | None = None) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Import rows containing challenge_id and either grammar or reason.

    Status defaults to translated when grammar is present and unsupported
    otherwise. ``replaces`` names the annotation superseded by a correction.
    """
    if not str(batch_id).strip(): raise ValueError("batch_id is required")
    batch_id = str(batch_id).strip(); result = deepcopy(snapshot)
    challenges = {row["challenge_id"] for row in result.challenges}
    duplicate_ids = _duplicate_ids(rows); created = []; reused = []; invalid = []
    for number, source in enumerate(rows, 1):
        import_id, cid = source.get("import_id"), source.get("challenge_id")
        if not isinstance(import_id, str) or not import_id.strip():
            invalid.append({"row": number, "error": "import_id is required"}); continue
        import_id = import_id.strip()
        if import_id in duplicate_ids:
            invalid.append({"row": number, "import_id": import_id, "error": "duplicate import_id in batch"}); continue
        if cid not in challenges:
            invalid.append({"row": number, "import_id": import_id, "error": f"unknown challenge_id: {cid}"}); continue
        try: variant = _variant(result, cid, source.get("text_variant_id"))
        except ValueError as error:
            invalid.append({"row": number, "import_id": import_id, "error": str(error)}); continue
        grammar = source.get("grammar")
        status = source.get("status") or ("translated" if isinstance(grammar, str) and grammar.strip() else "unsupported")
        review_fields = {"review_status", "human_reviewed", "reviewer", "approved_at",
                         "approval_id", "text_sha256", "grammar_sha256"}
        approval_requested = any(field in source for field in review_fields)
        if approval_requested and not (
            source.get("review_status") == "approved" and source.get("human_reviewed") is True
            and str(source.get("reviewer") or "").strip() and source.get("approved_at")
            and source.get("approval_id") and source.get("text_sha256") and source.get("grammar_sha256")
        ):
            invalid.append({"row": number, "import_id": import_id,
                            "error": "approved imports require review_status=approved, human_reviewed=true, "
                                     "reviewer, approved_at, approval_id, text_sha256, and grammar_sha256"})
            continue
        reference = {"batch_id": batch_id, "import_id": import_id}
        previous = next((row for row in result.annotations if row.get("source_reference") == reference), None)
        if previous is not None:
            try: incoming_grammar = _canonical(grammar)
            except (TypeError, ValueError) as error:
                invalid.append({"row": number, "import_id": import_id, "error": str(error)}); continue
            same = (previous.get("challenge_id") == cid and previous.get("text_variant_id") == variant["text_variant_id"]
                    and previous.get("status") == status and previous.get("grammar") == incoming_grammar
                    and str(previous.get("reason") or "").strip() == str(source.get("reason") or "").strip())
            if same and approval_requested:
                hashes = annotation_review_hashes(result, previous)
                review = next((row for row in result.annotation_reviews
                               if row.get("approval_id") == source.get("approval_id")), None)
                same = (previous.get("human_reviewed") is True
                        and previous.get("review_status") == "approved"
                        and previous.get("reviewer") == str(source.get("reviewer")).strip()
                        and hashes["text_sha256"] == source.get("text_sha256")
                        and hashes["grammar_sha256"] == source.get("grammar_sha256")
                        and review is not None and review.get("annotation_id") == previous["annotation_id"])
            if same: reused.append({"import_id": import_id, "annotation_id": previous["annotation_id"]})
            else: invalid.append({"row": number, "import_id": import_id,
                                  "error": "batch/import ID already exists with different content"})
            continue
        active = next((row for row in result.annotations if row.get("challenge_id") == cid
                       and row.get("text_variant_id") == variant["text_variant_id"]
                       and row.get("annotation_state") != "superseded"), None)
        replaces = source.get("replaces") or source.get("supersedes_annotation_id")
        if active is not None and replaces is None:
            invalid.append({"row": number, "import_id": import_id,
                            "error": f"active annotation {active['annotation_id']} exists; set replaces to correct it"}); continue
        try:
            candidate = deepcopy(result)
            annotation = add_annotation(
                candidate, RegistryPaths(registry_root or Path(".")), cid, variant["text_variant_id"], grammar,
                status=status, reason=str(source.get("reason") or "").strip(),
                assumptions=source.get("assumptions") or [], provenance="agent_annotation",
                annotator=str(source.get("annotator") or "ChatGPT"), notes=str(source.get("notes") or ""),
                supersedes_annotation_id=replaces, source_reference=reference,
                import_batch=batch_id, persist=False)
            if approval_requested:
                record_approval(
                    candidate, annotation["annotation_id"], approval_id=source.get("approval_id"),
                    reviewer=source.get("reviewer"), approved_at=source.get("approved_at"),
                    text_sha256=source.get("text_sha256"), grammar_sha256=source.get("grammar_sha256"),
                    batch_id=batch_id)
            result = candidate
        except (TypeError, ValueError) as error:
            invalid.append({"row": number, "import_id": import_id, "error": str(error)}); continue
        example = next(row for row in result.examples if row["annotation_id"] == annotation["annotation_id"])
        created.append({"import_id": import_id, "annotation_id": annotation["annotation_id"],
                        "example_id": example["example_id"]})
    report = _report(batch_id, rows, created, reused, invalid, result)
    if apply:
        if invalid: raise ValueError("Refusing partial import; fix every invalid row first")
        if registry_root is None: raise ValueError("Applying import requires registry_root")
        write_registry(registry_root, result)
    return result, report


def import_paraphrases(snapshot: RegistrySnapshot, rows: list[dict[str, Any]], *, batch_id: str,
                       apply: bool = False, registry_root: Path | None = None) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Import external paraphrases while preserving an active source grammar."""
    if not str(batch_id).strip(): raise ValueError("batch_id is required")
    batch_id = str(batch_id).strip(); result = deepcopy(snapshot)
    challenges = {row["challenge_id"]: row for row in result.challenges}
    duplicate_ids = _duplicate_ids(rows); created = []; reused = []; invalid = []
    for number, source in enumerate(rows, 1):
        import_id, cid, text = source.get("import_id"), source.get("challenge_id"), source.get("text")
        if not isinstance(import_id, str) or not import_id.strip():
            invalid.append({"row": number, "error": "import_id is required"}); continue
        import_id = import_id.strip()
        if import_id in duplicate_ids:
            invalid.append({"row": number, "import_id": import_id, "error": "duplicate import_id in batch"}); continue
        if cid not in challenges:
            invalid.append({"row": number, "import_id": import_id, "error": f"unknown challenge_id: {cid}"}); continue
        if not isinstance(text, str) or not text.strip():
            invalid.append({"row": number, "import_id": import_id, "error": "text is required"}); continue
        reference = {"batch_id": batch_id, "import_id": import_id}
        previous = next((row for row in result.annotations if row.get("source_reference") == reference), None)
        if previous is not None:
            previous_variant = next(row for row in result.text_variants
                                    if row["text_variant_id"] == previous["text_variant_id"])
            if previous.get("challenge_id") == cid and normalize_text(previous_variant["text"]) == normalize_text(text):
                reused.append({"import_id": import_id, "annotation_id": previous["annotation_id"]})
            else: invalid.append({"row": number, "import_id": import_id,
                                  "error": "batch/import ID already exists with different content"})
            continue
        try: source_annotation = _source_annotation(result, cid, source.get("source_annotation_id"))
        except ValueError as error:
            invalid.append({"row": number, "import_id": import_id, "error": str(error)}); continue
        if any(row["challenge_id"] == cid and normalize_text(row["text"]) == normalize_text(text)
               for row in result.text_variants):
            invalid.append({"row": number, "import_id": import_id, "error": "duplicate challenge wording"}); continue
        variant = {"text_variant_id": next_prefixed_id(result.text_variants, "text_variant_id", "TV"),
                   "challenge_id": cid, "text": text.strip(), "text_sha256": text_hash(text.strip()),
                   "variant_type": "paraphrase", "generation_method": "external_paraphrase",
                   "source_variant_id": source_annotation["text_variant_id"], "source_reference": reference}
        result.text_variants.append(variant)
        try:
            annotation = add_annotation(result, RegistryPaths(registry_root or Path(".")), cid,
                variant["text_variant_id"], source_annotation["grammar"], provenance="external_paraphrase",
                notes=str(source.get("notes") or ""), source_reference=reference,
                import_batch=batch_id, persist=False)
        except (TypeError, ValueError) as error:
            result.text_variants.pop(); invalid.append({"row": number, "import_id": import_id, "error": str(error)}); continue
        example = next(row for row in result.examples if row["annotation_id"] == annotation["annotation_id"])
        parent = next((row["example_id"] for row in result.examples
                       if row["annotation_id"] == source_annotation["annotation_id"]), None)
        example.update(generation_method="external_paraphrase", parent_example_id=parent)
        created.append({"import_id": import_id, "text_variant_id": variant["text_variant_id"],
                        "annotation_id": annotation["annotation_id"], "example_id": example["example_id"]})
    report = _report(batch_id, rows, created, reused, invalid, result)
    if apply:
        if invalid: raise ValueError("Refusing partial import; fix every invalid row first")
        if registry_root is None: raise ValueError("Applying import requires registry_root")
        write_registry(registry_root, result)
    return result, report
