"""Explicit, hash-bound human approval records for grammar annotations."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from chess_app.grammar import parse_challenge, validate_challenge
from chess_app.nlp.contracts import text_hash

from .datasets import next_prefixed_id
from .storage import RegistrySnapshot, write_registry
from .validation import validate_registry


def _timestamp(value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("approved_at is required")
    normalized = value.strip().replace("Z", "+00:00")
    parsed = datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        raise ValueError("approved_at must include a timezone")
    return value.strip()


def annotation_review_hashes(snapshot: RegistrySnapshot, annotation: dict[str, Any]) -> dict[str, str]:
    variant = next((row for row in snapshot.text_variants
                    if row.get("text_variant_id") == annotation.get("text_variant_id")), None)
    if variant is None:
        raise ValueError(f"{annotation.get('annotation_id')}: missing text variant")
    return {"text_sha256": text_hash(variant.get("text", "")),
            "grammar_sha256": text_hash(annotation.get("grammar", ""))}


def record_approval(snapshot: RegistrySnapshot, annotation_id: str, *, approval_id: str,
                    reviewer: str, approved_at: str, text_sha256: str,
                    grammar_sha256: str, batch_id: str) -> dict[str, Any]:
    annotation = next((row for row in snapshot.annotations
                       if row.get("annotation_id") == annotation_id), None)
    if annotation is None: raise ValueError(f"Unknown annotation: {annotation_id}")
    if annotation.get("annotation_state") == "superseded":
        raise ValueError(f"{annotation_id}: annotation is superseded")
    if annotation.get("status") != "translated" or not annotation.get("grammar"):
        raise ValueError(f"{annotation_id}: only translated annotations can be approved")
    validate_challenge(parse_challenge(annotation["grammar"]))
    reviewer = str(reviewer or "").strip()
    if not reviewer: raise ValueError("reviewer is required")
    approved_at = _timestamp(approved_at)
    hashes = annotation_review_hashes(snapshot, annotation)
    if text_sha256 != hashes["text_sha256"]:
        raise ValueError(f"{annotation_id}: reviewed challenge text hash is stale or mismatched")
    if grammar_sha256 != hashes["grammar_sha256"]:
        raise ValueError(f"{annotation_id}: reviewed grammar hash is stale or mismatched")
    approval_id = str(approval_id or "").strip()
    if not approval_id: raise ValueError("approval_id is required")
    if any(row.get("approval_id") == approval_id for row in snapshot.annotation_reviews):
        raise ValueError(f"Duplicate approval_id: {approval_id}")
    if any(row.get("annotation_id") == annotation_id and row.get("decision") == "approved"
           for row in snapshot.annotation_reviews):
        raise ValueError(f"{annotation_id}: annotation already has an approval record")
    annotation.update(review_status="approved", human_reviewed=True, reviewer=reviewer)
    review = {
        "review_id": next_prefixed_id(snapshot.annotation_reviews, "review_id", "RV"),
        "approval_id": approval_id, "batch_id": batch_id,
        "annotation_id": annotation_id, "decision": "approved",
        "reviewer": reviewer, "approved_at": approved_at,
        **hashes,
    }
    snapshot.annotation_reviews.append(review)
    return review


def approve_annotations(snapshot: RegistrySnapshot, rows: list[dict[str, Any]], *, batch_id: str,
                        apply: bool = False, registry_root: Path | None = None
                        ) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Validate and optionally apply an all-or-nothing approval manifest."""
    if not str(batch_id).strip(): raise ValueError("batch_id is required")
    result = deepcopy(snapshot); created: list[dict[str, Any]] = []; invalid: list[dict[str, Any]] = []
    approval_ids = [row.get("approval_id") for row in rows]
    duplicates = {value for value in approval_ids if value and approval_ids.count(value) > 1}
    annotation_ids = [row.get("annotation_id") for row in rows]
    duplicate_annotations = {value for value in annotation_ids if value and annotation_ids.count(value) > 1}
    for number, source in enumerate(rows, 1):
        try:
            if source.get("approval_id") in duplicates:
                raise ValueError(f"duplicate approval_id in manifest: {source.get('approval_id')}")
            if source.get("annotation_id") in duplicate_annotations:
                raise ValueError(f"duplicate annotation_id in manifest: {source.get('annotation_id')}")
            review = record_approval(
                result, str(source.get("annotation_id") or "").strip(),
                approval_id=source.get("approval_id"), reviewer=source.get("reviewer"),
                approved_at=source.get("approved_at"), text_sha256=source.get("text_sha256"),
                grammar_sha256=source.get("grammar_sha256"), batch_id=str(batch_id).strip())
            created.append({"approval_id": review["approval_id"], "review_id": review["review_id"],
                            "annotation_id": review["annotation_id"]})
        except (TypeError, ValueError, KeyError) as error:
            invalid.append({"row": number, "approval_id": source.get("approval_id"), "error": str(error)})
    integrity = validate_registry(result)
    if not integrity["valid"]: raise ValueError(f"Approval would invalidate registry: {integrity['errors'][:5]}")
    report = {"batch_id": batch_id, "input_count": len(rows), "approved_count": len(created),
              "invalid_count": len(invalid), "approved": created, "invalid": invalid,
              "integrity": integrity}
    if apply:
        if invalid: raise ValueError("Refusing partial approval; fix every invalid row first")
        if registry_root is None: raise ValueError("Applying approvals requires registry_root")
        write_registry(registry_root, result)
    return result, report
