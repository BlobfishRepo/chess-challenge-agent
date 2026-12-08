"""Reusable mutations authorized through the central registry only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult, text_hash
from .datasets import next_prefixed_id
from .ids import ChallengeIdAllocator, challenge_id_parts
from .storage import RegistryPaths, RegistrySnapshot, write_jsonl_atomic
from .validation import is_wording_revision, validate_registry


def _next_variant(snapshot: RegistrySnapshot) -> str: return next_prefixed_id(snapshot.text_variants, "text_variant_id", "TV")


def add_challenge(snapshot: RegistrySnapshot, paths: RegistryPaths, text: str, *, source: str,
                  generation_method: str = "manually_authored", parent_id: str | None = None,
                  source_reference: dict[str, Any] | None = None) -> tuple[dict, dict]:
    if not text.strip(): raise ValueError("Challenge text cannot be empty")
    allocator = ChallengeIdAllocator({row["challenge_id"] for row in snapshot.challenges} |
                                     {row["challenge_id"] for row in snapshot.legacy_ids})
    if parent_id is None:
        cid = allocator.allocate_root(); root = cid
    else:
        existing = {row["challenge_id"]: row for row in snapshot.challenges}
        if parent_id not in existing: raise ValueError(f"Unknown parent challenge: {parent_id}")
        cid = allocator.allocate_derived(parent_id); root = challenge_id_parts(parent_id)[0]
    record = {"challenge_id": cid, "parent_id": parent_id, "root_id": root, "challenge_text": text.strip(),
              "source": source, "generation_method": generation_method, "source_reference": source_reference,
              "created_at": datetime.now(timezone.utc).isoformat(), "status": "active",
              "implementation": {"phase": "", "grammar_support": "Pending", "agent_support": "Pending", "difficulty": ""}}
    variant = {"text_variant_id": _next_variant(snapshot), "challenge_id": cid, "text": text.strip(),
               "text_sha256": text_hash(text.strip()), "variant_type": "canonical", "generation_method": generation_method,
               "source_variant_id": None, "source_reference": source_reference}
    snapshot.challenges.append(record); snapshot.text_variants.append(variant)
    write_jsonl_atomic(paths.challenges, sorted(snapshot.challenges, key=lambda row: row["challenge_id"]))
    write_jsonl_atomic(paths.text_variants, snapshot.text_variants)
    return record, variant


def add_paraphrase(snapshot: RegistrySnapshot, paths: RegistryPaths, challenge_id: str, text: str, *,
                   source_variant_id: str | None = None, generation_method: str = "manually_authored") -> dict:
    if challenge_id not in {row["challenge_id"] for row in snapshot.challenges}: raise ValueError(f"Unknown challenge: {challenge_id}")
    if source_variant_id is not None and source_variant_id not in {row["text_variant_id"] for row in snapshot.text_variants}:
        raise ValueError(f"Unknown source variant: {source_variant_id}")
    record = {"text_variant_id": _next_variant(snapshot), "challenge_id": challenge_id, "text": text.strip(),
              "text_sha256": text_hash(text.strip()), "variant_type": "paraphrase",
              "generation_method": generation_method, "source_variant_id": source_variant_id, "source_reference": None}
    snapshot.text_variants.append(record); write_jsonl_atomic(paths.text_variants, snapshot.text_variants); return record


def add_annotation(snapshot: RegistrySnapshot, paths: RegistryPaths, challenge_id: str, text_variant_id: str,
                   grammar: str | None = None, *, status: str = "translated", reason: str = "",
                   assumptions: list[str] | None = None, provenance: str,
                   notes: str = "",
                   supersedes_annotation_id: str | None = None,
                   annotator: str | None = None, source_reference: dict[str, Any] | None = None,
                   import_batch: str | None = None, persist: bool = True,
                   defer_snapshot_validation: bool = False) -> dict:
    """Create one annotation and its training-example link as a single operation."""
    if persist and defer_snapshot_validation:
        raise ValueError("Persisted annotations require immediate snapshot validation")
    challenges = {row["challenge_id"]: row for row in snapshot.challenges}
    if challenge_id not in challenges:
        raise ValueError(f"Unknown challenge: {challenge_id}")
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    if text_variant_id not in variants or variants[text_variant_id]["challenge_id"] != challenge_id:
        raise ValueError("Text variant does not belong to challenge")
    assumptions = list(assumptions or [])
    if status == "translated":
        if not isinstance(grammar, str) or not grammar.strip():
            raise ValueError("Translated annotations require grammar")
        parsed = parse_challenge(grammar); validate_challenge(parsed); canonical = challenge_text(parsed)
        target = TranslationResult("translated", (canonical,), assumptions=tuple(assumptions))
    elif status in {"unsupported", "ambiguous"}:
        if grammar not in {None, ""}:
            raise ValueError(f"{status.capitalize()} annotations cannot contain grammar")
        if assumptions:
            raise ValueError(f"{status.capitalize()} annotations cannot contain assumptions")
        target = TranslationResult(status, reason=reason)
        canonical = None
    else:
        raise ValueError("Annotation status must be translated, unsupported, or ambiguous")
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    prior = None
    prior_state_marker: tuple[bool, Any] | None = None
    revision = 1
    if supersedes_annotation_id is not None:
        prior = annotations.get(supersedes_annotation_id)
        if prior is None:
            raise ValueError(f"Unknown superseded annotation: {supersedes_annotation_id}")
        if prior.get("challenge_id") != challenge_id or (
                prior.get("text_variant_id") != text_variant_id
                and not is_wording_revision(variants[text_variant_id], prior.get("text_variant_id"))):
            raise ValueError("A revision must keep the same challenge and text variant or use its explicit wording revision")
        if prior.get("annotation_state") == "superseded":
            raise ValueError("Cannot revise an annotation that is already superseded")
        revision = int(prior.get("revision_number") or 1) + 1
    elif any(row.get("annotation_state") == "active" and row.get("challenge_id") == challenge_id
             and row.get("text_variant_id") == text_variant_id for row in snapshot.annotations):
        raise ValueError("An active annotation already exists; create an explicit revision")

    default_review_status = ("needs_review" if provenance == "human_annotation" else
                             "reference" if provenance == "developer_seed" else "machine_checked")
    record = {"annotation_id": next_prefixed_id(snapshot.annotations, "annotation_id", "AN"),
              "challenge_id": challenge_id, "text_variant_id": text_variant_id, "grammar_version": GRAMMAR_VERSION,
              "status": target.status, "grammar": canonical, "assumptions": assumptions,
              "reason": target.reason, "annotation_state": "active",
              "supersedes_annotation_id": supersedes_annotation_id, "revision_number": revision,
              "review_status": default_review_status, "human_reviewed": False, "reviewer": None,
              "provenance": provenance, "annotator": annotator, "notes": notes, "legacy_example_id": None,
              "source_reference": source_reference, "import_batch": import_batch}
    example = {"example_id": next_prefixed_id(snapshot.examples, "example_id", "EX"),
               "challenge_id": challenge_id, "root_id": challenges[challenge_id]["root_id"],
               "text_variant_id": text_variant_id, "annotation_id": record["annotation_id"],
               "generation_method": "registry_annotation", "generation_run_id": None,
               "legacy_example_id": None}
    if prior is not None:
        prior_state_marker = ("annotation_state" in prior, prior.get("annotation_state"))
        prior["annotation_state"] = "superseded"
    snapshot.annotations.append(record)
    snapshot.examples.append(example)
    integrity = None if defer_snapshot_validation else validate_registry(snapshot)
    if integrity is not None and not integrity["valid"]:
        snapshot.annotations.pop(); snapshot.examples.pop()
        if prior is not None and prior_state_marker is not None:
            existed, value = prior_state_marker
            if existed: prior["annotation_state"] = value
            else: prior.pop("annotation_state", None)
        raise ValueError(f"Annotation would invalidate registry: {integrity['errors'][:3]}")
    if persist:
        write_jsonl_atomic(paths.annotations, snapshot.annotations)
        write_jsonl_atomic(paths.examples, snapshot.examples)
    return record


def revise_annotation(snapshot: RegistrySnapshot, paths: RegistryPaths, annotation_id: str,
                      grammar: str | None = None, *, status: str = "translated", reason: str = "",
                      assumptions: list[str] | None = None, provenance: str,
                      notes: str = "", annotator: str | None = None,
                      source_reference: dict[str, Any] | None = None,
                      import_batch: str | None = None, persist: bool = True,
                      text_variant_id: str | None = None) -> dict:
    """Append a revision while preserving the superseded annotation and examples."""
    prior = next((row for row in snapshot.annotations if row["annotation_id"] == annotation_id), None)
    if prior is None:
        raise ValueError(f"Unknown annotation: {annotation_id}")
    return add_annotation(
        snapshot, paths, prior["challenge_id"], text_variant_id or prior["text_variant_id"], grammar,
        status=status, reason=reason, assumptions=assumptions, provenance=provenance,
        notes=notes,
        supersedes_annotation_id=annotation_id, annotator=annotator,
        source_reference=source_reference, import_batch=import_batch, persist=persist)
