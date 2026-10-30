"""Reusable mutations authorized through the central registry only."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import GRAMMAR_VERSION, text_hash
from .datasets import next_prefixed_id
from .ids import ChallengeIdAllocator, challenge_id_parts
from .storage import RegistryPaths, RegistrySnapshot, write_jsonl_atomic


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
                   grammar: str, *, provenance: str, reviewer: str | None = None,
                   human_reviewed: bool = False, notes: str = "") -> dict:
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    if text_variant_id not in variants or variants[text_variant_id]["challenge_id"] != challenge_id:
        raise ValueError("Text variant does not belong to challenge")
    parsed = parse_challenge(grammar); validate_challenge(parsed); canonical = challenge_text(parsed)
    record = {"annotation_id": next_prefixed_id(snapshot.annotations, "annotation_id", "AN"),
              "challenge_id": challenge_id, "text_variant_id": text_variant_id, "grammar_version": GRAMMAR_VERSION,
              "status": "translated", "grammar": canonical, "assumptions": [], "reason": "",
              "review_status": "approved" if human_reviewed else "machine_checked",
              "human_reviewed": human_reviewed, "reviewer": reviewer if human_reviewed else None,
              "provenance": provenance, "annotator": None, "notes": notes, "legacy_example_id": None}
    if human_reviewed and not reviewer: raise ValueError("Human-reviewed annotations require a reviewer")
    snapshot.annotations.append(record); write_jsonl_atomic(paths.annotations, snapshot.annotations); return record
