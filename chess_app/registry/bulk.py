"""Validated, deduplicating import of externally prepared challenge/grammar pairs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import json
from collections import Counter
from typing import Any

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import GRAMMAR_VERSION, normalize_text, text_hash
from .datasets import next_prefixed_id
from .ids import ChallengeIdAllocator, challenge_id_parts
from .storage import RegistryPaths, RegistrySnapshot, write_registry
from .validation import validate_registry
from .operations import add_annotation


ANNOTATION_PROVENANCE = {
    "human_annotation", "agent_annotation", "developer_seed",
    "deterministic_synthetic", "external_paraphrase",
}


def load_annotation_batch(path: Path) -> list[dict[str, Any]]:
    """Load a registry annotation batch from JSON or JSONL without mutating it."""
    if path.suffix.casefold() == ".jsonl":
        rows = []
        with path.open(encoding="utf-8-sig") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"{path}:{number} must contain an object")
                rows.append(value)
        return rows
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(value, list) or not all(isinstance(row, dict) for row in value):
        raise ValueError("Annotation batch JSON must be an array of objects")
    return value


def _annotation_target(row: dict[str, Any]) -> tuple[Any, ...]:
    grammar = _safe_canonical(row.get("grammar")) if row.get("grammar") else None
    return (row.get("status"), grammar, tuple(row.get("assumptions") or []),
            str(row.get("reason") or "").strip())


def import_annotations(snapshot: RegistrySnapshot, rows: list[dict[str, Any]], *, batch_id: str,
                       apply: bool = False, registry_root: Path | None = None) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Validate and append registry-native annotation rows, including revisions.

    Rows address existing challenge/text-variant IDs. Reimports with the same
    batch/import ID and identical payload are no-ops; conflicting reuse is
    rejected. No challenge identity is inferred or allocated here.
    """
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ValueError("batch_id is required")
    batch_id = batch_id.strip()
    result = deepcopy(snapshot)
    challenges = {row["challenge_id"]: row for row in result.challenges}
    variants = {row["text_variant_id"]: row for row in result.text_variants}
    import_ids = [row.get("import_id") for row in rows if isinstance(row.get("import_id"), str)]
    duplicate_ids = {value for value, count in Counter(import_ids).items() if count > 1}
    created: list[dict[str, str]] = []
    reused: list[dict[str, str]] = []
    invalid: list[dict[str, Any]] = []

    for index, source in enumerate(rows, 1):
        import_id = source.get("import_id")
        if not isinstance(import_id, str) or not import_id.strip():
            invalid.append({"row": index, "import_id": import_id, "error": "import_id is required"})
            continue
        import_id = import_id.strip()
        if import_id in duplicate_ids:
            invalid.append({"row": index, "import_id": import_id, "error": "duplicate import_id in batch"})
            continue
        cid, vid = source.get("challenge_id"), source.get("text_variant_id")
        if cid not in challenges:
            invalid.append({"row": index, "import_id": import_id, "error": f"unknown challenge_id: {cid}"})
            continue
        if vid not in variants or variants[vid].get("challenge_id") != cid:
            invalid.append({"row": index, "import_id": import_id,
                            "error": "text_variant_id is unknown or belongs to another challenge"})
            continue
        status = source.get("status")
        if status not in {"translated", "unsupported", "ambiguous"}:
            invalid.append({"row": index, "import_id": import_id, "error": "invalid annotation status"})
            continue
        provenance = source.get("provenance", "human_annotation")
        if provenance not in ANNOTATION_PROVENANCE:
            invalid.append({"row": index, "import_id": import_id, "error": "invalid provenance"})
            continue
        human_reviewed = source.get("human_reviewed", False)
        if not isinstance(human_reviewed, bool):
            invalid.append({"row": index, "import_id": import_id, "error": "human_reviewed must be boolean"})
            continue
        source_reference = {"batch_id": batch_id, "import_id": import_id}
        previous = [row for row in result.annotations
                    if row.get("source_reference") == source_reference]
        supplied_target = (status,
                           _safe_canonical(source.get("grammar")) if source.get("grammar") else None,
                           tuple(source.get("assumptions") or []), str(source.get("reason") or "").strip())
        if previous:
            existing = previous[0]
            if (existing.get("challenge_id"), existing.get("text_variant_id"), _annotation_target(existing)) == (cid, vid, supplied_target):
                example = next(row for row in result.examples if row.get("annotation_id") == existing["annotation_id"])
                reused.append({"import_id": import_id, "annotation_id": existing["annotation_id"],
                               "example_id": example["example_id"]})
            else:
                invalid.append({"row": index, "import_id": import_id,
                                "error": "batch/import ID already exists with different content"})
            continue
        supersedes = source.get("supersedes_annotation_id")
        active = next((row for row in result.annotations
                       if row.get("challenge_id") == cid and row.get("text_variant_id") == vid
                       and row.get("annotation_state") == "active"), None)
        if supersedes is None and active is not None:
            if _annotation_target(active) == supplied_target:
                example = next(row for row in result.examples if row.get("annotation_id") == active["annotation_id"])
                reused.append({"import_id": import_id, "annotation_id": active["annotation_id"],
                               "example_id": example["example_id"]})
            else:
                invalid.append({"row": index, "import_id": import_id,
                                "error": f"active annotation {active['annotation_id']} exists; supersedes_annotation_id is required"})
            continue
        before = len(result.examples)
        try:
            annotation = add_annotation(
                result, RegistryPaths(registry_root or Path(".")), cid, vid, source.get("grammar"),
                status=status, reason=str(source.get("reason") or "").strip(),
                assumptions=source.get("assumptions") or [], provenance=provenance,
                reviewer=source.get("reviewer"), human_reviewed=human_reviewed,
                notes=str(source.get("notes") or ""), supersedes_annotation_id=supersedes,
                annotator=source.get("annotator"), source_reference=source_reference,
                import_batch=batch_id, persist=False)
        except (ValueError, TypeError) as error:
            invalid.append({"row": index, "import_id": import_id, "error": str(error)})
            continue
        example = result.examples[before]
        created.append({"import_id": import_id, "annotation_id": annotation["annotation_id"],
                        "example_id": example["example_id"]})

    integrity = validate_registry(result)
    if not integrity["valid"]:
        raise ValueError(f"Annotation import would invalidate registry: {integrity['errors'][:5]}")
    report = {"batch_id": batch_id, "input_count": len(rows), "created_count": len(created),
              "reused_count": len(reused), "invalid_count": len(invalid),
              "created": created, "reused": reused, "invalid": invalid, "integrity": integrity}
    if apply:
        if registry_root is None:
            raise ValueError("Applying import requires registry_root")
        write_registry(registry_root, result)
    return result, report


def import_pairs(snapshot: RegistrySnapshot, rows: list[dict], *, apply: bool = False,
                 registry_root: Path | None = None, reviewer: str | None = None) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Plan or apply an import. Invalid rows remain reported and unmodified."""
    result = deepcopy(snapshot)
    challenges = {row["challenge_id"]: row for row in result.challenges}
    variants = {row["text_variant_id"]: row for row in result.text_variants}
    allocator = ChallengeIdAllocator(set(challenges) | {row["challenge_id"] for row in result.legacy_ids})
    imported_examples, reused_examples, invalid, remapped = [], [], [], []
    legacy_map = {row["legacy_id"]: row["challenge_id"] for row in result.legacy_ids}

    def canonical(value: str) -> str:
        return challenge_text(validate_challenge(parse_challenge(value)))

    for source in rows:
        external_id = source.get("example_id") or source.get("external_id")
        text = source.get("challenge_text")
        grammar_input = source.get("grammar_representation") or source.get("grammar")
        if not isinstance(external_id, str) or not isinstance(text, str) or not isinstance(grammar_input, str):
            invalid.append({"external_id": external_id, "error": "requires example ID, challenge text, and grammar"}); continue
        try: grammar = canonical(grammar_input)
        except (ValueError, TypeError) as error:
            invalid.append({"external_id": external_id, "supplied_challenge_id": source.get("challenge_id"),
                            "challenge_text": text, "grammar": grammar_input, "error": str(error)}); continue
        supplied = source.get("challenge_id")
        # Correct permanent legacy aliases first. The supplied file used the old
        # MO000004 parent and provisional IDs that are now occupied.
        if supplied == "CH000014-0001": supplied = legacy_map.get("MO000004", "CH000013-0001")
        text_matches = {row["challenge_id"] for row in result.text_variants if normalize_text(row["text"]) == normalize_text(text)}
        grammar_matches = set()
        for annotation in result.annotations:
            if not annotation.get("grammar"): continue
            try:
                if canonical(annotation["grammar"]) == grammar: grammar_matches.add(annotation["challenge_id"])
            except (ValueError, TypeError): pass
        if supplied == legacy_map.get("MO000002") and supplied not in challenges:
            cid, identity = supplied, "reserved_legacy_derived_id"
            root, _ = challenge_id_parts(cid)
            challenges[cid] = {"challenge_id": cid, "parent_id": root, "root_id": root, "challenge_text": text,
                               "source": "user_authored", "generation_method": "manual_bulk_import",
                               "source_reference": {"external_id": external_id, "legacy_id": "MO000002"},
                               "created_at": datetime.now(timezone.utc).isoformat(), "status": "active",
                               "implementation": {"phase": "1.1.0", "grammar_support": "Implemented", "agent_support": "Pending", "difficulty": ""}}
            result.challenges.append(challenges[cid])
        elif supplied in challenges and supplied in text_matches:
            cid, identity = supplied, "supplied_id_and_text"
        elif len(text_matches & grammar_matches) == 1:
            cid, identity = next(iter(text_matches & grammar_matches)), "exact_text_and_grammar"
        elif len(grammar_matches) == 1 and not text_matches:
            cid, identity = next(iter(grammar_matches)), "exact_grammar_new_wording"
        elif supplied in challenges and supplied not in text_matches:
            # Occupied provisional IDs are hints, never authority.
            cid, identity = allocator.allocate_root(), "provisional_id_collision_new_root"
            challenges[cid] = {"challenge_id": cid, "parent_id": None, "root_id": cid, "challenge_text": text,
                               "source": "user_authored", "generation_method": "manual_bulk_import",
                               "source_reference": {"external_id": external_id, "supplied_id": supplied},
                               "created_at": datetime.now(timezone.utc).isoformat(), "status": "active",
                               "implementation": {"phase": "1.1.0", "grammar_support": "Implemented", "agent_support": "Pending", "difficulty": ""}}
            result.challenges.append(challenges[cid])
        elif supplied in challenges:
            cid, identity = supplied, "supplied_existing_id"
        else:
            cid, identity = allocator.allocate_root(), "new_root"
            challenges[cid] = {"challenge_id": cid, "parent_id": None, "root_id": cid, "challenge_text": text,
                               "source": "user_authored", "generation_method": "manual_bulk_import",
                               "source_reference": {"external_id": external_id, "supplied_id": supplied},
                               "created_at": datetime.now(timezone.utc).isoformat(), "status": "active",
                               "implementation": {"phase": "1.1.0", "grammar_support": "Implemented", "agent_support": "Pending", "difficulty": ""}}
            result.challenges.append(challenges[cid])
        if cid != source.get("challenge_id"):
            remapped.append({"external_id": external_id, "supplied_id": source.get("challenge_id"), "challenge_id": cid,
                             "reason": identity})
        variant = next((row for row in result.text_variants
                        if row["challenge_id"] == cid and normalize_text(row["text"]) == normalize_text(text)), None)
        if variant is None:
            variant = {"text_variant_id": next_prefixed_id(result.text_variants, "text_variant_id", "TV"),
                       "challenge_id": cid, "text": text, "text_sha256": text_hash(text),
                       "variant_type": "canonical" if not any(r["challenge_id"] == cid for r in result.text_variants) else "alternate",
                       "generation_method": "manual_bulk_import", "source_variant_id": None,
                       "source_reference": {"external_id": external_id}}
            result.text_variants.append(variant); variants[variant["text_variant_id"]] = variant
        annotation = next((row for row in result.annotations
                           if row["challenge_id"] == cid and row.get("grammar")
                           and _safe_canonical(row["grammar"]) == grammar
                           and not row.get("assumptions")
                           and row.get("provenance") == "human_annotation"), None)
        if annotation is None:
            annotation = {"annotation_id": next_prefixed_id(result.annotations, "annotation_id", "AN"),
                          "challenge_id": cid, "text_variant_id": variant["text_variant_id"],
                          "grammar_version": GRAMMAR_VERSION, "status": "translated", "grammar": grammar,
                          "assumptions": [], "reason": "", "review_status": "needs_review",
                          "human_reviewed": False, "reviewer": reviewer, "provenance": "human_annotation",
                          "annotator": None, "notes": source.get("notes", source.get("grammar_review_note", "")), "legacy_example_id": external_id,
                          "import_batch": "viewer_pairs_v1"}
            result.annotations.append(annotation)
        example = next((row for row in result.examples
                        if row["challenge_id"] == cid and row["text_variant_id"] == variant["text_variant_id"]
                        and row["annotation_id"] == annotation["annotation_id"]), None)
        if example is None:
            example = {"example_id": next_prefixed_id(result.examples, "example_id", "EX"),
                       "challenge_id": cid, "root_id": challenges[cid]["root_id"],
                       "text_variant_id": variant["text_variant_id"], "annotation_id": annotation["annotation_id"],
                       "generation_method": "manual_bulk_import", "generation_run_id": None,
                       "legacy_example_id": external_id, "identity_evidence": identity}
            result.examples.append(example); imported_examples.append(example["example_id"])
        else: reused_examples.append(example["example_id"])
    integrity = validate_registry(result)
    if not integrity["valid"]: raise ValueError(f"Bulk import would invalidate registry: {integrity['errors'][:5]}")
    report = {"input_count": len(rows), "valid_count": len(rows) - len(invalid), "invalid_count": len(invalid),
              "created_example_ids": imported_examples, "reused_example_ids": sorted(set(reused_examples)),
              "dataset_candidate_example_ids": sorted(set(imported_examples + reused_examples)),
              "remapped_ids": remapped, "invalid": invalid, "integrity": integrity}
    if apply:
        if registry_root is None: raise ValueError("Applying import requires registry_root")
        write_registry(registry_root, result)
    return result, report


def _safe_canonical(grammar: str) -> str | None:
    try: return challenge_text(validate_challenge(parse_challenge(grammar)))
    except (ValueError, TypeError): return None
