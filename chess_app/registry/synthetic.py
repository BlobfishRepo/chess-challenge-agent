"""Registry ingestion for validated output from the existing NLP synthesizer."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import TranslationResult, normalize_text, text_hash
from chess_app.nlp.synthetic import grammar_features, validate_synthetic_rows
from .datasets import next_prefixed_id
from .ids import ChallengeIdAllocator
from .operations import add_annotation
from .storage import RegistryPaths, RegistrySnapshot, write_registry
from .validation import validate_registry


def _grammar(row: dict[str, Any]) -> str:
    result = TranslationResult.from_dict(row["target"])
    if result.status != "translated" or not result.grammar:
        raise ValueError("Synthetic registry ingestion requires translated rows")
    return challenge_text(validate_challenge(parse_challenge(result.grammar)))


def _structure(grammar: str) -> str:
    return grammar_features(grammar)["structure_signature"]


def plan_human_seeded_rows(snapshot: RegistrySnapshot, candidates: list[dict[str, Any]],
                           annotation_ids: list[str], *, paraphrases_per_seed: int = 2,
                           modifications_per_seed: int = 2) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select only exact or structure-compatible rows produced by existing recipes.

    Text is never re-targeted. Exact-grammar rows become paraphrases of the seed;
    same-structure/different-parameter rows become semantic modifications.
    """
    validate_synthetic_rows(candidates)
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    selected: list[dict[str, Any]] = []
    reports: list[dict[str, Any]] = []
    used_texts: set[str] = set()
    for annotation_id in annotation_ids:
        annotation = annotations.get(annotation_id)
        if annotation is None:
            reports.append({"annotation_id": annotation_id, "status": "unsupported", "reason": "unknown annotation"})
            continue
        if (annotation.get("status") != "translated" or not annotation.get("grammar")
                or annotation.get("annotation_state") == "superseded"):
            reports.append({"annotation_id": annotation_id, "status": "unsupported",
                            "reason": "seed must be active, validated, and translated"})
            continue
        grammar = challenge_text(validate_challenge(parse_challenge(annotation["grammar"])))
        structure = _structure(grammar)
        seed_text = normalize_text(variants[annotation["text_variant_id"]]["text"])
        exact = [row for row in candidates if _grammar(row) == grammar and normalize_text(row["text"]) != seed_text]
        modifications: dict[str, list[dict[str, Any]]] = {}
        for row in candidates:
            candidate_grammar = _grammar(row)
            if candidate_grammar != grammar and _structure(candidate_grammar) == structure:
                modifications.setdefault(row.get("meaning_id") or candidate_grammar, []).append(row)
        chosen: list[tuple[str, dict[str, Any]]] = []
        chosen.extend(("paraphrase", row) for row in sorted(exact, key=lambda item: item["example_id"])[:paraphrases_per_seed])
        for meaning in sorted(modifications)[:modifications_per_seed]:
            group = sorted(modifications[meaning], key=lambda item: item["example_id"])
            chosen.extend(("semantic_modification", row) for row in group[:paraphrases_per_seed])
        counts = {"paraphrase": 0, "semantic_modification": 0}
        for mode, source in chosen:
            normalized = normalize_text(source["text"])
            if normalized in used_texts:
                continue
            used_texts.add(normalized)
            row = deepcopy(source)
            digest = hashlib.sha256(f"{annotation_id}|{mode}|{source['example_id']}".encode()).hexdigest()[:20]
            row["example_id"] = "registry-seeded:" + digest
            row["parent_example_id"] = None
            row["registry_seed"] = {"annotation_id": annotation_id,
                                    "challenge_id": annotation["challenge_id"], "mode": mode,
                                    "source_synthetic_example_id": source["example_id"]}
            selected.append(row); counts[mode] += 1
        status = "supported" if any(counts.values()) else "unsupported"
        reason = "" if status == "supported" else "no existing recipe output safely matches this grammar structure"
        reports.append({"annotation_id": annotation_id, "status": status, **counts, "reason": reason})
    return selected, {"seed_count": len(annotation_ids), "selected_count": len(selected), "seeds": reports}


def ingest_synthetic_rows(snapshot: RegistrySnapshot, rows: list[dict[str, Any]], *, run_id: str,
                          apply: bool = False, registry_root: Path | None = None) -> tuple[RegistrySnapshot, dict[str, Any]]:
    """Plan or apply idempotent ingestion of validated existing-synthesizer rows."""
    if not run_id.strip():
        raise ValueError("run_id is required")
    validate_synthetic_rows(rows)
    result = deepcopy(snapshot)
    allocator = ChallengeIdAllocator({row["challenge_id"] for row in result.challenges}
                                     | {row["challenge_id"] for row in result.legacy_ids})
    annotations_by_source: dict[str, dict[str, Any]] = {}
    for annotation in result.annotations:
        reference = annotation.get("source_reference")
        source_id = reference.get("synthetic_example_id") if isinstance(reference, dict) else None
        source_id = source_id or annotation.get("legacy_example_id")
        if isinstance(source_id, str):
            annotations_by_source[source_id] = annotation
    grouped: dict[tuple[str, str | None, str], list[dict[str, Any]]] = {}
    for row in rows:
        seed = row.get("registry_seed") or {}
        key = (row.get("meaning_id") or _grammar(row), seed.get("annotation_id"), seed.get("mode", "independent"))
        grouped.setdefault(key, []).append(row)
    created, reused = [], []
    challenges = {row["challenge_id"]: row for row in result.challenges}
    variants = {row["text_variant_id"]: row for row in result.text_variants}
    annotation_lookup = {row["annotation_id"]: row for row in result.annotations}
    now = datetime.now(timezone.utc).isoformat()
    for (meaning, seed_annotation_id, mode), group in sorted(grouped.items(), key=lambda item: repr(item[0])):
        group = sorted(group, key=lambda item: (item.get("generation", {}).get("template_variant", 0), item["example_id"]))
        seed_annotation = annotation_lookup.get(seed_annotation_id) if seed_annotation_id else None
        if seed_annotation_id and seed_annotation is None:
            raise ValueError(f"Unknown registry seed annotation: {seed_annotation_id}")
        if any(row.get("generation", {}).get("proposal") for row in group) and seed_annotation_id:
            if (seed_annotation.get("review_status") != "approved"
                    or seed_annotation.get("annotation_state") == "superseded"):
                raise ValueError(f"Seed annotation is not active and approved: {seed_annotation_id}")
            for row in group:
                proposal_source = row.get("generation", {}).get("proposal", {}).get("source") or {}
                cid = seed_annotation["challenge_id"]
                if (proposal_source.get("challenge_id") != cid
                        or proposal_source.get("root_id") != challenges[cid]["root_id"]
                        or proposal_source.get("text_sha256") != text_hash(variants[seed_annotation["text_variant_id"]]["text"])
                        or proposal_source.get("grammar_sha256") != text_hash(seed_annotation["grammar"])):
                    raise ValueError("Proposal seed provenance does not match registry")
        known_cids = {annotations_by_source[row["example_id"]]["challenge_id"] for row in group
                      if row["example_id"] in annotations_by_source}
        if len(known_cids) > 1:
            raise ValueError(f"Synthetic meaning {meaning} is already split across identities")
        if mode == "paraphrase":
            cid = seed_annotation["challenge_id"]
            source_variant_id = seed_annotation["text_variant_id"]
        elif known_cids:
            cid = next(iter(known_cids))
            source_variant_id = next((item["text_variant_id"] for item in result.text_variants
                                      if item["challenge_id"] == cid and item.get("variant_type") == "canonical"), None)
        elif mode == "semantic_modification":
            parent = seed_annotation["challenge_id"]
            cid = allocator.allocate_derived(parent); source_variant_id = None
        else:
            cid = allocator.allocate_root(); source_variant_id = None
        created_challenge = False
        for index, row in enumerate(group):
            existing_annotation = annotations_by_source.get(row["example_id"])
            if existing_annotation is not None:
                existing_example = next(item for item in result.examples
                                        if item["annotation_id"] == existing_annotation["annotation_id"])
                reused.append(existing_example["example_id"]); continue
            if cid not in challenges:
                parent_id = seed_annotation["challenge_id"] if mode == "semantic_modification" else None
                root_id = challenges[parent_id]["root_id"] if parent_id else cid
                challenge = {"challenge_id": cid, "parent_id": parent_id, "root_id": root_id,
                             "challenge_text": row["text"], "source": "synthetic",
                             "generation_method": "synthetically_generated",
                             "source_reference": {"meaning_id": meaning, "run_id": run_id,
                                                  "seed_annotation_id": seed_annotation_id, "mode": mode},
                             "created_at": now, "status": "active",
                             "implementation": {"phase": "1.1.0", "grammar_support": "Implemented",
                                                "agent_support": "Pending", "difficulty": ""}}
                result.challenges.append(challenge); challenges[cid] = challenge; created_challenge = True
            existing_variant = next((item for item in result.text_variants
                                     if item["challenge_id"] == cid
                                     and normalize_text(item["text"]) == normalize_text(row["text"])), None)
            if existing_variant is None:
                variant = {"text_variant_id": next_prefixed_id(result.text_variants, "text_variant_id", "TV"),
                           "challenge_id": cid, "text": row["text"], "text_sha256": text_hash(row["text"]),
                           "variant_type": "paraphrase" if mode == "paraphrase" or index else "canonical",
                           "generation_method": "synthetically_generated",
                           "source_variant_id": source_variant_id,
                           "source_reference": {"synthetic_example_id": row["example_id"], "run_id": run_id}}
                result.text_variants.append(variant); variants[variant["text_variant_id"]] = variant
                source_variant_id = source_variant_id or variant["text_variant_id"]
            else:
                variant = existing_variant
                active = next((item for item in result.annotations
                               if item.get("text_variant_id") == variant["text_variant_id"]
                               and item.get("annotation_state") != "superseded"), None)
                if active is not None:
                    if active.get("status") == "translated" and active.get("grammar") == _grammar(row):
                        existing_example = next(item for item in result.examples
                                                if item["annotation_id"] == active["annotation_id"])
                        reused.append(existing_example["example_id"]); continue
                    raise ValueError(f"Synthetic text matches {variant['text_variant_id']} with a different annotation")
            before = len(result.examples)
            annotation = add_annotation(
                result, RegistryPaths(registry_root or Path(".")), cid, variant["text_variant_id"], _grammar(row),
                provenance=row.get("provenance", "deterministic_synthetic"),
                notes="Existing synthesizer output", annotator=row.get("annotator"),
                source_reference={"synthetic_example_id": row["example_id"], "meaning_id": meaning,
                                  "recipe_id": row.get("generation", {}).get("recipe_id"), "run_id": run_id,
                                  "seed_annotation_id": seed_annotation_id, "mode": mode},
                import_batch=run_id, persist=False, defer_snapshot_validation=True)
            if (row.get("generation", {}).get("proposal")
                    and not row.get("validation", {}).get("profile_fixture_count")):
                annotation["provenance"] = "deterministic_proposal"
                annotation["review_status"] = "needs_review"
            example = result.examples[before]
            example.update(generation_method="synthetic_paraphrase" if index or mode == "paraphrase" else "synthetically_generated",
                           generation_run_id=run_id, synthetic_generation=deepcopy(row.get("generation", {})),
                           legacy_example_id=row["example_id"])
            annotations_by_source[row["example_id"]] = annotation
            created.append(example["example_id"])
        if not created_challenge and mode in {"independent", "semantic_modification"} and cid not in challenges:
            # Every row was already registered, so the speculative ID is unused.
            continue
    integrity = validate_registry(result)
    if not integrity["valid"]:
        raise ValueError(f"Synthetic ingestion would invalidate registry: {integrity['errors'][:5]}")
    report = {"run_id": run_id, "input_count": len(rows), "created_count": len(created),
              "reused_count": len(reused), "created_example_ids": created,
              "reused_example_ids": reused, "integrity": integrity}
    if apply:
        if registry_root is None:
            raise ValueError("Applying ingestion requires registry_root")
        write_registry(registry_root, result)
    return result, report
