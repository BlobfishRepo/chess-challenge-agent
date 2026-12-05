"""Cross-layer referential-integrity and leakage validation."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

from chess_app.nlp.contracts import normalize_text, text_hash
from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from .ids import challenge_id_parts
from .storage import RegistrySnapshot


def is_wording_revision(variant: dict[str, Any], prior_variant_id: str | None) -> bool:
    """An explicit wording revision preserves the original variant as its source."""
    return (prior_variant_id is not None
            and variant.get("generation_method") == "annotation_wording_revision"
            and variant.get("source_variant_id") == prior_variant_id)


def _duplicates(rows: list[dict], key: str) -> list[str]:
    counts = Counter(row.get(key) for row in rows)
    return sorted(str(value) for value, count in counts.items() if value is not None and count > 1)


def validate_registry(snapshot: RegistrySnapshot, repository_root: Path | None = None) -> dict[str, Any]:
    errors: list[str] = []; warnings: list[str] = []
    collections = ((snapshot.challenges, "challenge_id"), (snapshot.text_variants, "text_variant_id"),
                   (snapshot.annotations, "annotation_id"), (snapshot.examples, "example_id"),
                   (snapshot.annotation_reviews, "review_id"),
                   (snapshot.datasets, "dataset_id"), (snapshot.runs, "run_id"),
                   (snapshot.artifacts, "artifact_id"))
    for rows, key in collections:
        for value in _duplicates(rows, key): errors.append(f"duplicate {key}: {value}")
    challenges = {row.get("challenge_id"): row for row in snapshot.challenges}
    variants = {row.get("text_variant_id"): row for row in snapshot.text_variants}
    annotations = {row.get("annotation_id"): row for row in snapshot.annotations}
    examples = {row.get("example_id"): row for row in snapshot.examples}
    runs = {row.get("run_id"): row for row in snapshot.runs}
    for row in snapshot.challenges:
        cid = row.get("challenge_id")
        try: root, suffix = challenge_id_parts(cid)
        except (TypeError, ValueError) as error: errors.append(str(error)); continue
        if row.get("root_id") != root: errors.append(f"{cid}: root_id must be {root}")
        parent = row.get("parent_id")
        if suffix is None and parent is not None: errors.append(f"{cid}: root cannot have parent_id")
        if suffix is not None:
            if parent not in challenges: errors.append(f"{cid}: missing parent {parent}")
            elif challenges[parent].get("root_id") != root: errors.append(f"{cid}: parent is outside root family")
    exact_texts: dict[str, list[str]] = defaultdict(list)
    for row in snapshot.text_variants:
        vid, cid = row.get("text_variant_id"), row.get("challenge_id")
        if cid not in challenges: errors.append(f"{vid}: missing challenge {cid}")
        if row.get("text_sha256") != text_hash(row.get("text", "")): errors.append(f"{vid}: text hash mismatch")
        exact_texts[normalize_text(row.get("text", ""))].append(vid)
        source_variant = row.get("source_variant_id")
        if source_variant is not None and source_variant not in variants: errors.append(f"{vid}: missing source variant {source_variant}")
    for ids in exact_texts.values():
        if len(ids) > 1: warnings.append("exact duplicate text variants: " + ", ".join(sorted(ids)))
    for row in snapshot.annotations:
        aid, cid, vid = row.get("annotation_id"), row.get("challenge_id"), row.get("text_variant_id")
        if cid not in challenges: errors.append(f"{aid}: missing challenge {cid}")
        if vid is not None and vid not in variants: errors.append(f"{aid}: missing text variant {vid}")
        elif vid is not None and variants[vid].get("challenge_id") != cid: errors.append(f"{aid}: variant challenge mismatch")
        status = row.get("status")
        if status not in {"translated", "unsupported", "ambiguous"}:
            errors.append(f"{aid}: invalid annotation status {status!r}")
        if status == "translated":
            if not row.get("grammar"): errors.append(f"{aid}: translated annotation has no grammar")
            else:
                try: validate_challenge(parse_challenge(row["grammar"]))
                except (ValueError, TypeError) as error: warnings.append(f"{aid}: legacy grammar is not executable: {error}")
            if row.get("reason"): errors.append(f"{aid}: translated annotation cannot have a rejection reason")
        elif status in {"unsupported", "ambiguous"}:
            if row.get("grammar"): errors.append(f"{aid}: {status} annotation cannot have grammar")
            if not isinstance(row.get("reason"), str) or not row.get("reason", "").strip():
                errors.append(f"{aid}: {status} annotation requires a reason")
        state = row.get("annotation_state")
        if state is not None and state not in {"active", "superseded"}:
            errors.append(f"{aid}: invalid annotation_state {state!r}")
        supersedes = row.get("supersedes_annotation_id")
        if supersedes is not None:
            prior = annotations.get(supersedes)
            if prior is None: errors.append(f"{aid}: missing superseded annotation {supersedes}")
            elif prior.get("challenge_id") != cid or (
                    prior.get("text_variant_id") != vid
                    and not is_wording_revision(variants.get(vid, {}), prior.get("text_variant_id"))):
                errors.append(f"{aid}: superseded annotation belongs to another challenge or variant")
            elif prior.get("annotation_state") != "superseded":
                errors.append(f"{aid}: prior annotation {supersedes} is not marked superseded")
            if state != "active": errors.append(f"{aid}: a revision must be active")
            if not isinstance(row.get("revision_number"), int) or row["revision_number"] < 2:
                errors.append(f"{aid}: revision_number must be at least 2")
            elif prior is not None and row["revision_number"] != int(prior.get("revision_number") or 1) + 1:
                errors.append(f"{aid}: revision_number does not follow {supersedes}")
        if row.get("human_reviewed") is True:
            if row.get("review_status") != "approved":
                errors.append(f"{aid}: human-reviewed annotation must be approved")
            if not str(row.get("reviewer") or "").strip():
                errors.append(f"{aid}: human-reviewed annotation requires a reviewer")
        elif row.get("review_status") == "approved":
            errors.append(f"{aid}: approved annotation must be human-reviewed")
    explicit_active: dict[tuple[Any, Any], list[str]] = defaultdict(list)
    for row in snapshot.annotations:
        if row.get("annotation_state") == "active":
            explicit_active[(row.get("challenge_id"), row.get("text_variant_id"))].append(row.get("annotation_id"))
    for key, ids in explicit_active.items():
        if len(ids) > 1: errors.append(f"multiple active annotations for {key[0]} / {key[1]}: {sorted(ids)}")
    for row in snapshot.annotations:
        seen = set(); current = row
        while current.get("supersedes_annotation_id") is not None:
            aid = current.get("annotation_id")
            if aid in seen:
                errors.append(f"{row.get('annotation_id')}: annotation supersession cycle")
                break
            seen.add(aid)
            current = annotations.get(current["supersedes_annotation_id"], {})
    approval_ids: set[str] = set()
    approved_annotations: set[str] = set()
    for row in snapshot.annotation_reviews:
        rid, approval_id, aid = (row.get(k) for k in ("review_id", "approval_id", "annotation_id"))
        if not isinstance(approval_id, str) or not approval_id.strip():
            errors.append(f"{rid}: approval_id is required")
        elif approval_id in approval_ids: errors.append(f"duplicate approval_id: {approval_id}")
        else: approval_ids.add(approval_id)
        annotation = annotations.get(aid)
        if annotation is None: errors.append(f"{rid}: missing annotation {aid}"); continue
        if row.get("decision") != "approved": errors.append(f"{rid}: unsupported review decision")
        if aid in approved_annotations: errors.append(f"{aid}: multiple approval records")
        approved_annotations.add(aid)
        if annotation.get("human_reviewed") is not True or annotation.get("review_status") != "approved":
            errors.append(f"{rid}: annotation {aid} is not marked approved")
        if annotation.get("reviewer") != row.get("reviewer") or not str(row.get("reviewer") or "").strip():
            errors.append(f"{rid}: reviewer does not match annotation {aid}")
        try:
            timestamp = str(row.get("approved_at") or "").replace("Z", "+00:00")
            if datetime.fromisoformat(timestamp).tzinfo is None: raise ValueError
        except ValueError: errors.append(f"{rid}: approved_at must be a timezone-aware ISO timestamp")
        variant = variants.get(annotation.get("text_variant_id"), {})
        if row.get("text_sha256") != text_hash(variant.get("text", "")):
            errors.append(f"{rid}: reviewed text hash mismatch")
        if row.get("grammar_sha256") != text_hash(annotation.get("grammar", "")):
            errors.append(f"{rid}: reviewed grammar hash mismatch")
    for row in snapshot.examples:
        eid, cid, vid, aid = (row.get(k) for k in ("example_id", "challenge_id", "text_variant_id", "annotation_id"))
        if cid not in challenges: errors.append(f"{eid}: missing challenge {cid}")
        if vid not in variants: errors.append(f"{eid}: missing text variant {vid}")
        if aid not in annotations: errors.append(f"{eid}: missing annotation {aid}")
        if vid in variants and variants[vid].get("challenge_id") != cid: errors.append(f"{eid}: variant challenge mismatch")
        if aid in annotations and annotations[aid].get("challenge_id") != cid: errors.append(f"{eid}: annotation challenge mismatch")
    for dataset in snapshot.datasets:
        kind = dataset.get("collection_kind", "training_release")
        if kind not in {"training_release", "evaluation_collection"}:
            errors.append(f"{dataset.get('dataset_id')}: invalid collection_kind {kind!r}")
        if kind == "evaluation_collection" and dataset.get("evaluation_role") not in {"baseline", "target"}:
            errors.append(f"{dataset.get('dataset_id')}: evaluation collection requires baseline or target role")
        if dataset.get("split_mode") is not None and dataset.get("split_mode") not in {
                "train_validation_test", "train_validation", "training_only"}:
            errors.append(f"{dataset.get('dataset_id')}: invalid split_mode {dataset.get('split_mode')!r}")
        split_roots: dict[str, set[str]] = defaultdict(set)
        split_grammars: dict[str, set[str]] = defaultdict(set)
        split_texts: dict[str, set[str]] = defaultdict(set)
        for member in dataset.get("examples", []):
            eid, split = member.get("example_id"), member.get("split")
            if eid not in examples: errors.append(f"{dataset.get('dataset_id')}: missing example {eid}"); continue
            if split not in {"train", "validation", "test", "unassigned", "excluded"}:
                errors.append(f"{dataset.get('dataset_id')}: invalid split {split}"); continue
            if kind == "evaluation_collection" and split != "unassigned":
                errors.append(f"{dataset.get('dataset_id')}: evaluation members must be unassigned")
            if kind == "training_release" and split == "unassigned":
                errors.append(f"{dataset.get('dataset_id')}: training members cannot be unassigned")
            if dataset.get("split_mode") == "training_only" and split != "train":
                errors.append(f"{dataset.get('dataset_id')}: training-only member must use train split")
            if dataset.get("split_mode") == "train_validation" and split == "test":
                errors.append(f"{dataset.get('dataset_id')}: train/validation release cannot contain test members")
            split_roots[examples[eid]["root_id"]].add(split)
            if dataset.get("split_strategy") == "grouped_by_root_and_grammar":
                annotation = annotations.get(examples[eid].get("annotation_id"), {})
                try:
                    grammar = challenge_text(validate_challenge(parse_challenge(annotation.get("grammar"))))
                    split_grammars[grammar].add(split)
                    split_texts[normalize_text(variants[examples[eid]["text_variant_id"]]["text"])].add(split)
                except (KeyError, TypeError, ValueError):
                    errors.append(f"{dataset.get('dataset_id')}: invalid grammar for {eid}")
        if not dataset.get("allow_root_split_override"):
            for root, splits in split_roots.items():
                active = splits & {"train", "validation", "test"}
                if len(active) > 1: errors.append(f"{dataset.get('dataset_id')}: root {root} crosses {sorted(active)}")
        for grammar, splits in split_grammars.items():
            active = splits & {"train", "validation", "test"}
            if len(active) > 1: errors.append(f"{dataset.get('dataset_id')}: grammar crosses {sorted(active)}: {grammar}")
        for wording, splits in split_texts.items():
            active = splits & {"train", "validation", "test"}
            if len(active) > 1: errors.append(f"{dataset.get('dataset_id')}: text crosses {sorted(active)}: {wording}")
    for row in snapshot.runs:
        if row.get("dataset_id") is not None and row.get("dataset_id") not in {d.get("dataset_id") for d in snapshot.datasets}:
            errors.append(f"{row.get('run_id')}: missing dataset {row.get('dataset_id')}")
        if row.get("dataset_id") is None and row.get("provenance_status") not in {"legacy_unresolved", "composite_registered"}:
            errors.append(f"{row.get('run_id')}: unresolved dataset must be explicitly marked")
        for source in row.get("dataset_inputs", []):
            dataset = next((item for item in snapshot.datasets if item.get("dataset_id") == source.get("dataset_id")), None)
            if dataset is None: errors.append(f"{row.get('run_id')}: missing input dataset {source.get('dataset_id')}")
            elif source.get("dataset_manifest_hash") != dataset.get("manifest_hash"):
                errors.append(f"{row.get('run_id')}: stale input dataset hash for {source.get('dataset_id')}")
    for row in snapshot.artifacts:
        run_id = row.get("run_id")
        if run_id is not None and run_id not in runs: errors.append(f"{row.get('artifact_id')}: missing run {run_id}")
        if repository_root is not None and row.get("path"):
            path = repository_root / row["path"]
            if not path.exists(): warnings.append(f"{row.get('artifact_id')}: file missing: {row['path']}")
    return {"valid": not errors, "errors": errors, "warnings": warnings,
            "counts": {"challenges": len(snapshot.challenges), "root_challenges": sum(r.get("parent_id") is None for r in snapshot.challenges),
                       "derived_challenges": sum(r.get("parent_id") is not None for r in snapshot.challenges),
                       "text_variants": len(snapshot.text_variants), "annotations": len(snapshot.annotations),
                       "annotation_reviews": len(snapshot.annotation_reviews),
                       "training_examples": len(snapshot.examples), "datasets": len(snapshot.datasets),
                       "runs": len(snapshot.runs), "artifacts": len(snapshot.artifacts)}}
