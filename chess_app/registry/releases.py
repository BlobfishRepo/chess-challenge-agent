"""Resolve immutable dataset membership through the central registry."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, text_hash
from chess_app.nlp.dataset import validate_example
from chess_app.nlp.io import new_directory, write_json
from .storage import RegistrySnapshot, load_registry
from .validation import validate_registry

REFERENCE_ARTIFACT = "registry_dataset_reference_v1"


def _training_row(snapshot: RegistrySnapshot, example: dict[str, Any], *,
                  allow_nlp_machine_checked: bool = False) -> dict[str, Any]:
    challenges = {row["challenge_id"]: row for row in snapshot.challenges}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    challenge = challenges[example["challenge_id"]]
    variant = variants[example["text_variant_id"]]
    annotation = annotations[example["annotation_id"]]
    status = annotation["status"]
    target = TranslationResult(
        status,
        (annotation["grammar"],) if status == "translated" else (),
        assumptions=tuple(annotation.get("assumptions") or ()),
        reason=annotation.get("reason", ""),
    )
    provenance = annotation.get("provenance") or "human_annotation"
    human_reviewed = bool(annotation.get("human_reviewed"))
    review_status = annotation.get("review_status")
    if provenance == "human_annotation": review_status = "approved" if human_reviewed else "needs_review"
    elif provenance == "developer_seed": review_status = "reference"
    else: review_status = review_status or "machine_checked"
    row = {
        "example_id": example["example_id"], "group_id": "root:" + example["root_id"],
        "root_id": example["root_id"], "challenge_id": example["challenge_id"],
        "text_variant_id": example["text_variant_id"], "annotation_id": example["annotation_id"],
        "text": variant["text"], "text_sha256": variant["text_sha256"],
        "provenance": provenance, "review_status": review_status,
        "human_reviewed": human_reviewed, "reviewer": annotation.get("reviewer"),
        "fixtures": [], "target": target.to_dict(), "label_notes": annotation.get("notes", ""),
    }
    if provenance == "human_annotation":
        row["annotation_origin"] = "collected" if challenge.get("source") == "chess_simp" else "user_table"
    elif provenance == "agent_annotation":
        row.update(annotation_origin="collected" if challenge.get("source") == "chess_simp" else "user_table",
                   annotator=annotation.get("annotator") or "ChatGPT")
    elif provenance == "deterministic_synthetic":
        row.update(source_category="deterministic_synthetic",
                   generation={"recipe_id": "legacy_registry_reference",
                               "seed": example.get("generation_run_id")},
                   validation={"level": "structural", "human_reviewed": False})
    elif provenance == "deterministic_proposal":
        row.update(generation=example.get("synthetic_generation", {}),
                   parent_example_id=(example.get("synthetic_generation", {}).get("proposal", {}).get("parent_example_id")))
    elif provenance == "external_paraphrase":
        row.update(source_category="external_unverified_paraphrase",
                   parent_example_id=example.get("parent_example_id") or example.get("legacy_example_id"))
    if allow_nlp_machine_checked and provenance == "agent_annotation" and review_status == "machine_checked":
        row["registry_nlp_machine_checked"] = True
    try:
        return validate_example(row, allow_registry_nlp_machine_checked=allow_nlp_machine_checked)
    except ValueError:
        # The one-time migration retained legacy identity, text, target, and
        # provenance but some old fixtures/recipe details lived only in the
        # self-contained artifact rows. Preserve that limitation explicitly;
        # registry-native records must always pass the complete validator.
        if not annotation.get("legacy_example_id") or annotation.get("annotation_state") is not None:
            raise
        if row["text_sha256"] != text_hash(row["text"]):
            raise ValueError(f"Text hash mismatch for {row['example_id']}")
        if target.status == "translated": target.compile()
        row["registry_legacy_compatibility"] = True
        return row


def resolve_dataset_release(snapshot: RegistrySnapshot, dataset_id: str, *,
                            nlp_machine_checked: bool = False) -> tuple[dict, dict[str, list[dict]]]:
    """Resolve a release's ID membership to transient training rows in memory."""
    integrity = validate_registry(snapshot)
    if not integrity["valid"]: raise ValueError(f"Registry is invalid: {integrity['errors'][:3]}")
    release = next((row for row in snapshot.datasets if row["dataset_id"] == dataset_id), None)
    if release is None: raise ValueError(f"Unknown registry dataset: {dataset_id}")
    if release.get("collection_kind", "training_release") != "training_release":
        raise ValueError(f"{dataset_id} is an evaluation collection, not a training release")
    examples = {row["example_id"]: row for row in snapshot.examples}
    splits = {name: [] for name in ("train", "validation", "test")}
    seen = set()
    for member in release.get("examples", []):
        split = member.get("split")
        if split not in splits: continue
        example_id = member.get("example_id")
        if example_id in seen: raise ValueError(f"Duplicate release example: {example_id}")
        if example_id not in examples: raise ValueError(f"Missing registry example: {example_id}")
        seen.add(example_id)
        splits[split].append(_training_row(
            snapshot, examples[example_id],
            allow_nlp_machine_checked=nlp_machine_checked and release.get("purpose") == "generic_core_nlp"))
    for name in splits: splits[name].sort(key=lambda row: row["example_id"])
    counts = {name: {"count": len(rows),
                     "legacy_compatibility_count": sum(bool(row.get("registry_legacy_compatibility")) for row in rows),
                     "status_counts": dict(Counter(row["target"]["status"] for row in rows))}
              for name, rows in splits.items()}
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": release.get("grammar_version", GRAMMAR_VERSION),
                "artifact": REFERENCE_ARTIFACT, "dataset_id": dataset_id,
                "collection_kind": release.get("collection_kind", "training_release"),
                "name": release.get("name"), "description": release.get("description"),
                "purpose": release.get("purpose"), "tags": release.get("tags", []),
                "registry_manifest_hash": release["manifest_hash"],
                "split_strategy": release.get("split_strategy"), "splits": counts,
                "storage": "ID membership in data/registry/datasets.jsonl; rows resolved in memory"}
    return manifest, splits


def resolve_evaluation_collection(snapshot: RegistrySnapshot, dataset_id: str) -> tuple[dict, list[dict]]:
    """Resolve an immutable evaluation collection to authenticated model rows."""
    integrity = validate_registry(snapshot)
    if not integrity["valid"]: raise ValueError(f"Registry is invalid: {integrity['errors'][:3]}")
    release = next((row for row in snapshot.datasets if row["dataset_id"] == dataset_id), None)
    if release is None: raise ValueError(f"Unknown registry dataset: {dataset_id}")
    if release.get("collection_kind") != "evaluation_collection":
        raise ValueError(f"{dataset_id} is not an evaluation collection")
    examples = {row["example_id"]: row for row in snapshot.examples}
    rows = []
    for member in release.get("examples", []):
        example_id = member.get("example_id")
        if example_id not in examples: raise ValueError(f"Missing registry example: {example_id}")
        rows.append(_training_row(snapshot, examples[example_id]))
    rows.sort(key=lambda row: row["example_id"])
    return {"dataset_id": dataset_id, "collection_kind": "evaluation_collection",
            "evaluation_role": release.get("evaluation_role"), "name": release.get("name"),
            "description": release.get("description"), "tags": release.get("tags", []),
            "registry_manifest_hash": release["manifest_hash"], "count": len(rows)}, rows


def write_dataset_reference(output: Path, registry_root: Path, dataset_id: str,
                            repository_root: Path) -> dict[str, Any]:
    """Write a manifest-only trainer reference; never duplicate example rows."""
    snapshot = load_registry(registry_root)
    manifest, _ = resolve_dataset_release(snapshot, dataset_id)
    try: registry_path = registry_root.resolve().relative_to(repository_root.resolve()).as_posix()
    except ValueError: raise ValueError("Registry reference must stay inside the repository")
    reference = {**manifest, "registry_path": registry_path}
    new_directory(output)
    write_json(output / "manifest.json", reference)
    return reference


def load_dataset_reference(path: Path, manifest: dict[str, Any], *,
                           nlp_machine_checked: bool = False) -> tuple[dict, dict[str, list[dict]]]:
    if manifest.get("artifact") != REFERENCE_ARTIFACT: raise ValueError("Not a registry dataset reference")
    registry_path = manifest.get("registry_path")
    if not isinstance(registry_path, str) or not registry_path: raise ValueError("Registry reference has no path")
    repository_root = path.resolve()
    while repository_root != repository_root.parent and not (repository_root / ".git").exists():
        repository_root = repository_root.parent
    registry_root = (repository_root / registry_path).resolve()
    if repository_root not in registry_root.parents: raise ValueError("Registry reference escapes the repository")
    resolved_manifest, splits = resolve_dataset_release(load_registry(registry_root), manifest["dataset_id"],
                                                       nlp_machine_checked=nlp_machine_checked)
    if resolved_manifest["registry_manifest_hash"] != manifest.get("registry_manifest_hash"):
        raise ValueError("Registry dataset membership changed after reference creation")
    return {**resolved_manifest, "registry_path": registry_path}, splits
