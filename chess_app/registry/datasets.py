"""Versioned dataset releases grouped by root challenge."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any

from chess_app.nlp.contracts import normalize_text, text_hash
from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from .storage import RegistrySnapshot, write_jsonl_atomic


def next_prefixed_id(existing: list[dict], field: str, prefix: str) -> str:
    numbers = [int(row[field][len(prefix):]) for row in existing
               if isinstance(row.get(field), str) and row[field].startswith(prefix) and row[field][len(prefix):].isdigit()]
    return f"{prefix}{max(numbers, default=0) + 1:06d}"


def create_dataset_release(snapshot: RegistrySnapshot, *, seed: int, split_strategy: str = "grouped_by_root_challenge",
                           example_ids: list[str] | None = None, grammar_version: str = "1.1.0",
                           generation_config: dict[str, Any] | None = None,
                           name: str | None = None, description: str | None = None,
                           purpose: str | None = None, tags: list[str] | None = None,
                           training_only: bool = False, split_mode: str | None = None) -> dict[str, Any]:
    if split_strategy not in {"grouped_by_root_challenge", "grouped_by_root_and_grammar"}:
        raise ValueError("Unknown split strategy")
    split_mode = split_mode or ("training_only" if training_only else "train_validation_test")
    if split_mode not in {"train_validation_test", "train_validation", "training_only"}:
        raise ValueError("Unknown split mode")
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    def positive(example: dict) -> bool:
        annotation = annotations.get(example.get("annotation_id"), {})
        if (annotation.get("annotation_state") == "superseded" or annotation.get("status") != "translated"
                or not annotation.get("grammar") or annotation.get("assumptions")):
            return False
        # New deterministic proposals require explicit hash-bound human review.
        # Preserve the historical eligibility policy for pre-existing records.
        if (annotation.get("provenance") == "deterministic_proposal"
                and annotation.get("review_status") != "approved"):
            return False
        try: validate_challenge(parse_challenge(annotation["grammar"]))
        except (TypeError, ValueError): return False
        return True
    by_id = {row["example_id"]: row for row in snapshot.examples if positive(row)}
    selected = sorted(by_id if example_ids is None else example_ids)
    missing = sorted(set(selected) - set(by_id))
    if missing: raise ValueError(f"Unknown training examples: {missing[:5]}")
    if not selected: raise ValueError("No validated translated examples are available for release")
    groups: dict[str, list[str]] = defaultdict(list)
    parent = {by_id[eid]["root_id"]: by_id[eid]["root_id"] for eid in selected}
    def find(root):
        while parent[root] != root:
            parent[root] = parent[parent[root]]; root = parent[root]
        return root
    if split_strategy == "grouped_by_root_and_grammar":
        grammar_roots, text_roots = {}, {}
        variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
        for eid in selected:
            root = by_id[eid]["root_id"]
            grammar = challenge_text(validate_challenge(parse_challenge(annotations[by_id[eid]["annotation_id"]]["grammar"])))
            wording = normalize_text(variants[by_id[eid]["text_variant_id"]]["text"])
            for key, lookup in ((grammar, grammar_roots), (wording, text_roots)):
                if key in lookup:
                    left, right = find(root), find(lookup[key])
                    if left != right: parent[max(left, right)] = min(left, right)
                else: lookup[key] = root
    for eid in selected: groups[find(by_id[eid]["root_id"])].append(eid)
    roots = sorted(groups); random.Random(seed).shuffle(roots)
    count = len(roots)
    test_count = max(1, round(count * .15)) if split_mode == "train_validation_test" and count >= 3 else 0
    validation_count = max(1, round(count * .15)) if (
        (split_mode == "train_validation" and count >= 2)
        or (split_mode == "train_validation_test" and count >= 3)) else 0
    split_for_root = {root: "train" if split_mode == "training_only" else
                      ("test" if index < test_count else "validation" if index < test_count + validation_count else "train")
                      for index, root in enumerate(roots)}
    members = [{"example_id": eid, "challenge_id": by_id[eid]["challenge_id"],
                "root_id": by_id[eid]["root_id"], "split": split_for_root[find(by_id[eid]["root_id"])]}
               for eid in selected]
    content_hash = text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True))
    return {"dataset_id": next_prefixed_id(snapshot.datasets, "dataset_id", "DS"),
            "collection_kind": "training_release", "name": name, "description": description,
            "purpose": purpose or ("specialized_training" if training_only else "general_training"),
            "tags": sorted(set(tags or [])),
            "created_at": datetime.now(timezone.utc).isoformat(), "grammar_version": grammar_version,
            "split_strategy": split_strategy, "split_mode": split_mode, "seed": seed,
            "generation_config": generation_config or {},
            "examples": members, "manifest_hash": content_hash, "allow_root_split_override": False}


def create_evaluation_collection(snapshot: RegistrySnapshot, *, example_ids: list[str],
                                 name: str, evaluation_role: str,
                                 description: str | None = None,
                                 tags: list[str] | None = None,
                                 grammar_version: str = "1.1.0",
                                 generation_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Create immutable Baseline/Target membership without training splits."""
    if evaluation_role not in {"baseline", "target"}:
        raise ValueError("evaluation_role must be baseline or target")
    if not name.strip(): raise ValueError("Evaluation collection name cannot be blank")
    examples = {row["example_id"]: row for row in snapshot.examples}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    selected = sorted(set(example_ids))
    if not selected: raise ValueError("Evaluation collection cannot be empty")
    missing = sorted(set(selected) - set(examples))
    if missing: raise ValueError(f"Unknown evaluation examples: {missing[:5]}")
    members = []
    for example_id in selected:
        example = examples[example_id]; annotation = annotations.get(example.get("annotation_id"), {})
        if (annotation.get("annotation_state") == "superseded" or annotation.get("status") != "translated"
                or not annotation.get("grammar") or annotation.get("assumptions")):
            raise ValueError(f"Ineligible evaluation example: {example_id}")
        try: validate_challenge(parse_challenge(annotation["grammar"]))
        except (TypeError, ValueError) as error: raise ValueError(f"Invalid grammar for {example_id}: {error}") from error
        members.append({"example_id": example_id, "challenge_id": example["challenge_id"],
                        "root_id": example["root_id"], "split": "unassigned"})
    content_hash = text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True))
    return {"dataset_id": next_prefixed_id(snapshot.datasets, "dataset_id", "DS"),
            "collection_kind": "evaluation_collection", "evaluation_role": evaluation_role,
            "name": name.strip(), "description": description, "purpose": "independent_evaluation",
            "tags": sorted(set(tags or [])), "created_at": datetime.now(timezone.utc).isoformat(),
            "grammar_version": grammar_version, "split_strategy": None, "seed": None,
            "generation_config": generation_config or {}, "examples": members,
            "manifest_hash": content_hash, "allow_root_split_override": False}


def register_dataset(snapshot: RegistrySnapshot, release: dict, path: Path) -> None:
    if any(row.get("dataset_id") == release.get("dataset_id") for row in snapshot.datasets):
        raise ValueError(f"Dataset ID already exists: {release.get('dataset_id')}")
    snapshot.datasets.append(release)
    write_jsonl_atomic(path, snapshot.datasets)


def register_run(snapshot: RegistrySnapshot, dataset_id: str | None, *, configuration: dict[str, Any],
                 grammar_version: str, seed: int, git_commit: str | None = None,
                 splits_used: list[str] | None = None,
                 dataset_inputs: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    datasets = {row["dataset_id"]: row for row in snapshot.datasets}
    if dataset_inputs:
        unknown = [row.get("dataset_id") for row in dataset_inputs if row.get("dataset_id") not in datasets]
        if unknown: raise ValueError(f"Unknown datasets: {unknown}")
        inputs = [{"dataset_id": row["dataset_id"],
                   "dataset_manifest_hash": datasets[row["dataset_id"]]["manifest_hash"],
                   "role": row.get("role", "train")} for row in dataset_inputs]
        dataset = datasets.get(dataset_id) if dataset_id else None
    else:
        dataset = datasets.get(dataset_id)
        if dataset is None: raise ValueError(f"Unknown dataset: {dataset_id}")
        inputs = [{"dataset_id": dataset_id, "dataset_manifest_hash": dataset["manifest_hash"], "role": "train"}]
    return {"run_id": next_prefixed_id(snapshot.runs, "run_id", "RUN"), "dataset_id": dataset_id,
            "dataset_manifest_hash": dataset["manifest_hash"] if dataset else None,
            "dataset_inputs": inputs,
            "provenance_status": "composite_registered" if dataset is None else "registered",
            "grammar_version": grammar_version,
            "seed": seed, "git_commit": git_commit, "configuration": configuration,
            "splits_used": splits_used or ["train", "validation"],
            "started_at": None, "ended_at": None, "actual_example_ids": []}


def register_artifact(snapshot: RegistrySnapshot, repository_root: Path, *, artifact_type: str, path: Path,
                      run_id: str | None = None, dataset_id: str | None = None) -> dict[str, Any]:
    resolved = path if path.is_absolute() else repository_root / path
    if not resolved.is_file(): raise ValueError(f"Artifact file not found: {path}")
    relative = resolved.relative_to(repository_root).as_posix()
    return {"artifact_id": next_prefixed_id(snapshot.artifacts, "artifact_id", "AR"),
            "artifact_type": artifact_type, "path": relative,
            "sha256": hashlib.sha256(resolved.read_bytes()).hexdigest(), "run_id": run_id,
            "dataset_id": dataset_id, "provenance_status": "registered", "metadata_evidence": None}
