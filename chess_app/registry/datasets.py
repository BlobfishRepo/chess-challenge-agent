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
                           generation_config: dict[str, Any] | None = None) -> dict[str, Any]:
    if split_strategy not in {"grouped_by_root_challenge", "grouped_by_root_and_grammar"}:
        raise ValueError("Unknown split strategy")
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
    count = len(roots); test_count = max(1, round(count * .15)) if count >= 3 else 0
    validation_count = max(1, round(count * .15)) if count >= 3 else 0
    split_for_root = {root: ("test" if index < test_count else "validation" if index < test_count + validation_count else "train")
                      for index, root in enumerate(roots)}
    members = [{"example_id": eid, "challenge_id": by_id[eid]["challenge_id"],
                "root_id": by_id[eid]["root_id"], "split": split_for_root[find(by_id[eid]["root_id"])]}
               for eid in selected]
    content_hash = text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True))
    return {"dataset_id": next_prefixed_id(snapshot.datasets, "dataset_id", "DS"),
            "created_at": datetime.now(timezone.utc).isoformat(), "grammar_version": grammar_version,
            "split_strategy": split_strategy, "seed": seed, "generation_config": generation_config or {},
            "examples": members, "manifest_hash": content_hash, "allow_root_split_override": False}


def register_dataset(snapshot: RegistrySnapshot, release: dict, path: Path) -> None:
    if any(row.get("dataset_id") == release.get("dataset_id") for row in snapshot.datasets):
        raise ValueError(f"Dataset ID already exists: {release.get('dataset_id')}")
    snapshot.datasets.append(release)
    write_jsonl_atomic(path, snapshot.datasets)


def register_run(snapshot: RegistrySnapshot, dataset_id: str, *, configuration: dict[str, Any],
                 grammar_version: str, seed: int, git_commit: str | None = None,
                 splits_used: list[str] | None = None) -> dict[str, Any]:
    dataset = next((row for row in snapshot.datasets if row["dataset_id"] == dataset_id), None)
    if dataset is None: raise ValueError(f"Unknown dataset: {dataset_id}")
    return {"run_id": next_prefixed_id(snapshot.runs, "run_id", "RUN"), "dataset_id": dataset_id,
            "dataset_manifest_hash": dataset["manifest_hash"], "grammar_version": grammar_version,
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
