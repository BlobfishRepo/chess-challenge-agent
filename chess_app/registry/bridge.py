"""Live bridges between collection sources, the registry, and FLAN datasets."""

from __future__ import annotations

from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, normalize_text, text_hash
from chess_app.nlp.dataset import leakage_keys, load_prepared, validate_example
from chess_app.nlp.io import read_json
from .datasets import next_prefixed_id
from .ids import challenge_id_parts
from .storage import RegistryPaths, RegistrySnapshot, load_registry, write_jsonl_atomic
from .validation import validate_registry


def _next_variant(snapshot: RegistrySnapshot) -> str:
    return next_prefixed_id(snapshot.text_variants, "text_variant_id", "TV")


def collection_sync_plan(snapshot: RegistrySnapshot, source_rows: list[dict]) -> dict[str, Any]:
    existing = {row["challenge_id"]: row for row in snapshot.challenges}
    variants = defaultdict(list)
    for row in snapshot.text_variants: variants[row["challenge_id"]].append(row)
    added, changed, metadata, retired, conflicts = [], [], [], [], []
    seen = set()
    for source in source_rows:
        cid = source.get("challengeId")
        try: root, suffix = challenge_id_parts(cid)
        except (TypeError, ValueError): conflicts.append({"challenge_id": cid, "reason": "invalid source ID"}); continue
        if suffix is not None: conflicts.append({"challenge_id": cid, "reason": "collection sources must be roots"}); continue
        seen.add(cid); text = source.get("challengeText") or source.get("roughText") or ""
        current = existing.get(cid)
        if current is None: added.append(cid); continue
        if current.get("source") != "chess_simp":
            conflicts.append({"challenge_id": cid, "reason": f"ID already belongs to {current.get('source')}"}); continue
        if current.get("challenge_text") != text: changed.append(cid)
        reference = current.get("source_reference") or {}
        desired = {"video_id": source.get("sourceVideoId"), "url": source.get("sourceUrl"),
                   "rough_text_sha256": text_hash(source.get("roughText") or "")}
        if reference != desired: metadata.append(cid)
    for cid, row in existing.items():
        if row.get("source") == "chess_simp" and cid not in seen: retired.append(cid)
    return {"added": sorted(added), "text_changed": sorted(changed), "metadata_changed": sorted(set(metadata)),
            "missing_from_source": sorted(retired), "conflicts": conflicts}


def sync_collection(snapshot: RegistrySnapshot, paths: RegistryPaths, source_rows: list[dict]) -> dict[str, Any]:
    """Incrementally sync collected roots, preserving old wording as history."""
    plan = collection_sync_plan(snapshot, source_rows)
    if plan["conflicts"]: raise ValueError(f"Collection sync has ID conflicts: {plan['conflicts'][:3]}")
    existing = {row["challenge_id"]: row for row in snapshot.challenges}
    variant_by_challenge = defaultdict(list)
    for row in snapshot.text_variants: variant_by_challenge[row["challenge_id"]].append(row)
    now = datetime.now(timezone.utc).isoformat()
    for source in source_rows:
        cid = source.get("challengeId")
        if cid not in set(plan["added"] + plan["text_changed"] + plan["metadata_changed"]): continue
        text = source.get("challengeText") or source.get("roughText") or ""
        reference = {"video_id": source.get("sourceVideoId"), "url": source.get("sourceUrl"),
                     "rough_text_sha256": text_hash(source.get("roughText") or "")}
        current = existing.get(cid)
        if current is None:
            current = {"challenge_id": cid, "parent_id": None, "root_id": cid, "challenge_text": text,
                       "source": "chess_simp", "generation_method": "collected", "source_reference": reference,
                       "created_at": now, "status": "active",
                       "implementation": {"phase": "", "grammar_support": "", "agent_support": "", "difficulty": ""}}
            snapshot.challenges.append(current); existing[cid] = current
        else:
            current["challenge_text"] = text; current["source_reference"] = reference
            current["status"] = "retired" if source.get("reviewStatus") == "removed" else "active"
        matches = [row for row in variant_by_challenge[cid] if normalize_text(row["text"]) == normalize_text(text)]
        for variant in variant_by_challenge[cid]:
            if variant.get("variant_type") == "canonical" and variant not in matches:
                variant["variant_type"] = "historical_canonical"
        if matches:
            matches[0]["variant_type"] = "canonical"; matches[0]["source_reference"] = reference
        else:
            variant = {"text_variant_id": _next_variant(snapshot), "challenge_id": cid, "text": text,
                       "text_sha256": text_hash(text), "variant_type": "canonical", "generation_method": "collected",
                       "source_variant_id": next((r["text_variant_id"] for r in variant_by_challenge[cid]
                                                  if r.get("variant_type") == "historical_canonical"), None),
                       "source_reference": reference}
            snapshot.text_variants.append(variant); variant_by_challenge[cid].append(variant)
    for cid in plan["missing_from_source"]:
        existing[cid]["status"] = "retired"
    integrity = validate_registry(snapshot)
    if not integrity["valid"]: raise ValueError(f"Collection sync would invalidate registry: {integrity['errors'][:3]}")
    write_jsonl_atomic(paths.challenges, sorted(snapshot.challenges, key=lambda row: row["challenge_id"]))
    write_jsonl_atomic(paths.text_variants, snapshot.text_variants)
    return {**plan, "synced_at": now, "valid": True}


def sync_collection_files(repository_root: Path) -> dict[str, Any]:
    registry_root = repository_root / "data" / "registry"
    if not (registry_root / "challenges.jsonl").is_file():
        return {"skipped": True, "reason": "registry not initialized"}
    source_rows = read_json(repository_root / "data" / "challenges.json")
    return sync_collection(load_registry(registry_root), RegistryPaths(registry_root), source_rows)


def _new_training_row(example: dict, variant: dict, annotation: dict) -> dict:
    if annotation.get("status") != "translated" or not annotation.get("grammar"):
        raise ValueError(f"Registry example {example['example_id']} is not a translated grammar pair")
    provenance = annotation.get("provenance") or "human_annotation"
    if provenance not in {"human_annotation", "agent_annotation", "deterministic_synthetic", "external_paraphrase", "developer_seed"}:
        provenance = "human_annotation"
    reviewed = bool(annotation.get("human_reviewed"))
    row = {"example_id": example["example_id"], "group_id": "root:" + example["root_id"],
           "root_id": example["root_id"], "challenge_id": example["challenge_id"],
           "text_variant_id": example["text_variant_id"], "annotation_id": example["annotation_id"],
           "text": variant["text"], "text_sha256": variant["text_sha256"], "provenance": provenance,
           "review_status": "approved" if reviewed else "needs_review", "human_reviewed": reviewed,
           "reviewer": annotation.get("reviewer") if reviewed else None,
           "annotation_origin": "user_table", "fixtures": [],
           "target": {"status": "translated", "grammar_version": annotation.get("grammar_version", GRAMMAR_VERSION),
                      "rules": [annotation["grammar"]], "assumptions": list(annotation.get("assumptions") or []), "reason": ""},
           "label_notes": annotation.get("notes", "")}
    if provenance == "agent_annotation": row.update(annotator=annotation.get("annotator") or "ChatGPT")
    return validate_example(row)


def build_registry_prepared(snapshot: RegistrySnapshot, *, base_dataset_path: Path, base_dataset_id: str,
                            output: Path, registry_paths: RegistryPaths, seed: int = 2026, validation_fraction: float = .15,
                            new_example_ids: list[str] | None = None) -> tuple[dict, dict]:
    """Create a FLAN dataset while freezing old test and existing root assignments."""
    if output.exists(): raise ValueError("Prepared dataset output already exists")
    if not 0 < validation_fraction < 1: raise ValueError("Validation fraction must be between zero and one")
    base_release = next((row for row in snapshot.datasets if row["dataset_id"] == base_dataset_id), None)
    if base_release is None: raise ValueError(f"Unknown base dataset release: {base_dataset_id}")
    _, base_splits = load_prepared(base_dataset_path)
    legacy_to_example = {row.get("legacy_example_id"): row for row in snapshot.examples}
    registry_examples = {row["example_id"]: row for row in snapshot.examples}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    splits = {name: deepcopy(rows) for name, rows in base_splits.items()}
    inherited_root_splits: dict[str, set[str]] = defaultdict(set)
    included_ids = set()
    for split, rows in splits.items():
        for row in rows:
            example = legacy_to_example.get(row["example_id"]) or registry_examples.get(row["example_id"])
            if example:
                legacy_id = row["example_id"]
                inherited_root_splits[example["root_id"]].add(split)
                included_ids.add(example["example_id"])
                row.update(example_id=example["example_id"], legacy_example_id=legacy_id,
                           root_id=example["root_id"], challenge_id=example["challenge_id"],
                           text_variant_id=example["text_variant_id"], annotation_id=example["annotation_id"])
    # Repair inherited leakage without changing test membership: test wins over
    # validation/train, then train wins over validation. Conflicting nonchosen
    # examples are excluded and recorded rather than silently reassigned.
    assigned_roots = {root: ("test" if "test" in values else "train" if "train" in values else "validation")
                      for root, values in inherited_root_splits.items()}
    excluded_base_leakage = []
    for split in splits:
        retained = []
        for row in splits[split]:
            root = row.get("root_id")
            if root and assigned_roots.get(root) != split:
                excluded_base_leakage.append({"example_id": row["example_id"], "root_id": root,
                                              "old_split": split, "kept_split": assigned_roots[root]})
            else: retained.append(row)
        splits[split] = retained
    key_splits: dict[str, set[str]] = defaultdict(set)
    for split, rows in splits.items():
        for row in rows:
            for key in leakage_keys(row): key_splits[key].add(split)
    candidates = [registry_examples[eid] for eid in (new_example_ids or sorted(registry_examples))
                  if eid in registry_examples and eid not in included_ids]
    excluded_test_family = []; excluded_existing_pairs = []
    pending_by_root = defaultdict(list); prepared_candidates = {}
    for example in candidates:
        if assigned_roots.get(example["root_id"]) == "test":
            excluded_test_family.append(example["example_id"]); continue
        prepared = _new_training_row(
            example, variants[example["text_variant_id"]], annotations[example["annotation_id"]])
        keys = leakage_keys(prepared)
        if (any(key.startswith("text:") and key in key_splits for key in keys)
                and any(key.startswith("meaning:") and key in key_splits for key in keys)):
            excluded_existing_pairs.append(example["example_id"]); continue
        prepared_candidates[example["example_id"]] = prepared
        pending_by_root[example["root_id"]].append(example)
    inferred_root_split = {}
    for root, root_examples in pending_by_root.items():
        inherited = {assigned_roots[root]} if root in assigned_roots else set()
        for example in root_examples:
            for key in leakage_keys(prepared_candidates[example["example_id"]]): inherited.update(key_splits.get(key, set()))
        if "test" in inherited:
            excluded_test_family.extend(example["example_id"] for example in root_examples)
        elif "train" in inherited: inferred_root_split[root] = "train"
        elif "validation" in inherited: inferred_root_split[root] = "validation"
    for root in [root for root in pending_by_root if any(e["example_id"] in excluded_test_family for e in pending_by_root[root])]:
        del pending_by_root[root]
    # Connect new roots that share an exact text/meaning/group leakage key.
    parent = {root: root for root in pending_by_root}
    def find(root):
        while parent[root] != root:
            parent[root] = parent[parent[root]]; root = parent[root]
        return root
    def union(left, right):
        left, right = find(left), find(right)
        if left != right: parent[right] = left
    owner = {}
    for root, root_examples in pending_by_root.items():
        for example in root_examples:
            for key in leakage_keys(prepared_candidates[example["example_id"]]):
                if key in owner: union(root, owner[key])
                else: owner[key] = root
    components = defaultdict(list)
    for root in pending_by_root: components[find(root)].append(root)
    component_split = {}
    unassigned_components = []
    for component, roots in sorted(components.items()):
        inherited = {inferred_root_split[root] for root in roots if root in inferred_root_split}
        if "train" in inherited: component_split[component] = "train"
        elif "validation" in inherited: component_split[component] = "validation"
        else: unassigned_components.append(component)
    random.Random(seed).shuffle(unassigned_components)
    validation_count = round(len(unassigned_components) * validation_fraction)
    if unassigned_components and validation_fraction > 0: validation_count = max(1, validation_count)
    for index, component in enumerate(unassigned_components):
        component_split[component] = "validation" if index < validation_count else "train"
    added = Counter()
    for root in sorted(pending_by_root):
        destination = component_split[find(root)]
        for example in pending_by_root[root]:
            row = prepared_candidates[example["example_id"]]
            splits[destination].append(row); added[destination] += 1
    for name in splits: splits[name] = sorted(splits[name], key=lambda row: row["example_id"])
    output.mkdir(parents=True)
    split_meta = {}
    for name, rows in splits.items():
        content = json.dumps(rows, ensure_ascii=False, sort_keys=True)
        (output / f"{name}.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        split_meta[name] = {"count": len(rows), "sha256": text_hash(content),
                            "status_counts": dict(Counter(row["target"]["status"] for row in rows))}
    members = []
    for split, rows in splits.items():
        for row in rows:
            members.append({"example_id": row["example_id"], "challenge_id": row.get("challenge_id"),
                            "root_id": row.get("root_id"), "split": split})
    dataset_id = next_prefixed_id(snapshot.datasets, "dataset_id", "DS")
    inherited_crossings = {root: sorted(values) for root, values in inherited_root_splits.items() if len(values) > 1}
    release = {"dataset_id": dataset_id, "created_at": datetime.now(timezone.utc).isoformat(),
               "grammar_version": GRAMMAR_VERSION, "split_strategy": "freeze_existing; new roots 85/15 train/validation; test unchanged",
               "seed": seed, "generation_config": {"base_dataset_id": base_dataset_id, "validation_fraction": validation_fraction},
               "examples": members, "manifest_hash": text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True)),
               "allow_root_split_override": False, "root_split_override_reason": None,
               "root_split_crossings": {}, "source_path": output.as_posix()}
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION, "dataset_id": dataset_id,
                "registry_manifest_hash": release["manifest_hash"], "seed": seed, "pilot_only": True,
                "human_reviewed_count": sum(row.get("human_reviewed") is True for rows in splits.values() for row in rows),
                "unreviewed_count": sum(row.get("human_reviewed") is not True for rows in splits.values() for row in rows),
                "provenance_counts": dict(Counter(row["provenance"] for rows in splits.values() for row in rows)),
                "split_strategy": release["split_strategy"], "splits": split_meta,
                "preparation": {"base_dataset_id": base_dataset_id, "added": dict(added),
                                "repaired_inherited_root_crossings": inherited_crossings,
                                "excluded_base_examples_to_preserve_test_and_root_isolation": excluded_base_leakage,
                                "excluded_exact_pairs_already_in_base": excluded_existing_pairs,
                                "excluded_new_examples_in_test_families": excluded_test_family}}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    # Verify the exact on-disk contract before registering the release.
    load_prepared(output)
    snapshot.datasets.append(release); write_jsonl_atomic(registry_paths.datasets, snapshot.datasets)
    return manifest, release
