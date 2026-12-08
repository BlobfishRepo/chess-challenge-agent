"""Deterministic, leakage-checked composition of immutable training releases."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Sequence

from chess_app.nlp.contracts import TranslationResult, meaning_key, normalize_text, text_hash
from chess_app.nlp.dataset import leakage_keys, load_prepared
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.registry.releases import resolve_dataset_release, resolve_evaluation_collection
from chess_app.registry.storage import load_registry

CORE_NLP = "core-nlp"
CORE_ID = "DS000008"
GENERIC_CORE_PURPOSE = "generic_core_nlp"


def resolve_nlp_dataset(snapshot, selector):
    """Resolve a release or project immutable evaluation membership for NLP."""
    if selector.casefold() != CORE_NLP:
        dataset = next((row for row in snapshot.datasets if row["dataset_id"] == selector), None)
        if dataset and dataset.get("collection_kind") == "evaluation_collection":
            manifest, rows = resolve_evaluation_collection(snapshot, selector)
            return manifest, {"train": [], "validation": rows, "test": []}
        return resolve_dataset_release(snapshot, selector, nlp_machine_checked=True)
    manifest, splits = resolve_dataset_release(snapshot, CORE_ID)
    if tuple(len(splits[name]) for name in ("train", "validation", "test")) != (50, 10, 10):
        raise ValueError("Core NLP projection requires the pinned 50/10/10 Core release")
    projected = {"train": [], "validation": splits["train"] + splits["validation"],
                 "test": splits["test"]}
    manifest = {**manifest, "dataset_id": CORE_NLP, "source_dataset_id": CORE_ID,
                "projection": {"train": [], "validation": ["train", "validation"], "test": ["test"]},
                "splits": {name: {"count": len(rows)} for name, rows in projected.items()}}
    return manifest, projected


def _source(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest, splits = load_prepared(path)
    if manifest.get("collection_kind", "training_release") != "training_release":
        raise ValueError(f"Evaluation collection cannot be used for training: {manifest.get('dataset_id') or path}")
    return manifest, splits


def _combine(entries: Iterable[tuple[Path, dict, list[dict]]], role: str) -> tuple[list[dict], list[dict]]:
    by_id: dict[str, tuple[dict, list[str]]] = {}
    by_text: dict[str, tuple[str, str, str]] = {}
    duplicates = []
    for path, manifest, rows in entries:
        source = manifest.get("dataset_id") or str(path)
        for row in rows:
            example_id = row["example_id"]
            target_key = str(meaning_key(TranslationResult.from_dict(row["target"])))
            text_key = normalize_text(row["text"])
            prior_text = by_text.get(text_key)
            if prior_text and prior_text[2] != source and prior_text[1] != target_key:
                raise ValueError(f"Conflicting labels for normalized wording in {role}: "
                                 f"{prior_text[0]} and {example_id} from {source}")
            if example_id in by_id:
                existing, sources = by_id[example_id]
                if str(meaning_key(TranslationResult.from_dict(existing["target"]))) != target_key:
                    raise ValueError(f"Conflicting labels for {example_id} in {role}")
                sources.append(source); duplicates.append({"example_id": example_id, "source": source, "reason": "duplicate_id"})
                continue
            if prior_text and prior_text[2] != source:
                duplicates.append({"example_id": example_id, "source": source,
                                   "kept_example_id": prior_text[0], "reason": "duplicate_normalized_wording"})
                continue
            by_id[example_id] = (row, [source])
            if not prior_text: by_text[text_key] = (example_id, target_key, source)
    return [by_id[key][0] for key in sorted(by_id)], duplicates


def _leakage(train_rows: list[dict], validation_rows: list[dict]) -> list[dict[str, str]]:
    train_keys: dict[str, str] = {}
    for row in train_rows:
        train_keys.update({key: row["example_id"] for key in leakage_keys(row)})
        train_keys["example:" + row["example_id"]] = row["example_id"]
    conflicts = []
    for row in validation_rows:
        keys = ["example:" + row["example_id"], *leakage_keys(row)]
        for key in keys:
            if key in train_keys:
                conflicts.append({"key": key, "training_example_id": train_keys[key],
                                  "validation_example_id": row["example_id"]})
    return conflicts


def _holdout_keys(row):
    keys = [key for key in leakage_keys(row) if not key.startswith("video:")]
    keys.append("wording:" + normalized_wording(row["text"]))
    for field in ("example_id", "parent_example_id"):
        if row.get(field):
            keys.append("lineage:" + row[field])
    return keys


def _validation_membership(entries, duplicates):
    aliases = {(row["source"], row["example_id"]): row["kept_example_id"]
               for row in duplicates if "kept_example_id" in row}
    return {manifest.get("dataset_id") or str(path): sorted({
        aliases.get((manifest.get("dataset_id") or str(path), row["example_id"]), row["example_id"])
        for row in source_rows
    }) for path, manifest, source_rows in entries if source_rows}


def holdout_key_builder(snapshot):
    examples = {key: row for row in snapshot.examples
                for key in (row["example_id"], row.get("legacy_example_id")) if key}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    challenges = {row["challenge_id"]: row for row in snapshot.challenges}

    def challenge_keys(cid):
        keys = set()
        while cid and "challenge:" + cid not in keys:
            keys.add("challenge:" + cid)
            challenge = challenges.get(cid, {})
            if challenge.get("root_id"):
                keys.add("root_challenge:" + challenge["root_id"])
            cid = challenge.get("parent_id")
        return keys

    def keys_for(row):
        keys = set(_holdout_keys(row))
        target = row["target"]
        if target["status"] == "translated":
            keys.add("parsed_grammar:" + repr(grammar_identity(target["rules"][0])))
        keys.update(challenge_keys(row.get("challenge_id")))
        pending = [row.get("example_id"), row.get("parent_example_id"), row.get("registry_example_id")]
        seen = set()
        variant_id = row.get("text_variant_id")
        while pending:
            eid = pending.pop()
            if not eid or eid in seen:
                continue
            seen.add(eid)
            keys.add("lineage:" + eid)
            example = examples.get(eid)
            if example:
                keys.add("root_challenge:" + example["root_id"])
                keys.update(challenge_keys(example.get("challenge_id")))
                pending.append(example.get("parent_example_id"))
                variant = example.get("text_variant_id")
                if variant:
                    keys.update(variant_keys(variant))
        return keys | variant_keys(variant_id)

    def variant_keys(variant_id):
        keys = set()
        while variant_id in variants and "variant:" + variant_id not in keys:
            keys.add("variant:" + variant_id)
            keys.update(challenge_keys(variants[variant_id].get("challenge_id")))
            variant_id = variants[variant_id].get("source_variant_id")
        return keys
    return keys_for


def registry_holdout_rows(snapshot, specifications=()):
    """Resolve automatic and explicitly requested holdouts before composition."""
    datasets = {row["dataset_id"]: row for row in snapshot.datasets}
    specs = list(specifications)
    if CORE_ID in datasets or any(row.get("purpose") == GENERIC_CORE_PURPOSE for row in datasets.values()):
        specs.extend((f"{CORE_ID}:validation", f"{CORE_ID}:test", f"{CORE_ID}:train"))
    specs.extend(f"{dataset_id}:validation" for dataset_id, dataset in datasets.items()
                 if (dataset.get("purpose") == GENERIC_CORE_PURPOSE
                     or (dataset.get("collection_kind") == "training_release"
                         and (dataset.get("generation_config") or {}).get("nlp_holdout") is True))
                 and dataset.get("status") not in {"retired", "superseded", "archived"})
    specs.extend(dataset_id for dataset_id, dataset in datasets.items()
                 if dataset.get("collection_kind") == "evaluation_collection"
                 and dataset.get("status") not in {"retired", "superseded", "archived"}
                 and (dataset.get("status") == "active"
                      or (dataset.get("generation_config") or {}).get("nlp_holdout") is True))
    resolved = {}
    for spec in dict.fromkeys(specs):
        dataset_id, _, split = spec.partition(":")
        dataset = datasets.get(dataset_id)
        if dataset is None:
            raise ValueError(f"Unknown protected dataset: {dataset_id}")
        if dataset_id not in resolved:
            if dataset.get("collection_kind") == "evaluation_collection":
                resolved[dataset_id] = {"unassigned": resolve_evaluation_collection(snapshot, dataset_id)[1]}
            else:
                resolved[dataset_id] = resolve_nlp_dataset(snapshot, dataset_id)[1]
        rows = resolved[dataset_id].get(split or "unassigned")
        if not rows:
            raise ValueError(f"Missing or empty protected split: {spec}")
        yield spec, rows


def protect_holdouts(registry_root, training_entries, validation_entries, specifications=()):
    """Check original inputs before deduplication can hide a conflicting row."""
    return _protect_snapshot(load_registry(registry_root), training_entries, validation_entries, specifications)


def _protect_snapshot(snapshot, training_entries, validation_entries, specifications):
    dataset_ids = {row["dataset_id"] for row in snapshot.datasets}
    for _, manifest, _ in (*training_entries, *validation_entries):
        if manifest.get("purpose") == GENERIC_CORE_PURPOSE:
            required = {CORE_ID, manifest.get("dataset_id")}
            if not required <= dataset_ids:
                raise ValueError("Generic Core requires its published release and Core holdouts in the registry")
    protected = [(name, rows, True)
                 for name, rows in {str(path): rows for path, _, rows in validation_entries}.items()]
    protected.extend((spec, rows, False) for spec, rows in registry_holdout_rows(snapshot, specifications))
    keys_for = holdout_key_builder(snapshot)
    keyed_holdouts = [(name, {key: row["example_id"] for row in holdout for key in keys_for(row)}, selected)
                      for name, holdout, selected in protected]
    conflicts = []
    for path, manifest, rows in training_entries:
        for name, by_key, selected_validation in keyed_holdouts:
            if selected_validation and name == str(path):
                continue  # Retain split relationships already accepted within this release.
            for row in rows:
                keys = sorted(keys_for(row) & by_key.keys())
                if keys:
                    key = keys[0]
                    conflicts.append(f"{manifest.get('dataset_id') or path}/{row['example_id']} vs "
                                     f"{name}/{by_key[key]} ({key})")
    if conflicts:
        raise ValueError(f"Protected holdout overlap ({len(conflicts)} leakage matches): " + "; ".join(conflicts[:12]))
    return [{"source": name, "examples": len(rows),
             "rows_sha256": text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
             "selected_validation": selected} for name, rows, selected in protected]


def _preexisting_split_pairs(loaded) -> set[tuple[str, str, str]]:
    """Preserve split relationships already accepted inside an immutable source release."""
    allowed = set()
    for _, _, splits in loaded:
        train_keys = {}
        for row in splits["train"]:
            for key in ["example:" + row["example_id"], *leakage_keys(row)]: train_keys[key] = row["example_id"]
        for row in splits["validation"]:
            for key in ["example:" + row["example_id"], *leakage_keys(row)]:
                if key in train_keys: allowed.add((train_keys[key], row["example_id"], key))
    return allowed


def compose_training_datasets(dataset_paths: Sequence[Path],
                              validation_paths: Sequence[Path] | None = None, *,
                              registry_root=Path("data/registry"), protected_holdouts=()) -> tuple[dict, dict[str, list[dict]]]:
    if not dataset_paths: raise ValueError("At least one training dataset is required")
    loaded = [(Path(path), *_source(Path(path))) for path in dataset_paths]
    validation_loaded = loaded if validation_paths is None else [(Path(path), *_source(Path(path))) for path in validation_paths]
    training_entries = [(path, manifest, splits["train"]) for path, manifest, splits in loaded]
    validation_entries = [(path, manifest, splits["validation"]) for path, manifest, splits in validation_loaded]
    holdouts = protect_holdouts(
        registry_root, training_entries,
        [(path, manifest, splits["validation"]) for path, manifest, splits in [*loaded, *validation_loaded]],
        protected_holdouts)
    train_rows, train_duplicates = _combine(training_entries, "training")
    validation_rows, validation_duplicates = _combine(validation_entries, "validation")
    if not train_rows: raise ValueError("Dataset composition has no training examples")
    if not validation_rows: raise ValueError("Dataset composition has no validation examples; choose --validation-dataset")
    allowed = _preexisting_split_pairs([*loaded, *validation_loaded])
    conflicts = [row for row in _leakage(train_rows, validation_rows)
                 if (row["training_example_id"], row["validation_example_id"], row["key"]) not in allowed]
    if conflicts:
        sample = "; ".join(f"{row['key']} ({row['training_example_id']} / {row['validation_example_id']})"
                           for row in conflicts[:5])
        raise ValueError(f"Training/validation leakage across selected releases: {sample}")
    def provenance(items, split):
        return [{"path": str(path), "dataset_id": manifest.get("dataset_id"),
                 "manifest_hash": manifest.get("registry_manifest_hash") or manifest.get("manifest_hash"),
                 "requested_split": split,
                 "split_hash": manifest.get("splits", {}).get(split, {}).get("sha256")}
                for path, manifest, _ in items]
    train_serialized = json.dumps(train_rows, ensure_ascii=False, sort_keys=True)
    validation_serialized = json.dumps(validation_rows, ensure_ascii=False, sort_keys=True)
    metadata = {"artifact": "dataset_composition_v1", "combination_policy": "unweighted_deduplicated_union",
                "training_sources": provenance(loaded, "train"), "validation_sources": provenance(validation_loaded, "validation"),
                "training_input_count": sum(len(rows) for _, _, rows in training_entries),
                "training_count": len(train_rows), "validation_input_count": sum(len(rows) for _, _, rows in validation_entries),
                "validation_count": len(validation_rows), "training_duplicates": train_duplicates,
                "validation_duplicates": validation_duplicates, "leakage_policy": "strict_registry_v1",
                "resolved_holdouts": holdouts,
                "validation_membership": _validation_membership(validation_entries, validation_duplicates),
                "combined_train_sha256": text_hash(train_serialized),
                "combined_validation_sha256": text_hash(validation_serialized)}
    return metadata, {"train": train_rows, "validation": validation_rows, "test": []}


def compose_registry_datasets(registry_root: Path, dataset_ids: Sequence[str],
                              validation_dataset_ids: Sequence[str] | None = None, *,
                              protected_holdouts=(), snapshot=None) -> tuple[dict, dict[str, list[dict]]]:
    """Compose published releases directly by stable registry identity."""
    if not dataset_ids: raise ValueError("At least one training dataset ID is required")
    if any(selector.casefold() == CORE_NLP for selector in dataset_ids):
        raise ValueError("Core NLP projection is evaluation-only")
    if snapshot is None:
        snapshot = load_registry(registry_root)
    loaded = [(Path(dataset_id), *resolve_nlp_dataset(snapshot, dataset_id)) for dataset_id in dataset_ids]
    if any(manifest.get("collection_kind") == "evaluation_collection" for _, manifest, _ in loaded):
        raise ValueError("Evaluation collections cannot be used as training sources")
    validation_loaded = loaded if validation_dataset_ids is None else [
        (Path(dataset_id), *resolve_nlp_dataset(snapshot, dataset_id)) for dataset_id in validation_dataset_ids]
    training_entries = [(path, manifest, splits["train"]) for path, manifest, splits in loaded]
    validation_entries = [(path, manifest, splits["validation"]) for path, manifest, splits in validation_loaded]
    holdouts = _protect_snapshot(
        snapshot, training_entries,
        [(path, manifest, splits["validation"]) for path, manifest, splits in [*loaded, *validation_loaded]],
        protected_holdouts)
    train_rows, train_duplicates = _combine(training_entries, "training")
    validation_rows, validation_duplicates = _combine(validation_entries, "validation")
    if not train_rows: raise ValueError("Dataset composition has no training examples")
    if not validation_rows: raise ValueError("Dataset composition has no validation examples; choose a validation release")
    allowed = _preexisting_split_pairs([*loaded, *validation_loaded])
    conflicts = [row for row in _leakage(train_rows, validation_rows)
                 if (row["training_example_id"], row["validation_example_id"], row["key"]) not in allowed]
    if conflicts:
        sample = "; ".join(f"{row['key']} ({row['training_example_id']} / {row['validation_example_id']})"
                           for row in conflicts[:5])
        raise ValueError(f"Training/validation leakage across selected releases: {sample}")
    def sources(items, split):
        return [{"dataset_id": manifest.get("dataset_id"), "manifest_hash": manifest.get("registry_manifest_hash"),
                 "source_dataset_id": manifest.get("source_dataset_id", manifest.get("dataset_id")),
                 "projection": manifest.get("projection"), "source": "registry",
                 "requested_split": split, "input_count": len(splits[split])}
                for _, manifest, splits in items]
    metadata = {"artifact": "dataset_composition_v1", "combination_policy": "unweighted_deduplicated_union",
                "registry_path": str(registry_root), "training_sources": sources(loaded, "train"),
                "validation_sources": sources(validation_loaded, "validation"),
                "training_input_count": sum(len(rows) for _, _, rows in training_entries),
                "training_count": len(train_rows), "validation_input_count": sum(len(rows) for _, _, rows in validation_entries),
                "validation_count": len(validation_rows), "training_duplicates": train_duplicates,
                "validation_duplicates": validation_duplicates, "leakage_policy": "strict_registry_v1",
                "resolved_holdouts": holdouts,
                "validation_membership": _validation_membership(validation_entries, validation_duplicates),
                "combined_train_sha256": text_hash(json.dumps(train_rows, ensure_ascii=False, sort_keys=True)),
                "combined_validation_sha256": text_hash(json.dumps(validation_rows, ensure_ascii=False, sort_keys=True))}
    return metadata, {"train": train_rows, "validation": validation_rows, "test": []}


def audit_evaluation_leakage(composition: dict[str, Any], training_rows: list[dict],
                             evaluation_rows: list[dict]) -> list[dict[str, str]]:
    """Public audit helper used before final Baseline/Target evaluation."""
    del composition
    return _leakage(training_rows, evaluation_rows)
