"""Repeatable migration from legacy challenge, annotation, and NLP artifact files."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult, meaning_key, normalize_text, text_hash
from chess_app.nlp.io import read_json, write_json
from .ids import ChallengeIdAllocator
from .storage import RegistrySnapshot, write_registry
from .validation import validate_registry

KNOWN_LEGACY_IDS = {
    "MO000001": "CH000003-0001",
    "MO000002": "CH000011-0001",
    "MO000003": "CH000057-0001",
    "MO000004": "CH000013-0001",
}


@dataclass(frozen=True)
class MigrationPlan:
    snapshot: RegistrySnapshot
    report: dict[str, Any]


def _artifact_directories(repository_root: Path) -> list[Path]:
    """Return active and one-level archived artifact directories."""
    artifact_root = repository_root / "artifacts" / "nlp"
    if not artifact_root.is_dir():
        return []
    paths = [path for path in artifact_root.iterdir() if path.is_dir() and path.name not in {".archive", "exports"}]
    archive_root = artifact_root / ".archive"
    if archive_root.is_dir():
        paths.extend(path for path in archive_root.iterdir() if path.is_dir())
    return sorted(paths, key=lambda path: path.relative_to(artifact_root).as_posix())


def _target(row: dict) -> tuple[str, str | None, list, str]:
    # Migration is lossless, including legacy annotations that no longer pass the
    # current validator. Integrity reports them through their review metadata;
    # migration must not discard them merely because semantics evolved.
    target = row.get("target") or {}
    rules = target.get("rules") or []
    grammar = rules[0] if target.get("status") == "translated" and len(rules) == 1 else None
    return target.get("status", "ambiguous"), grammar, list(target.get("assumptions") or []), target.get("reason", "")


def _canonical_variant(challenge: dict, sequence: int) -> dict:
    text = challenge.get("challengeText") or challenge.get("roughText") or ""
    return {"text_variant_id": f"TV{sequence:06d}", "challenge_id": challenge["challengeId"],
            "text": text, "text_sha256": text_hash(text), "variant_type": "canonical",
            "generation_method": "collected", "source_variant_id": None,
            "source_reference": {"video_id": challenge.get("sourceVideoId"), "url": challenge.get("sourceUrl")}}


def _artifact_rows(repository_root: Path, start: int = 1) -> list[dict]:
    """Register historical artifact roots conservatively; never infer producing runs."""
    rows = []
    artifact_root = repository_root / "artifacts" / "nlp"
    if not artifact_root.is_dir(): return rows
    for path in _artifact_directories(repository_root):
        manifest = path / "manifest.json"
        configuration = path / "configuration.json"
        kind = "cached_dataset" if manifest.is_file() else ("model_output" if configuration.is_file() else "historical_output")
        evidence = manifest if manifest.is_file() else configuration if configuration.is_file() else None
        rows.append({"artifact_id": f"AR{start + len(rows):06d}", "artifact_type": kind,
                     "path": path.relative_to(repository_root).as_posix(), "sha256": None,
                     "run_id": None, "dataset_id": None, "provenance_status": "legacy_unresolved",
                     "metadata_evidence": evidence.relative_to(repository_root).as_posix() if evidence else None})
    return rows


def _historical_datasets(repository_root: Path, examples: list[dict]) -> tuple[list[dict], list[dict]]:
    """Preserve evidenced legacy split assignments without claiming they met the new policy."""
    lookup = {row.get("legacy_example_id"): row for row in examples}
    datasets, unresolved = [], []
    artifact_root = repository_root / "artifacts" / "nlp"
    if not artifact_root.is_dir(): return datasets, unresolved
    candidates = [path for path in _artifact_directories(repository_root) if (path / "manifest.json").is_file()
                  and all((path / f"{split}.json").is_file() for split in ("train", "validation", "test"))]
    for path in sorted(candidates, key=lambda value: value.name):
        manifest = read_json(path / "manifest.json"); members = []; missing = []
        roots: dict[str, set[str]] = {}
        for split in ("train", "validation", "test"):
            for legacy_row in read_json(path / f"{split}.json"):
                example = lookup.get(legacy_row.get("example_id"))
                if example is None: missing.append(legacy_row.get("example_id")); continue
                members.append({"example_id": example["example_id"], "challenge_id": example["challenge_id"],
                                "root_id": example["root_id"], "split": split})
                roots.setdefault(example["root_id"], set()).add(split)
        crossings = {root: sorted(splits) for root, splits in roots.items() if len(splits) > 1}
        manifest_hash = text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True))
        source_manifest_hash = text_hash(json.dumps(manifest, ensure_ascii=False, sort_keys=True))
        datasets.append({"dataset_id": f"DS{len(datasets) + 1:06d}", "created_at": None,
                         "grammar_version": manifest.get("grammar_version"),
                         "split_strategy": manifest.get("split_strategy") or manifest.get("protocol") or "legacy_unknown",
                         "seed": manifest.get("seed"), "generation_config": manifest.get("preparation", {}),
                         "examples": members, "manifest_hash": manifest_hash,
                         "source_manifest_hash": source_manifest_hash,
                         "source_path": path.relative_to(repository_root).as_posix(),
                         "allow_root_split_override": bool(crossings),
                         "root_split_override_reason": "legacy assignments preserved as evidence" if crossings else None,
                         "root_split_crossings": crossings})
        if missing: unresolved.append({"dataset_path": path.relative_to(repository_root).as_posix(),
                                       "missing_legacy_example_ids": sorted(set(missing))})
    return datasets, unresolved


def _historical_runs(repository_root: Path, datasets: list[dict]) -> list[dict]:
    by_source_hash = {row.get("source_manifest_hash"): row for row in datasets}
    runs = []
    artifact_root = repository_root / "artifacts" / "nlp"
    configuration_paths = list(artifact_root.glob("*/configuration.json"))
    configuration_paths.extend((artifact_root / ".archive").glob("*/configuration.json"))
    for configuration_path in sorted(configuration_paths):
        configuration = read_json(configuration_path)
        embedded = configuration.get("dataset_manifest")
        dataset = by_source_hash.get(text_hash(json.dumps(embedded, ensure_ascii=False, sort_keys=True))) if isinstance(embedded, dict) else None
        runs.append({"run_id": f"RUN{len(runs) + 1:06d}", "dataset_id": dataset.get("dataset_id") if dataset else None,
                     "dataset_manifest_hash": dataset.get("manifest_hash") if dataset else None,
                     "grammar_version": configuration.get("grammar_version"), "seed": configuration.get("seed"),
                     "git_commit": configuration.get("git_commit"), "configuration": configuration,
                     "splits_used": ["train", "validation"], "started_at": None, "ended_at": None,
                     "actual_example_ids": [],
                     "provenance_status": "linked_from_embedded_manifest" if dataset else "legacy_unresolved",
                     "source_path": configuration_path.parent.relative_to(repository_root).as_posix()})
    return runs


def build_migration_plan(repository_root: Path, *, include_synthetic: bool = True) -> MigrationPlan:
    source_path = repository_root / "data" / "challenges.json"
    labels_path = repository_root / "annotations" / "realistic-v2" / "labels.json"
    synthetic_path = repository_root / "artifacts" / "nlp" / ".archive" / "synthetic-demo-v4" / "examples.json"
    source_rows = read_json(source_path); label_rows = read_json(labels_path)
    if not isinstance(source_rows, list) or not isinstance(label_rows, list): raise ValueError("Migration inputs must be arrays")
    challenges: list[dict] = []; variants: list[dict] = []; annotations: list[dict] = []; examples: list[dict] = []
    legacy = [{"legacy_id": old, "challenge_id": new, "mapping_status": "confirmed_by_project_brief",
               "source_record_present": any(row.get("example_id") == f"USER:{old}" for row in label_rows)}
              for old, new in KNOWN_LEGACY_IDS.items()]
    reserved = {row["challengeId"] for row in source_rows if isinstance(row.get("challengeId"), str) and row["challengeId"].startswith("CH")}
    reserved.update(KNOWN_LEGACY_IDS.values())
    allocator = ChallengeIdAllocator(reserved)
    variant_by_source: dict[str, str] = {}
    for row in sorted(source_rows, key=lambda value: value.get("challengeId", "")):
        cid = row.get("challengeId")
        if cid not in reserved or "-" in cid: continue
        challenges.append({"challenge_id": cid, "parent_id": None, "root_id": cid,
                           "challenge_text": row.get("challengeText") or row.get("roughText") or "",
                           "source": "chess_simp", "generation_method": "collected",
                           "source_reference": {"video_id": row.get("sourceVideoId"), "url": row.get("sourceUrl")},
                           "created_at": None, "status": "active" if row.get("reviewStatus") != "removed" else "retired",
                           "implementation": {"phase": "", "grammar_support": "", "agent_support": "", "difficulty": ""}})
        variant = _canonical_variant(row, len(variants) + 1); variants.append(variant); variant_by_source[cid] = variant["text_variant_id"]
        legacy.append({"legacy_id": cid, "challenge_id": cid, "mapping_status": "identity", "source_record_present": True})
    # Explicit semantic modifications. MO000002 remains reserved/mapped but absent.
    label_by_legacy = {row.get("example_id", "").removeprefix("USER:"): row for row in label_rows}
    for old, cid in KNOWN_LEGACY_IDS.items():
        row = label_by_legacy.get(old)
        if row is None: continue
        root = cid.split("-")[0]
        challenges.append({"challenge_id": cid, "parent_id": root, "root_id": root,
                           "challenge_text": row["text"], "source": "user_authored",
                           "generation_method": "manually_modified", "source_reference": {"legacy_id": old},
                           "created_at": None, "status": "active",
                           "implementation": {"phase": "1.1.0", "grammar_support": "Implemented", "agent_support": "Pending", "difficulty": ""}})
    challenge_ids = {row["challenge_id"] for row in challenges}
    exact_variant: dict[tuple[str, str], str] = {(row["challenge_id"], normalize_text(row["text"])): row["text_variant_id"] for row in variants}
    def add_variant(cid: str, text: str, variant_type: str, method: str, source_variant: str | None = None) -> str:
        key = cid, normalize_text(text)
        if key in exact_variant: return exact_variant[key]
        vid = f"TV{len(variants) + 1:06d}"
        variants.append({"text_variant_id": vid, "challenge_id": cid, "text": text, "text_sha256": text_hash(text),
                         "variant_type": variant_type, "generation_method": method,
                         "source_variant_id": source_variant, "source_reference": None})
        exact_variant[key] = vid; return vid
    legacy_example_to_refs: dict[str, tuple[str, str]] = {}
    example_by_legacy: dict[str, dict] = {}
    group_challenges: dict[str, set[str]] = {}
    unresolved = []
    for row in label_rows:
        legacy_id = row["example_id"]
        supplied = legacy_id.removeprefix("USER:")
        if supplied in KNOWN_LEGACY_IDS: cid = KNOWN_LEGACY_IDS[supplied]
        elif supplied.startswith("CH") and supplied in challenge_ids: cid = supplied
        elif row.get("source_challenge_id") in challenge_ids: cid = row["source_challenge_id"]
        else:
            unresolved.append({"legacy_example_id": legacy_id, "reason": "no confident challenge identity"}); continue
        vid = add_variant(cid, row["text"], "canonical" if variant_by_source.get(cid) == exact_variant.get((cid, normalize_text(row["text"]))) else "alternate",
                          "collected" if row.get("annotation_origin") == "collected" else "manually_authored",
                          variant_by_source.get(cid))
        legacy_example_to_refs[legacy_id] = cid, vid
        status, grammar, assumptions, reason = _target(row)
        aid = f"AN{len(annotations) + 1:06d}"
        annotations.append({"annotation_id": aid, "challenge_id": cid, "text_variant_id": vid,
                            "grammar_version": row.get("target", {}).get("grammar_version", GRAMMAR_VERSION),
                            "status": status, "grammar": grammar, "assumptions": assumptions, "reason": reason,
                            "review_status": row.get("review_status"), "human_reviewed": bool(row.get("human_reviewed")),
                            "reviewer": row.get("reviewer"), "provenance": row.get("provenance"),
                            "annotator": row.get("annotator"), "notes": row.get("label_notes", ""),
                            "legacy_example_id": legacy_id})
        examples.append({"example_id": f"EX{len(examples) + 1:06d}", "challenge_id": cid,
                         "root_id": cid.split("-")[0], "text_variant_id": vid, "annotation_id": aid,
                         "generation_method": "collected" if row.get("annotation_origin") == "collected" else "manual",
                         "generation_run_id": None, "legacy_example_id": legacy_id})
        example_by_legacy[legacy_id] = examples[-1]
        if row.get("group_id"): group_challenges.setdefault(row["group_id"], set()).add(cid)
    synthetic_count = 0
    if include_synthetic and synthetic_path.is_file():
        synthetic_rows = read_json(synthetic_path)
        by_meaning: dict[str, list[dict]] = {}
        for row in synthetic_rows:
            result = TranslationResult.from_dict(row["target"])
            key = row.get("meaning_id") or meaning_key(result)
            by_meaning.setdefault(key, []).append(row)
        for meaning in sorted(by_meaning):
            rows = sorted(by_meaning[meaning], key=lambda row: (row.get("generation", {}).get("template_variant", 0), row["example_id"]))
            cid = allocator.allocate_root(); challenge_ids.add(cid)
            challenges.append({"challenge_id": cid, "parent_id": None, "root_id": cid,
                               "challenge_text": rows[0]["text"], "source": "synthetic",
                               "generation_method": "synthetically_generated", "source_reference": {"meaning_id": meaning},
                               "created_at": None, "status": "active",
                               "implementation": {"phase": "1.1.0", "grammar_support": "Implemented", "agent_support": "Pending", "difficulty": ""}})
            first_vid = None
            for index, row in enumerate(rows):
                vid = add_variant(cid, row["text"], "canonical" if index == 0 else "paraphrase",
                                  "synthetically_generated", first_vid)
                first_vid = first_vid or vid
                status, grammar, assumptions, reason = _target(row)
                aid = f"AN{len(annotations) + 1:06d}"
                annotations.append({"annotation_id": aid, "challenge_id": cid, "text_variant_id": vid,
                                    "grammar_version": row["target"].get("grammar_version", GRAMMAR_VERSION),
                                    "status": status, "grammar": grammar, "assumptions": assumptions, "reason": reason,
                                    "review_status": row.get("review_status"), "human_reviewed": False, "reviewer": None,
                                    "provenance": row.get("provenance"), "annotator": None, "notes": "",
                                    "legacy_example_id": row["example_id"]})
                examples.append({"example_id": f"EX{len(examples) + 1:06d}", "challenge_id": cid, "root_id": cid,
                                 "text_variant_id": vid, "annotation_id": aid, "generation_method": "synthetic_paraphrase",
                                 "generation_run_id": row.get("generation", {}).get("seed"), "legacy_example_id": row["example_id"]})
                example_by_legacy[row["example_id"]] = examples[-1]
                if row.get("group_id"): group_challenges.setdefault(row["group_id"], set()).add(cid)
                synthetic_count += 1
    # Preserve training examples that exist only inside historical prepared
    # datasets. Strong parent/grammar/group evidence reuses identity; otherwise a
    # stable independent historical challenge is allocated and flagged.
    historical_only_allocations = []
    prepared_dirs = sorted([path for path in _artifact_directories(repository_root)
                            if path.is_dir() and (path / "manifest.json").is_file()
                            and all((path / f"{split}.json").is_file() for split in ("train", "validation", "test"))],
                           key=lambda path: path.name)
    historical_rows: dict[str, dict] = {}
    for path in prepared_dirs:
        for split in ("train", "validation", "test"):
            for row in read_json(path / f"{split}.json"):
                historical_rows.setdefault(row["example_id"], row)
    grammar_challenges: dict[str, set[str]] = {}
    for annotation in annotations:
        if annotation.get("grammar"): grammar_challenges.setdefault(annotation["grammar"], set()).add(annotation["challenge_id"])
    allocated_groups: dict[str, str] = {}
    for legacy_id, row in sorted(historical_rows.items()):
        if legacy_id in example_by_legacy: continue
        target = row.get("target") or {}; rules = target.get("rules") or []
        grammar = rules[0] if target.get("status") == "translated" and len(rules) == 1 else None
        parent = example_by_legacy.get(row.get("parent_example_id"))
        grammar_ids = grammar_challenges.get(grammar, set()) if grammar else set()
        group_ids = group_challenges.get(row.get("group_id"), set())
        evidence = ""
        if parent: cid, evidence = parent["challenge_id"], "parent_example_id"
        elif len(grammar_ids) == 1: cid, evidence = next(iter(grammar_ids)), "exact_grammar"
        elif len(group_ids) == 1: cid, evidence = next(iter(group_ids)), "declared_group"
        else:
            group_key = row.get("group_id") or f"example:{legacy_id}"
            cid = allocated_groups.get(group_key)
            if cid is None:
                cid = allocator.allocate_root(); allocated_groups[group_key] = cid
                challenges.append({"challenge_id": cid, "parent_id": None, "root_id": cid,
                                   "challenge_text": row["text"], "source": "historical_unresolved",
                                   "generation_method": row.get("provenance", "legacy_unknown"),
                                   "source_reference": {"legacy_group_id": row.get("group_id")}, "created_at": None,
                                   "status": "active", "implementation": {"phase": "", "grammar_support": "", "agent_support": "", "difficulty": ""}})
                historical_only_allocations.append({"challenge_id": cid, "legacy_group_id": row.get("group_id"),
                                                    "reason": "no unique parent, grammar, or known group identity"})
            evidence = "allocated_historical_independent"
        source_variant = parent["text_variant_id"] if parent else None
        vid = add_variant(cid, row["text"], "paraphrase" if source_variant else "canonical",
                          row.get("provenance", "legacy_unknown"), source_variant)
        status, grammar, assumptions, reason = _target(row)
        aid = f"AN{len(annotations) + 1:06d}"
        annotations.append({"annotation_id": aid, "challenge_id": cid, "text_variant_id": vid,
                            "grammar_version": target.get("grammar_version", GRAMMAR_VERSION), "status": status,
                            "grammar": grammar, "assumptions": assumptions, "reason": reason,
                            "review_status": row.get("review_status"), "human_reviewed": bool(row.get("human_reviewed")),
                            "reviewer": row.get("reviewer"), "provenance": row.get("provenance"),
                            "annotator": row.get("annotator"), "notes": row.get("label_notes", ""),
                            "legacy_example_id": legacy_id, "identity_evidence": evidence})
        examples.append({"example_id": f"EX{len(examples) + 1:06d}", "challenge_id": cid,
                         "root_id": cid.split("-")[0], "text_variant_id": vid, "annotation_id": aid,
                         "generation_method": row.get("provenance", "legacy_unknown"),
                         "generation_run_id": None, "legacy_example_id": legacy_id, "identity_evidence": evidence})
        example_by_legacy[legacy_id] = examples[-1]
        if row.get("group_id"): group_challenges.setdefault(row["group_id"], set()).add(cid)
        if grammar: grammar_challenges.setdefault(grammar, set()).add(cid)
    datasets, unresolved_datasets = _historical_datasets(repository_root, examples)
    runs = _historical_runs(repository_root, datasets)
    artifacts = _artifact_rows(repository_root)
    run_by_path = {row["source_path"]: row for row in runs}
    for artifact in artifacts:
        run = run_by_path.get(artifact["path"])
        if run:
            artifact.update(run_id=run["run_id"], dataset_id=run["dataset_id"],
                            provenance_status=run["provenance_status"])
    snapshot = RegistrySnapshot(challenges=sorted(challenges, key=lambda r: r["challenge_id"]),
                                text_variants=variants, annotations=annotations, examples=examples,
                                legacy_ids=sorted(legacy, key=lambda r: r["legacy_id"]),
                                datasets=datasets, runs=runs, artifacts=artifacts)
    integrity = validate_registry(snapshot, repository_root)
    inputs = {str(path.relative_to(repository_root)).replace("\\", "/"): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (source_path, labels_path, synthetic_path) if path.is_file()}
    report = {"migration_version": "challenge_registry_v1", "grammar_version": GRAMMAR_VERSION,
              "inputs": inputs, "include_synthetic": include_synthetic, "known_absent_legacy_ids":
              [old for old in KNOWN_LEGACY_IDS if old not in label_by_legacy],
              "unresolved_records": unresolved, "unresolved_dataset_members": unresolved_datasets,
              "historical_independent_allocations": historical_only_allocations,
              "synthetic_examples_migrated": synthetic_count,
              "integrity": integrity}
    return MigrationPlan(snapshot, report)


def apply_migration(repository_root: Path, registry_root: Path, *, include_synthetic: bool = True) -> dict[str, Any]:
    """Build from immutable legacy inputs; identical inputs produce identical JSONL files."""
    plan = build_migration_plan(repository_root, include_synthetic=include_synthetic)
    if not plan.report["integrity"]["valid"]:
        raise ValueError("Migration plan failed integrity validation")
    previous_report_path = registry_root / "migration_report.json"
    if previous_report_path.is_file():
        previous = read_json(previous_report_path)
        filenames = {"challenges": "challenges.jsonl", "text_variants": "text_variants.jsonl",
                     "annotations": "annotations.jsonl", "annotation_reviews": "annotation_reviews.jsonl",
                     "training_examples": "training_examples.jsonl",
                     "legacy_ids": "legacy_ids.jsonl", "datasets": "datasets.jsonl", "runs": "runs.jsonl",
                     "artifacts": "artifacts.jsonl"}
        changed = [name for name, expected in previous.get("registry_hashes", {}).items()
                   if not (registry_root / filenames[name]).is_file()
                   or text_hash((registry_root / filenames[name]).read_text(encoding="utf-8")) != expected]
        if changed:
            raise ValueError("Registry changed since migration; refusing to overwrite authoritative data: " + ", ".join(changed))
    hashes = write_registry(registry_root, plan.snapshot)
    report = {**plan.report, "registry_hashes": hashes,
              "applied_at": datetime.now(timezone.utc).isoformat()}
    report_path = registry_root / "migration_report.json"
    descriptor, temporary = tempfile.mkstemp(prefix="migration_report.", suffix=".tmp", dir=registry_root)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False); stream.write("\n")
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, report_path)
    except BaseException:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
        raise
    return report
