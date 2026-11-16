import csv
import json
from pathlib import Path

import pytest

from chess_app.registry.datasets import create_dataset_release
from chess_app.registry.duplicates import duplicate_report
from chess_app.registry.ids import ChallengeIdAllocator, challenge_id_parts
from chess_app.registry.migration import KNOWN_LEGACY_IDS, apply_migration, build_migration_plan
from chess_app.registry.operations import add_annotation, add_challenge, add_paraphrase, revise_annotation
from chess_app.registry.storage import RegistryPaths, RegistrySnapshot, load_registry, write_jsonl_atomic, write_registry
from chess_app.registry.validation import validate_registry
from chess_app.registry.viewer import export_viewer
from chess_app.registry.bridge import build_registry_prepared, sync_collection


def _snapshot():
    challenges = [
        {"challenge_id": "CH000003", "parent_id": None, "root_id": "CH000003", "challenge_text": "A", "source": "chess_simp", "status": "active", "implementation": {}},
        {"challenge_id": "CH000003-0001", "parent_id": "CH000003", "root_id": "CH000003", "challenge_text": "B", "source": "user_authored", "status": "active", "implementation": {}},
        {"challenge_id": "CH000004", "parent_id": None, "root_id": "CH000004", "challenge_text": "C", "source": "synthetic", "status": "active", "implementation": {}},
        {"challenge_id": "CH000005", "parent_id": None, "root_id": "CH000005", "challenge_text": "D", "source": "user_authored", "status": "active", "implementation": {}},
    ]
    variants = []
    annotations = []
    examples = []
    for number, challenge in enumerate(challenges, 1):
        vid, aid, eid = f"TV{number:06d}", f"AN{number:06d}", f"EX{number:06d}"
        text = challenge["challenge_text"]
        from chess_app.nlp.contracts import text_hash
        variants.append({"text_variant_id": vid, "challenge_id": challenge["challenge_id"], "text": text,
                         "text_sha256": text_hash(text), "variant_type": "canonical", "source_variant_id": None})
        annotations.append({"annotation_id": aid, "challenge_id": challenge["challenge_id"], "text_variant_id": vid,
                            "status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"})
        examples.append({"example_id": eid, "challenge_id": challenge["challenge_id"],
                         "root_id": challenge["root_id"], "text_variant_id": vid, "annotation_id": aid})
    return RegistrySnapshot(challenges, variants, annotations, examples)


def test_id_validation_allocation_and_modification_of_modification():
    allocator = ChallengeIdAllocator({"CH000003", "CH000003-0001", "CH000973"})
    assert allocator.allocate_root() == "CH000974"
    assert allocator.allocate_derived("CH000003-0001") == "CH000003-0002"
    assert challenge_id_parts("CH000003-0002") == ("CH000003", 2)
    with pytest.raises(ValueError): challenge_id_parts("CH000003-0001-0001")


def test_known_legacy_mapping_is_permanent():
    assert KNOWN_LEGACY_IDS == {"MO000001": "CH000003-0001", "MO000002": "CH000011-0001",
                                "MO000003": "CH000057-0001", "MO000004": "CH000013-0001"}


def test_paraphrase_keeps_identity_and_semantic_modification_derives(tmp_path):
    snapshot = _snapshot(); paths = RegistryPaths(tmp_path); write_registry(tmp_path, snapshot)
    variant = add_paraphrase(snapshot, paths, "CH000003", "Same meaning")
    assert variant["challenge_id"] == "CH000003"
    challenge, _ = add_challenge(snapshot, paths, "Changed meaning", source="user_authored", parent_id="CH000003-0001")
    assert challenge["challenge_id"] == "CH000003-0002" and challenge["root_id"] == "CH000003"


def test_annotation_operation_supports_all_statuses_and_links_examples(tmp_path):
    snapshot = _snapshot(); snapshot.annotations = []; snapshot.examples = []
    paths = RegistryPaths(tmp_path); write_registry(tmp_path, snapshot)
    translated = add_annotation(
        snapshot, paths, "CH000003", "TV000001", "CHALLENGE(FORBID(CAPTURE(T)))",
        provenance="human_annotation", reviewer="Reviewer", human_reviewed=True)
    unsupported = add_annotation(
        snapshot, paths, "CH000003-0001", "TV000002", status="unsupported",
        reason="Requires an unsupported capability", provenance="human_annotation")
    ambiguous = add_annotation(
        snapshot, paths, "CH000004", "TV000003", status="ambiguous",
        reason="The requested behavior is unclear", provenance="human_annotation")
    assert [translated["status"], unsupported["status"], ambiguous["status"]] == [
        "translated", "unsupported", "ambiguous"]
    assert len(snapshot.examples) == 3
    assert {row["annotation_id"] for row in snapshot.examples} == {
        translated["annotation_id"], unsupported["annotation_id"], ambiguous["annotation_id"]}
    loaded = load_registry(tmp_path)
    assert validate_registry(loaded)["valid"]


def test_annotation_revision_preserves_history_and_new_releases_use_active_example(tmp_path):
    snapshot = _snapshot(); paths = RegistryPaths(tmp_path); write_registry(tmp_path, snapshot)
    revised = revise_annotation(
        snapshot, paths, "AN000001", status="unsupported",
        reason="Corrected after human review", provenance="human_annotation",
        reviewer="Reviewer", human_reviewed=True)
    old = next(row for row in snapshot.annotations if row["annotation_id"] == "AN000001")
    assert old["annotation_state"] == "superseded"
    assert revised["annotation_state"] == "active"
    assert revised["supersedes_annotation_id"] == "AN000001"
    assert revised["revision_number"] == 2
    assert any(row["annotation_id"] == "AN000001" for row in snapshot.examples)
    assert any(row["annotation_id"] == revised["annotation_id"] for row in snapshot.examples)
    release = create_dataset_release(snapshot, seed=2026)
    member_ids = {row["example_id"] for row in release["examples"]}
    old_example = next(row for row in snapshot.examples if row["annotation_id"] == "AN000001")
    new_example = next(row for row in snapshot.examples if row["annotation_id"] == revised["annotation_id"])
    assert old_example["example_id"] not in member_ids
    assert new_example["example_id"] in member_ids
    assert validate_registry(load_registry(tmp_path))["valid"]


def test_revision_validation_rejects_broken_lineage():
    snapshot = _snapshot()
    snapshot.annotations[1].update(
        challenge_id="CH000003", text_variant_id="TV000001",
        annotation_state="active", supersedes_annotation_id="AN000001", revision_number=4)
    report = validate_registry(snapshot)
    assert not report["valid"]
    assert any("not marked superseded" in error for error in report["errors"])
    assert any("revision_number does not follow" in error for error in report["errors"])


def test_root_grouped_dataset_never_leaks_family():
    snapshot = _snapshot(); release = create_dataset_release(snapshot, seed=2026)
    by_root = {}
    for member in release["examples"]: by_root.setdefault(member["root_id"], set()).add(member["split"])
    assert all(len(splits) == 1 for splits in by_root.values())


def test_validation_detects_cross_split_and_missing_reference():
    snapshot = _snapshot()
    snapshot.datasets = [{"dataset_id": "DS000001", "allow_root_split_override": False, "examples": [
        {"example_id": "EX000001", "split": "train"}, {"example_id": "EX000002", "split": "test"}]}]
    snapshot.examples[0]["annotation_id"] = "AN999999"
    report = validate_registry(snapshot)
    assert not report["valid"]
    assert any("crosses" in error for error in report["errors"])
    assert any("missing annotation" in error for error in report["errors"])


def test_duplicate_detection_flags_but_does_not_merge():
    snapshot = _snapshot(); duplicate = dict(snapshot.text_variants[0]); duplicate["text_variant_id"] = "TV999999"
    snapshot.text_variants.append(duplicate)
    report = duplicate_report(snapshot)
    assert report["exact_duplicate_variant_groups"] == [["TV000001", "TV999999"]]
    assert len(snapshot.challenges) == 4


def test_viewer_is_one_row_per_nonsynthetic_challenge(tmp_path):
    snapshot = _snapshot(); result = export_viewer(snapshot, tmp_path / "viewer")
    rows = list(csv.reader((tmp_path / "viewer" / "centralized_viewer.csv").open(encoding="utf-8")))
    assert result["rows"] == 3 and rows[0][0] == "Challenge ID"
    assert not any(row[0] == "CH000004" for row in rows)


def test_repository_migration_is_valid_complete_and_idempotent(tmp_path):
    root = Path(__file__).parents[1]
    first = build_migration_plan(root)
    assert first.report["integrity"]["valid"]
    assert first.report["known_absent_legacy_ids"] == ["MO000002"]
    assert first.report["unresolved_dataset_members"] == []
    apply_migration(root, tmp_path / "registry")
    bytes_first = {path.name: path.read_bytes() for path in (tmp_path / "registry").glob("*.jsonl")}
    apply_migration(root, tmp_path / "registry")
    bytes_second = {path.name: path.read_bytes() for path in (tmp_path / "registry").glob("*.jsonl")}
    assert bytes_first == bytes_second
    loaded = load_registry(tmp_path / "registry")
    assert validate_registry(loaded, root)["valid"]
    unresolved_runs = [run for run in loaded.runs if run.get("provenance_status") == "legacy_unresolved"]
    assert unresolved_runs and all(run["dataset_id"] is None for run in unresolved_runs)


def test_collection_sync_preserves_cleaned_previous_wording(tmp_path):
    snapshot = _snapshot()
    snapshot.challenges = snapshot.challenges[:2]; snapshot.text_variants = snapshot.text_variants[:2]
    snapshot.annotations = snapshot.annotations[:2]; snapshot.examples = snapshot.examples[:2]
    paths = RegistryPaths(tmp_path); write_registry(tmp_path, snapshot)
    sources = [{"challengeId": "CH000003", "challengeText": "Cleaned wording", "roughText": "clean rough",
                "sourceVideoId": "video", "sourceUrl": "url", "reviewStatus": "included"}]
    report = sync_collection(snapshot, paths, sources)
    assert report["text_changed"] == ["CH000003"]
    variants = [row for row in snapshot.text_variants if row["challenge_id"] == "CH000003"]
    assert {row["variant_type"] for row in variants} == {"canonical", "historical_canonical"}
    assert next(row for row in variants if row["variant_type"] == "canonical")["text"] == "Cleaned wording"


def test_registry_prepared_freezes_test_and_adds_new_root(tmp_path):
    root = Path(__file__).parents[1]; snapshot = load_registry(root / "data/registry")
    from chess_app.nlp.contracts import text_hash
    snapshot.challenges.append({"challenge_id": "CH999999", "parent_id": None, "root_id": "CH999999",
                                "challenge_text": "Never capture.", "source": "user_authored", "status": "active", "implementation": {}})
    snapshot.text_variants.append({"text_variant_id": "TV999999", "challenge_id": "CH999999", "text": "Never capture.",
                                   "text_sha256": text_hash("Never capture."), "variant_type": "canonical", "source_variant_id": None})
    snapshot.annotations.append({"annotation_id": "AN999999", "challenge_id": "CH999999", "text_variant_id": "TV999999",
                                 "grammar_version": "1.1.0", "status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))",
                                 "assumptions": [], "human_reviewed": False, "provenance": "human_annotation", "notes": ""})
    snapshot.examples.append({"example_id": "EX999999", "challenge_id": "CH999999", "root_id": "CH999999",
                              "text_variant_id": "TV999999", "annotation_id": "AN999999"})
    paths = RegistryPaths(tmp_path / "registry"); paths.root.mkdir(); write_jsonl_atomic(paths.datasets, snapshot.datasets)
    manifest, _ = build_registry_prepared(snapshot, base_dataset_path=root / "artifacts/nlp/.archive/flan-combined-v1",
                                           base_dataset_id="DS000001", output=tmp_path / "prepared", registry_paths=paths,
                                           new_example_ids=["EX999999"])
    assert sum(manifest["preparation"]["added"].values()) == 1
    assert manifest["splits"]["test"]["count"] == 31
    assert manifest["preparation"]["repaired_inherited_root_crossings"] == {"CH000057": ["train", "validation"]}
