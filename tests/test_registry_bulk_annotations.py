import json

from chess_app.registry.bulk import import_annotations, load_annotation_batch
from chess_app.registry.storage import load_registry, write_registry
from chess_app.registry.validation import validate_registry
from tests.test_registry import _snapshot


def _empty_snapshot():
    snapshot = _snapshot()
    snapshot.annotations = []
    snapshot.examples = []
    return snapshot


def test_batch_import_supports_all_statuses_and_provenance():
    snapshot = _empty_snapshot()
    rows = [
        {"import_id": "row-1", "challenge_id": "CH000003", "text_variant_id": "TV000001",
         "status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))",
         "provenance": "human_annotation", "human_reviewed": True, "reviewer": "Evelyn"},
        {"import_id": "row-2", "challenge_id": "CH000003-0001", "text_variant_id": "TV000002",
         "status": "unsupported", "reason": "Not represented by Grammar v1.1",
         "provenance": "agent_annotation", "annotator": "ChatGPT"},
        {"import_id": "row-3", "challenge_id": "CH000004", "text_variant_id": "TV000003",
         "status": "ambiguous", "reason": "Two plausible readings"},
    ]
    result, report = import_annotations(snapshot, rows, batch_id="review-2026-11")
    assert report["created_count"] == 3 and report["invalid_count"] == 0
    assert {row["status"] for row in result.annotations} == {"translated", "unsupported", "ambiguous"}
    assert len(result.examples) == 3
    assert all(row["source_reference"]["batch_id"] == "review-2026-11" for row in result.annotations)
    assert validate_registry(result)["valid"]


def test_batch_reimport_is_noop_and_conflicting_reuse_is_rejected(tmp_path):
    snapshot = _empty_snapshot()
    write_registry(tmp_path, snapshot)
    row = {"import_id": "stable-1", "challenge_id": "CH000003", "text_variant_id": "TV000001",
           "status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"}
    _, first = import_annotations(snapshot, [row], batch_id="stable", apply=True, registry_root=tmp_path)
    loaded = load_registry(tmp_path)
    _, second = import_annotations(loaded, [row], batch_id="stable", apply=True, registry_root=tmp_path)
    assert first["created_count"] == 1
    assert second["created_count"] == 0 and second["reused_count"] == 1
    changed = {**row, "status": "unsupported", "grammar": None, "reason": "Changed"}
    unchanged, conflict = import_annotations(load_registry(tmp_path), [changed], batch_id="stable")
    assert conflict["invalid_count"] == 1
    assert len(unchanged.annotations) == 1 and len(unchanged.examples) == 1


def test_batch_correction_requires_explicit_supersession():
    snapshot = _empty_snapshot()
    original = {"import_id": "original", "challenge_id": "CH000003", "text_variant_id": "TV000001",
                "status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"}
    result, _ = import_annotations(snapshot, [original], batch_id="one")
    correction = {"import_id": "correction", "challenge_id": "CH000003", "text_variant_id": "TV000001",
                  "status": "ambiguous", "reason": "Needs clarification"}
    unchanged, rejected = import_annotations(result, [correction], batch_id="two")
    assert rejected["invalid_count"] == 1
    assert unchanged.annotations[0]["annotation_state"] == "active"
    correction["supersedes_annotation_id"] = result.annotations[0]["annotation_id"]
    revised, accepted = import_annotations(result, [correction], batch_id="two")
    assert accepted["created_count"] == 1
    assert revised.annotations[0]["annotation_state"] == "superseded"
    assert revised.annotations[1]["supersedes_annotation_id"] == revised.annotations[0]["annotation_id"]


def test_batch_rejects_all_duplicate_import_ids_and_bad_references():
    rows = [
        {"import_id": "duplicate", "challenge_id": "CH000003", "text_variant_id": "TV000001",
         "status": "ambiguous", "reason": "One"},
        {"import_id": "duplicate", "challenge_id": "CH000003", "text_variant_id": "TV000001",
         "status": "ambiguous", "reason": "Two"},
        {"import_id": "unknown", "challenge_id": "CH999999", "text_variant_id": "TV000001",
         "status": "unsupported", "reason": "Missing"},
    ]
    result, report = import_annotations(_empty_snapshot(), rows, batch_id="bad")
    assert report["created_count"] == 0 and report["invalid_count"] == 3
    assert not result.annotations and not result.examples


def test_load_annotation_batch_accepts_json_and_jsonl(tmp_path):
    rows = [{"import_id": "a"}, {"import_id": "b"}]
    json_path = tmp_path / "batch.json"
    json_path.write_text(json.dumps(rows), encoding="utf-8")
    jsonl_path = tmp_path / "batch.jsonl"
    jsonl_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert load_annotation_batch(json_path) == rows
    assert load_annotation_batch(jsonl_path) == rows
