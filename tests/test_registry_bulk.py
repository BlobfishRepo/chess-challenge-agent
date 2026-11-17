import json

import pytest

from chess_app.registry.bulk import import_annotations, import_paraphrases, load_batch
from chess_app.nlp.contracts import text_hash
from chess_app.registry.storage import load_registry, write_registry
from tests.test_registry import _snapshot


def _empty():
    snapshot = _snapshot(); snapshot.annotations = []; snapshot.examples = []
    return snapshot


def test_minimal_translation_batch_resolves_canonical_variant_and_validates_grammar():
    rows = [
        {"import_id": "a", "challenge_id": "CH000003", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"},
        {"import_id": "b", "challenge_id": "CH000003-0001", "reason": "Not representable"},
        {"import_id": "c", "challenge_id": "CH000004", "grammar": "CHALLENGE(BROKEN(T))"},
    ]
    result, report = import_annotations(_empty(), rows, batch_id="chatgpt-1")
    assert report["created_count"] == 2 and report["invalid_count"] == 1
    assert [row["status"] for row in result.annotations] == ["translated", "unsupported"]
    assert result.annotations[0]["text_variant_id"] == "TV000001"
    assert "invalid" in report["invalid"][0]["error"].lower() or "unknown" in report["invalid"][0]["error"].lower()


def test_apply_is_all_or_nothing_and_reimport_is_safe(tmp_path):
    snapshot = _empty(); write_registry(tmp_path, snapshot)
    good = {"import_id": "a", "challenge_id": "CH000003", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"}
    bad = {"import_id": "b", "challenge_id": "CH999999", "reason": "missing"}
    with pytest.raises(ValueError, match="partial"):
        import_annotations(snapshot, [good, bad], batch_id="batch", apply=True, registry_root=tmp_path)
    assert not load_registry(tmp_path).annotations
    _, first = import_annotations(snapshot, [good], batch_id="batch", apply=True, registry_root=tmp_path)
    _, second = import_annotations(load_registry(tmp_path), [good], batch_id="batch")
    assert first["created_count"] == 1 and second["reused_count"] == 1
    changed = {**good, "grammar": "CHALLENGE(ACHIEVE(CAPTURE(T)))"}
    _, conflict = import_annotations(load_registry(tmp_path), [changed], batch_id="batch")
    assert conflict["invalid_count"] == 1


def test_correction_requires_explicit_replaces():
    original = {"import_id": "a", "challenge_id": "CH000003", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"}
    snapshot, _ = import_annotations(_empty(), [original], batch_id="one")
    correction = {"import_id": "b", "challenge_id": "CH000003", "reason": "Actually unsupported"}
    _, rejected = import_annotations(snapshot, [correction], batch_id="two")
    assert rejected["invalid_count"] == 1
    correction["replaces"] = snapshot.annotations[0]["annotation_id"]
    revised, accepted = import_annotations(snapshot, [correction], batch_id="two")
    assert accepted["created_count"] == 1
    assert revised.annotations[0]["annotation_state"] == "superseded"


def test_paraphrase_import_copies_validated_grammar_and_ancestry():
    snapshot, _ = import_annotations(_empty(), [{"import_id": "a", "challenge_id": "CH000003",
        "grammar": "CHALLENGE(FORBID(CAPTURE(T)))"}], batch_id="translations")
    result, report = import_paraphrases(snapshot, [{"import_id": "p1", "challenge_id": "CH000003",
        "text": "Captures are forbidden."}], batch_id="paraphrases")
    assert report["created_count"] == 1
    assert result.annotations[-1]["grammar"] == result.annotations[0]["grammar"]
    assert result.examples[-1]["parent_example_id"] == result.examples[0]["example_id"]


def test_load_batch_accepts_json_and_jsonl(tmp_path):
    rows = [{"import_id": "a"}, {"import_id": "b"}]
    array = tmp_path / "batch.json"; array.write_text(json.dumps(rows), encoding="utf-8")
    lines = tmp_path / "batch.jsonl"; lines.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    assert load_batch(array) == rows and load_batch(lines) == rows


def test_imports_are_unapproved_unless_complete_approval_is_explicit():
    grammar = "CHALLENGE(FORBID(CAPTURE(T)))"
    unapproved, report = import_annotations(_empty(), [{"import_id": "plain", "challenge_id": "CH000003",
        "grammar": grammar}], batch_id="plain-batch")
    assert report["invalid_count"] == 0
    assert unapproved.annotations[0]["review_status"] == "machine_checked"
    assert unapproved.annotations[0]["human_reviewed"] is False

    approved_row = {"import_id": "reviewed", "challenge_id": "CH000003", "grammar": grammar,
        "review_status": "approved", "human_reviewed": True, "reviewer": "mimhoff",
        "approved_at": "2026-11-17T12:00:00-05:00", "approval_id": "approval-reviewed",
        "text_sha256": text_hash("A"), "grammar_sha256": text_hash(grammar)}
    approved, approved_report = import_annotations(_empty(), [approved_row], batch_id="reviewed-batch")
    annotation = approved.annotations[0]
    assert approved_report["invalid_count"] == 0
    assert annotation["provenance"] == "agent_annotation"
    assert annotation["human_reviewed"] is True and annotation["review_status"] == "approved"
    assert annotation["reviewer"] == "mimhoff"
    assert approved.annotation_reviews[0]["annotation_id"] == annotation["annotation_id"]
    assert approved.examples[0]["annotation_id"] == annotation["annotation_id"]


def test_approved_import_rejects_partial_or_mismatched_review_metadata():
    grammar = "CHALLENGE(FORBID(CAPTURE(T)))"
    partial = {"import_id": "partial", "challenge_id": "CH000003", "grammar": grammar,
               "human_reviewed": True}
    _, partial_report = import_annotations(_empty(), [partial], batch_id="reviewed")
    assert partial_report["invalid_count"] == 1
    mismatched = {"import_id": "stale", "challenge_id": "CH000003", "grammar": grammar,
        "review_status": "approved", "human_reviewed": True, "reviewer": "mimhoff",
        "approved_at": "2026-11-17T12:00:00-05:00", "approval_id": "approval-stale",
        "text_sha256": "wrong", "grammar_sha256": text_hash(grammar)}
    _, stale_report = import_annotations(_empty(), [mismatched], batch_id="reviewed")
    assert stale_report["invalid_count"] == 1
