from copy import deepcopy

import pytest

from chess_app.registry.approvals import annotation_review_hashes, approve_annotations
from chess_app.registry.releases import resolve_dataset_release
from chess_app.registry.review_export import build_annotation_review_export, build_approval_template
from chess_app.registry.storage import load_registry, write_registry
from chess_app.registry.validation import validate_registry
from tests.test_registry import _snapshot


def _manifest(snapshot, annotation_id="AN000001", **changes):
    annotation = next(row for row in snapshot.annotations if row["annotation_id"] == annotation_id)
    row = {"approval_id": "review-01-" + annotation_id, "annotation_id": annotation_id,
           "reviewer": "mimhoff", "approved_at": "2026-11-17T12:00:00-05:00",
           **annotation_review_hashes(snapshot, annotation)}
    row.update(changes)
    return row


def test_approval_template_keeps_human_decision_fields_blank():
    snapshot = _snapshot()
    result = build_approval_template(snapshot, ["AN000001"])
    row = result["approvals"][0]
    assert row["annotation_id"] == "AN000001"
    assert row["approval_id"] is None and row["reviewer"] is None and row["approved_at"] is None
    assert row["text_sha256"] and row["grammar_sha256"]


def test_approval_dry_run_and_atomic_apply_preserve_links_provenance_and_datasets(tmp_path):
    snapshot = _snapshot()
    snapshot.annotations[0].update(provenance="agent_annotation", annotator="ChatGPT",
                                   review_status="machine_checked", human_reviewed=False, reviewer=None,
                                   annotation_state="active", revision_number=1)
    snapshot.datasets = [{"dataset_id": "DS000001", "manifest_hash": "fixed",
                          "examples": [{"example_id": "EX000001", "split": "train"}]}]
    original_examples = deepcopy(snapshot.examples); original_datasets = deepcopy(snapshot.datasets)
    dry, report = approve_annotations(snapshot, [_manifest(snapshot)], batch_id="review-01")
    assert report["invalid_count"] == 0 and snapshot.annotations[0]["human_reviewed"] is False
    assert dry.annotations[0]["provenance"] == "agent_annotation"
    assert dry.examples == original_examples and dry.datasets == original_datasets
    assert validate_registry(dry)["valid"]
    _, splits = resolve_dataset_release(dry, "DS000001")
    assert splits["train"][0]["review_status"] == "approved"

    write_registry(tmp_path, snapshot)
    approve_annotations(snapshot, [_manifest(snapshot)], batch_id="review-01", apply=True,
                        registry_root=tmp_path)
    loaded = load_registry(tmp_path)
    assert loaded.annotations[0]["human_reviewed"] is True
    assert loaded.annotations[0]["provenance"] == "agent_annotation"
    assert loaded.examples == original_examples and loaded.datasets == original_datasets
    assert loaded.annotation_reviews[0]["approval_id"] == "review-01-AN000001"


def test_approval_rejects_stale_superseded_and_partial_batches():
    snapshot = _snapshot()
    snapshot.annotations[0].update(annotation_state="active", review_status="machine_checked",
                                   human_reviewed=False, provenance="agent_annotation")
    stale = _manifest(snapshot, grammar_sha256="wrong")
    result, report = approve_annotations(snapshot, [stale], batch_id="review")
    assert report["invalid_count"] == 1 and not result.annotation_reviews

    superseded = deepcopy(snapshot); superseded.annotations[0]["annotation_state"] = "superseded"
    _, report = approve_annotations(superseded, [_manifest(superseded)], batch_id="review")
    assert report["invalid_count"] == 1

    good = _manifest(snapshot)
    result, report = approve_annotations(snapshot, [good, _manifest(snapshot, "AN000002",
        approval_id="other", grammar_sha256="wrong")], batch_id="review")
    assert report["invalid_count"] == 1
    with pytest.raises(ValueError, match="partial"):
        approve_annotations(snapshot, [good, _manifest(snapshot, "AN000002",
            approval_id="other", grammar_sha256="wrong")], batch_id="review", apply=True,
            registry_root=pytest.TempPathFactory)
    assert snapshot.annotations[0].get("human_reviewed") is not True


def test_review_export_groups_without_deduplicating_competing_annotations():
    snapshot = _snapshot()
    for annotation in snapshot.annotations:
        annotation.update(annotation_state="active", provenance="agent_annotation",
                          review_status="machine_checked", human_reviewed=False)
    competitor = deepcopy(snapshot.annotations[0]); competitor["annotation_id"] = "AN000099"
    competitor["grammar"] = "CHALLENGE(ACHIEVE(CAPTURE(T)))"
    snapshot.annotations.append(competitor)
    snapshot.examples.append({**snapshot.examples[0], "example_id": "EX000099", "annotation_id": "AN000099"})
    artifact = build_annotation_review_export(snapshot)
    root = next(row for row in artifact["roots"] if row["root_challenge_id"] == "CH000003")
    exported = [annotation for identity in root["challenge_identities"]
                for annotation in identity["annotations"]]
    assert {row["annotation_id"] for row in exported} >= {"AN000001", "AN000002", "AN000099"}
    assert artifact["counts"]["root_challenges"] == 2  # synthetic CH000004 is excluded
    assert any(row["root_challenge_id"] == "CH000003"
               for row in artifact["summary"]["roots_with_multiple_annotations"])
