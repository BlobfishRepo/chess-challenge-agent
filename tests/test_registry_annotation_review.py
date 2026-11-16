import json

from chess_app.nlp.contracts import text_hash
from chess_app.registry.annotation_review import (
    collected_review_items, filter_review_items, run_registry_review)
from chess_app.registry.storage import RegistrySnapshot, load_registry, write_registry


def _registry(tmp_path):
    root = tmp_path / "registry"
    snapshot = RegistrySnapshot(
        challenges=[{"challenge_id": "CH000001", "parent_id": None, "root_id": "CH000001",
                     "challenge_text": "Never capture.", "source": "chess_simp", "status": "active"}],
        text_variants=[{"text_variant_id": "TV000001", "challenge_id": "CH000001",
                        "text": "Never capture.", "text_sha256": text_hash("Never capture."),
                        "variant_type": "canonical", "source_variant_id": None}],
    )
    write_registry(root, snapshot)
    source = tmp_path / "challenges.json"
    source.write_text(json.dumps([{"challengeId": "CH000001", "challengeText": "Never capture.",
                                   "reviewStatus": "included", "isValidated": True,
                                   "needsOversight": False}]), encoding="utf-8")
    return root, source


def test_registry_review_creates_human_annotation_and_link(tmp_path):
    root, source = _registry(tmp_path)
    items = collected_review_items(load_registry(root), source)
    assert len(filter_review_items(items, mode="unreviewed")) == 1
    answers = iter(["", "1", "CHALLENGE(FORBID(CAPTURE(T)))", "checked", "y"])
    report = run_registry_review(root, source, "Reviewer", items=items,
                                 input_func=lambda _prompt: next(answers), output=lambda _line: None)
    saved = load_registry(root)
    assert report["completed"] == 1
    assert len(saved.annotations) == len(saved.examples) == 1
    assert saved.annotations[0]["human_reviewed"] is True
    assert saved.annotations[0]["reviewer"] == "Reviewer"


def test_registry_review_revises_existing_annotation_to_rejection(tmp_path):
    root, source = _registry(tmp_path)
    first_answers = iter(["", "1", "CHALLENGE(FORBID(CAPTURE(T)))", "", "y"])
    run_registry_review(root, source, "First", input_func=lambda _prompt: next(first_answers),
                        output=lambda _line: None)
    items = collected_review_items(load_registry(root), source)
    answers = iter(["", "", "2", "Requires unsupported history", "corrected", "y"])
    run_registry_review(root, source, "Second", items=items,
                        input_func=lambda _prompt: next(answers), output=lambda _line: None)
    saved = load_registry(root)
    assert [row["annotation_state"] for row in saved.annotations] == ["superseded", "active"]
    assert saved.annotations[-1]["status"] == "unsupported"
    assert saved.annotations[-1]["supersedes_annotation_id"] == saved.annotations[0]["annotation_id"]
    assert len(saved.examples) == 2


def test_collected_review_excludes_pending_and_oversight_sources(tmp_path):
    root, source = _registry(tmp_path)
    rows = json.loads(source.read_text())
    rows[0].update(reviewStatus="pending", isValidated=False)
    source.write_text(json.dumps(rows), encoding="utf-8")
    assert collected_review_items(load_registry(root), source) == []
