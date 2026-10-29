"""Interactive annotation workflow and data-integrity tests."""

from copy import deepcopy
import json

import pytest

from chess_app.nlp.annotation_cli import (atomic_save, filter_annotations, load_annotations,
                                          _external_edit, format_advanced_menu, format_annotation_menu,
                                          reviewed_record, run_session, validate_draft)
from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.dataset import validate_example


def _machine_row(status="unsupported"):
    row = deepcopy(next(item for item in seed_examples() if item["target"]["status"] == status))
    row.update(example_id="CH000001", provenance="agent_annotation", review_status="machine_checked",
               human_reviewed=False, reviewer=None, annotator="Codex", annotation_origin="collected",
               source_challenge_id="CH000001", source_video_id="video", source_text_sha256=row["text_sha256"])
    return row


def _write(path, rows):
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def test_loading_filtering_and_metadata_preservation(tmp_path):
    translated = _machine_row("translated")
    unsupported = _machine_row(); unsupported["example_id"] = "CH000002"
    path = tmp_path / "labels.json"; _write(path, [translated, unsupported])
    rows = load_annotations(path)
    assert filter_annotations(rows, reviewed=False, unsupported=True) == [1]
    assert filter_annotations(rows, challenge_id="001", has_translation=True) == [0]
    result = validate_draft("unsupported", "", [], "Not expressible")
    reviewed = reviewed_record(rows[1], result, "alice", "checked manually")
    for key in ("example_id", "text", "text_sha256", "source_challenge_id", "source_video_id", "source_text_sha256"):
        assert reviewed[key] == rows[1][key]
    assert reviewed["human_reviewed"] and reviewed["review_status"] == "approved"
    assert reviewed["provenance"] == "human_annotation" and reviewed["reviewer"] == "alice"
    assert reviewed["annotation_history"][0]["target"] == rows[1]["target"]


def test_validation_reports_errors_without_changing_draft():
    with pytest.raises(ValueError):
        validate_draft("translated", "FORBID(CAPTURE(T))", [], "")
    result = validate_draft("translated", "CHALLENGE(FORBID(CAPTURE(T)))", [], "")
    assert result.grammar == "CHALLENGE(FORBID(CAPTURE(T)))"


def test_atomic_save_creates_recoverable_backup(tmp_path):
    path = tmp_path / "labels.json"; original = [_machine_row()]; _write(path, original)
    changed = deepcopy(original); changed[0]["label_notes"] = "new"
    backup = atomic_save(path, changed)
    assert json.loads(backup.read_text(encoding="utf-8")) == original
    assert json.loads(path.read_text(encoding="utf-8")) == changed
    assert not list(tmp_path.glob("*.tmp"))


def test_session_validation_failure_retains_draft_then_saves_and_resumes(tmp_path):
    path = tmp_path / "labels.json"; session = tmp_path / "session.json"; _write(path, [_machine_row()])
    commands = iter(["1", "1", "FORBID(CAPTURE(T))", ":save", "5", "2",
                     "1", "1", "CHALLENGE(FORBID(CAPTURE(T)))", ":save", "2", "y", "0"])
    output = []
    run_session(path, "alice", [0], session_path=session,
                input_fn=lambda _="": next(commands), output=output.append)
    saved = load_annotations(path)[0]
    assert saved["human_reviewed"] is True and saved["target"]["status"] == "translated"
    assert any("Draft retained" in line for line in output)
    assert json.loads(session.read_text(encoding="utf-8"))["current_id"] == "CH000001"


def test_annotation_menu_uses_numbered_actions_and_explicit_text_save():
    menu = format_annotation_menu()
    assert "1. Edit this annotation" in menu
    assert "2. Save as human-reviewed and go next" in menu
    assert "5. More options" in menu
    assert "Edit grammar in VS Code" in format_advanced_menu()


def test_external_editor_autodetects_vs_code_and_waits(monkeypatch):
    calls = []
    monkeypatch.delenv("VISUAL", raising=False); monkeypatch.delenv("EDITOR", raising=False)
    monkeypatch.setattr("chess_app.nlp.annotation_cli.shutil.which",
                        lambda name: "C:/VSCode/code.exe" if name == "code" else None)
    monkeypatch.setattr("chess_app.nlp.annotation_cli.subprocess.run",
                        lambda argv, check: calls.append((argv, check)))
    assert _external_edit("CHALLENGE()") == "CHALLENGE()"
    assert calls[0][0][0] == "C:/VSCode/code.exe" and "--wait" in calls[0][0]


def test_bad_text_hash_is_rejected(tmp_path):
    row = _machine_row(); row["text_sha256"] = text_hash("different")
    path = tmp_path / "labels.json"; _write(path, [row])
    with pytest.raises(ValueError, match="hash"):
        load_annotations(path)


def test_human_authored_draft_remains_explicitly_unreviewed():
    row = _machine_row("translated")
    row.update(provenance="human_annotation", review_status="needs_review",
               human_reviewed=False, reviewer=None)
    validate_example(row)
    row["human_reviewed"] = True
    with pytest.raises(ValueError, match="explicitly unreviewed"):
        validate_example(row)


def test_agent_draft_with_grammar_can_remain_unreviewed_without_fixtures():
    row = _machine_row("translated")
    row.update(review_status="needs_review", human_reviewed=False, fixtures=[])
    validate_example(row)
