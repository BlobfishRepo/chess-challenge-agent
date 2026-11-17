import json

from nlp_data.main import main


def test_validate_command_reports_registry(capsys):
    assert main(["validate"]) == 0
    assert json.loads(capsys.readouterr().out)["valid"] is True


def test_translation_import_dry_run_reports_errors_without_writing(tmp_path, capsys):
    batch = tmp_path / "batch.json"
    batch.write_text(json.dumps([{"import_id": "bad", "challenge_id": "CH999999", "reason": "missing"}]),
                     encoding="utf-8")
    assert main(["import-translations", str(batch), "--batch-id", "test"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry_run" and report["invalid_count"] == 1


def test_release_preview_is_id_only_and_non_mutating(capsys):
    assert main(["create-release", "--seed", "2026"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["mode"] == "dry_run" and report["examples"] > 0
