"""Catalog discovery and menu-level NLP data management checks."""

import json
from pathlib import Path

from chess_app.nlp.export_examples import export_examples
from chess_app.nlp.paths import discover_datasets, inventory
from nlp_data.main import NLPDataManager, format_main_menu, select_preparation_rows


def test_catalog_inventory_classifies_authoritative_and_derived_data():
    report = inventory()
    assert any(item["path"] == "data/challenges.json" and item["authority"] == "canonical_challenge_source"
               for item in report["sources"])
    assert any(item["path"] == "annotations/realistic-v2/labels.json" and item["records"] == 159
               for item in report["annotations"])
    entries = {entry.path: entry for entry in discover_datasets()}
    assert entries["artifacts/nlp/.archive/synthetic-demo-v4"].classification == "synthetic_generated"
    assert entries["artifacts/nlp/.archive/realistic-dataset-v2"].classification == "prepared_dataset"
    assert entries["artifacts/nlp/.archive/realistic-intent-v1"].lifecycle.startswith("historical")


def test_main_menu_matches_single_script_workflow_and_can_exit():
    menu = format_main_menu()
    assert "Review and annotate" in menu and "Generate or preview" in menu
    output = []
    commands = iter(["10"])
    manager = NLPDataManager(input_func=lambda _="": next(commands), output_func=output.append)
    assert manager.run() == 0
    assert output[-1] == "Exiting."


def test_invalid_menu_choice_returns_to_menu():
    commands = iter(["x", "10"]); output = []
    manager = NLPDataManager(input_func=lambda _="": next(commands), output_func=output.append)
    assert manager.run() == 0
    assert any("1 to 10" in line for line in output)


def test_generic_coverage_reports_rule_families_and_operators():
    rows = json.loads((__import__("pathlib").Path("artifacts/nlp/.archive/synthetic-demo-v4/examples.json")).read_text(encoding="utf-8"))
    report = NLPDataManager._coverage(rows[:10])
    assert report["translated"] == 10
    assert report["rule_family_distribution"]
    assert report["operator_distribution"]


def test_manager_validates_historical_wording_protocol():
    from pathlib import Path
    commands = iter(["1"]); output = []
    manager = NLPDataManager(input_func=lambda _="": next(commands), output_func=output.append)
    manager._choose_dataset = lambda: Path("artifacts/nlp/.archive/realistic-dataset-v2")
    manager.validate_or_inspect()
    report = json.loads(output[-1])
    assert report["manifest"]["protocol"] == "known_meaning_wording_v1"
    assert report["counts"] == {"train": 280, "validation": 34, "test": 37}


def test_preparation_can_select_any_record_with_attached_grammar():
    def translated(grammar):
        return {"status": "translated", "grammar_version": "1.1.0", "rules": [grammar],
                "assumptions": [], "reason": ""}
    rows = [
        {"human_reviewed": True, "target": translated("CHALLENGE(FORBID(CAPTURE(T)))")},
        {"human_reviewed": False, "target": translated("CHALLENGE(ACHIEVE(CHECK(T)))")},
        {"human_reviewed": False, "target": {"status": "unsupported", "grammar_version": "1.1.0",
                                               "rules": [], "assumptions": [], "reason": "unsupported"}},
        {"human_reviewed": True, "evaluation_holdout": True,
         "target": translated("CHALLENGE(FORBID(CHECK(T)))")},
    ]
    selected, holdouts = select_preparation_rows(rows, "any-grammar")
    assert selected == rows[:2]
    assert holdouts == [rows[3]]
    assert select_preparation_rows(rows, "human-translated")[0] == [rows[0]]


def test_any_grammar_selection_excludes_unresolved_assumptions():
    target = {"status": "translated", "grammar_version": "1.1.0",
              "rules": ["CHALLENGE(FORBID(CAPTURE(T)))"],
              "assumptions": ["Only SELF moves count"], "reason": ""}
    selected, _ = select_preparation_rows([{"human_reviewed": False, "target": target}], "any-grammar")
    assert selected == []


def test_export_writes_csv_jsonl_and_manifest_without_overwrite(tmp_path):
    output = tmp_path / "export"
    manifest = export_examples(Path("annotations/realistic-v2/labels.json"), output)
    assert manifest["count"] > 0
    assert {path.name for path in output.iterdir()} == {"examples.csv", "examples.jsonl", "manifest.json"}
    lines = (output / "examples.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == manifest["count"]
    first = json.loads(lines[0])
    assert first["example_id"] and first["challenge_text"] and first["grammar"].startswith("CHALLENGE(")
    try:
        export_examples(Path("annotations/realistic-v2/labels.json"), output)
    except ValueError as error:
        assert "already exists" in str(error)
    else:
        raise AssertionError("Export should refuse overwrite")
