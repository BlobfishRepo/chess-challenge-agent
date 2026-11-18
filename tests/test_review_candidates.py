from copy import deepcopy

import pytest

from chess_app.nlp.deterministic import export_paraphrases, generate
from nlp_data.review_candidates import prepare, risk_flags
from tests.test_registry import _snapshot


def test_candidate_review_preserves_four_and_leaves_decisions_blank():
    snapshot = _snapshot(); batch = generate(snapshot, count=1)
    export = export_paraphrases(batch, 3); source = batch["examples"][0]
    record = {"example_id": source["example_id"], "grammar": source["grammar"],
              "grammar_sha256": source["grammar_sha256"], "source_text": source["text"],
              "source": source["source"], "template_id": source["template_id"],
              "scope": source["scope"], "generation_method": source["generation_method"],
              "paraphrases": ["First distinct draft wording.", "Second substantially different draft.",
                              "Third proposal for semantic inspection.", "Fourth candidate awaits close review."]}
    response = {"schema": "paraphrase-candidates-v1", "source_batch_id": export["batch_id"],
                "paraphrases_per_example": 4, "examples": [record]}
    new_export, converted, drafts, records, report = prepare(response, batch, export, snapshot)
    assert report["candidate_count"] == 4 and len(records) == 4
    assert new_export["batch_id"] != export["batch_id"] and converted["batch_id"] == new_export["batch_id"]
    assert all(row["review_decision"] == "" for row in records)
    assert all(row["review_status"] == "needs_review" for row in drafts["examples"])
    altered = deepcopy(response); altered["examples"][0]["grammar"] = "CHALLENGE()"
    with pytest.raises(ValueError, match="mismatched grammar"):
        prepare(altered, batch, export, snapshot)


def test_risks_flag_missing_group_and_deadline():
    group = {"template_id": "move_group", "scope": "BOTH", "parameters": {"value": "MAJOR"},
             "text": "No major piece may move."}
    assert any("piece group" in flag for flag in risk_flags(group, "The rules prohibit move for either player."))
    window = {"template_id": "within_event", "scope": "BOTH", "parameters": {"value": ["CAPTURE", 2]},
              "text": "Within the first 2 moves by either player combined, either player makes a capture."}
    assert any("exclusive deadline" in flag for flag in risk_flags(window, "A capture happens before the first 2 moves have elapsed."))


def test_cli_dispatches_to_deterministic_importer(tmp_path, monkeypatch, capsys):
    import json
    import nlp_data.main as cli
    from chess_app.registry.storage import write_registry
    snapshot = _snapshot(); registry = tmp_path / "registry"; write_registry(registry, snapshot)
    monkeypatch.setattr(cli, "REGISTRY_ROOT", registry)
    batch = generate(snapshot, count=1); export = export_paraphrases(batch)
    source = batch["examples"][0]
    response = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"], "examples": [{
        "example_id": source["example_id"], "grammar_sha256": source["grammar_sha256"],
        "paraphrases": ["A distinct proposed alternative for manual semantic review."]}]}
    for name, value in (("sources.json", batch), ("export.json", export), ("response.json", response)):
        (tmp_path / name).write_text(json.dumps(value), encoding="utf-8")
    assert cli.main(["import-deterministic-paraphrases", str(tmp_path / "sources.json"),
                     str(tmp_path / "export.json"), str(tmp_path / "response.json")]) == 0
    assert json.loads(capsys.readouterr().out)["report"]["accepted"] == 1
