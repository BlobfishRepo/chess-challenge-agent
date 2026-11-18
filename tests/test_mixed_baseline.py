import json
from pathlib import Path

import pytest

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, text_hash
from chess_app.nlp.dataset import load_prepared
from chess_app.nlp.evaluation import evaluate_examples
from nlp_data.prepare_flan_baseline import suspicious


def test_suspicious_filters_malformed_and_lost_win_condition():
    row = {"paraphrase": "By the 2th move, you castle."}
    assert suspicious(row, {"template_id": "within_event"}) == "malformed text"
    row = {"paraphrase": "At the end of the game, every pawn is defended."}
    assert suspicious(row, {"template_id": "quantified_board"}) == "winning-event condition omitted"


def test_mixed_baseline_loader_verifies_split_hashes_and_leakage(tmp_path):
    repository = tmp_path / "repository"; repository.mkdir(); (repository / ".git").mkdir()
    output = repository / "baseline"; output.mkdir()
    grammars = ["CHALLENGE(FORBID(CAPTURE(T)))", "CHALLENGE(FORBID(CHECK(T)))", "CHALLENGE(FORBID(CASTLE(T)))"]
    manifest = {"artifact": "mixed_registry_paraphrase_baseline_v1", "pipeline_version": PIPELINE_VERSION,
                "grammar_version": GRAMMAR_VERSION, "registry_example_ids": [], "splits": {}}
    for index, name in enumerate(("train", "validation", "test")):
        text = f"Separate wording {index}"
        row = {"example_id": f"candidate{index}", "group_id": f"root{index}", "root_id": f"root{index}",
               "text": text, "text_sha256": text_hash(text), "provenance": "external_paraphrase",
               "source_category": "external_unverified_paraphrase", "review_status": "machine_checked",
               "human_reviewed": False, "parent_example_id": f"source{index}", "fixtures": [],
               "target": TranslationResult("translated", (grammars[index],)).to_dict()}
        rows = [row]; (output / f"{name}.json").write_text(json.dumps(rows), encoding="utf-8")
        manifest["splits"][name] = {"sha256": text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True))}
    (output / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    _, splits = load_prepared(output)
    assert all(len(rows) == 1 for rows in splits.values())
    (output / "test.json").write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Empty or invalid|hash mismatch"):
        load_prepared(output)


def test_evaluation_accepts_only_explicit_registry_legacy_fixture_exception():
    text = "Legacy registry wording"
    row = {"example_id": "legacy", "group_id": "root:legacy", "root_id": "legacy",
           "text": text, "text_sha256": text_hash(text), "provenance": "agent_annotation",
           "review_status": "machine_checked", "human_reviewed": False, "reviewer": None,
           "annotation_origin": "collected", "annotator": "Codex", "fixtures": [],
           "registry_legacy_compatibility": True,
           "target": TranslationResult("translated", ("CHALLENGE(FORBID(CAPTURE(T)))",)).to_dict()}

    class Exact:
        def translate(self, value):
            assert value == text
            return TranslationResult.from_dict(row["target"])

    report = evaluate_examples([row], Exact())
    assert report["metrics"]["canonical_match_rate"] == 1
    without_marker = {key: value for key, value in row.items() if key != "registry_legacy_compatibility"}
    with pytest.raises(ValueError, match="both violating and allowed fixtures"):
        evaluate_examples([without_marker], Exact())
