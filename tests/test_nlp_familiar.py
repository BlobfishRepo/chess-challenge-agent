"""The familiar-rule pilot has an explicitly different evaluation boundary."""

import pytest

import json

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, meaning_key, normalize_text, text_hash, TranslationResult
from chess_app.nlp.catalogue import catalogue_results, write_catalogue
from chess_app.nlp.dataset import validate_example
from chess_app.nlp.familiar import familiar_rows
from chess_app.nlp.io import read_json, write_json


def test_familiar_wording_is_disjoint_and_covers_the_same_starter_reference_meanings():
    training, validation = familiar_rows()
    train_texts = {normalize_text(row["text"]) for row in training}
    assert not train_texts & {normalize_text(row["text"]) for row in validation}
    assert {row["group_id"] for row in training} == {row["group_id"] for row in validation}
    train_meanings = {meaning_key(TranslationResult.from_dict(row["target"])) for row in training}
    for row in validation:
        validate_example(row)
        assert row["provenance"] == "developer_seed"
        assert row["review_status"] == "reference"
        assert meaning_key(TranslationResult.from_dict(row["target"])) in train_meanings


def test_known_rule_catalogue_keeps_rejection_classes_and_validates_targets():
    targets = [TranslationResult("translated", ("CHALLENGE(FORBID(CAPTURE(T)))",)).to_dict(),
               TranslationResult("ambiguous", reason="Missing context").to_dict(),
               TranslationResult("unsupported", reason="Requires history").to_dict()]
    data = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION, "targets": targets}
    assert len(catalogue_results(data)) == 3
    with pytest.raises(ValueError, match="rejection"):
        catalogue_results({**data, "targets": targets[:1]})
    with pytest.raises(ValueError, match="Duplicate"):
        catalogue_results({**data, "targets": targets + targets[:1]})
    with pytest.raises(ValueError, match="Incompatible"):
        catalogue_results({**data, "grammar_version": "2"})


def test_catalogue_cannot_add_validation_targets_to_checkpoint_training_scope(tmp_path):
    training, validation = familiar_rows()
    training_hash = text_hash(json.dumps(training, sort_keys=True, ensure_ascii=False))
    write_json(tmp_path / "nlp_configuration.json", {"checkpoint_epoch": 10, "split_hashes": {"train": training_hash}})
    write_catalogue(tmp_path, training)
    data = read_json(tmp_path / "known_rules.json")
    assert len(catalogue_results(data)) == 21
    with pytest.raises(ValueError, match="training data"):
        write_catalogue(tmp_path, training + validation)
    assert read_json(tmp_path / "known_rules.json") == data
