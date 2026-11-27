from pathlib import Path
from types import SimpleNamespace

import pytest

from chess_app.grammar import parse_challenge, validate_challenge
from chess_app.grammar.validator import ValidationError
from chess_app.mcts import datasets


def test_core_resolves_by_name_and_id_without_losing_the_selected_paraphrase():
    root = Path(__file__).resolve().parents[1] / "data" / "registry"
    document = datasets.load_datasets(["Core", "DS000008"], root)
    assert [len(document["splits"][s]) for s in datasets.SPLITS] == [50, 10, 10]
    assert len(document["datasets"]) == 1
    fifth_move = next(row for row in document["splits"]["train"] if row["name"] == "CH001032")
    assert fifth_move["sources"][0]["example_id"] == "EX000638"
    assert len(datasets.split_specs(document, "validation")) == 11
    assert not datasets.split_specs(document, "test")[-1].rules


@pytest.mark.parametrize("split", ["train", "validation"])
@pytest.mark.parametrize("same_grammar", [True, False])
def test_deduplicate_and_guard_cross_release_splits(monkeypatch, split, same_grammar):
    releases = [{"dataset_id": key} for key in ("one", "two")]
    monkeypatch.setattr(datasets, "load_registry", lambda _: SimpleNamespace(datasets=releases))

    def resolve(_, key):
        first = key == "one"
        grammar = "CHALLENGE(ACHIEVE(CAPTURE(T)))" if first or same_grammar else "CHALLENGE(ACHIEVE(CHECK(T)))"
        return {"name": key, "registry_manifest_hash": key}, {
            "train" if first else split: [{
                "challenge_id": "CH000001" if first or not same_grammar else "CH000002",
                "root_id": "CH000001" if first or not same_grammar else "CH000002",
                "example_id": key, "annotation_id": key, "text_variant_id": key,
                "target": {"status": "translated", "rules": [grammar]},
            }]}

    monkeypatch.setattr(datasets, "resolve_dataset_release", resolve)
    if split != "train":
        with pytest.raises(ValueError, match="Cross-split overlap"):
            datasets.load_datasets(["one", "two"])
    elif same_grammar:
        rows = datasets.load_datasets(["one", "two"])["splits"]["train"]
        assert len(rows) == 1
        assert [row["example_id"] for row in rows[0]["sources"]] == ["one", "two"]
    else:
        with pytest.raises(ValueError, match="multiple distinct grammars"):
            datasets.load_datasets(["one", "two"])


def test_each_block_rejects_unnested_condition_before_runtime():
    with pytest.raises(ValidationError, match="nested ACHIEVE"):
        validate_challenge(parse_challenge("CHALLENGE(EACH_BLOCK(2,CAPTURE(T)))"))
    validate_challenge(parse_challenge("CHALLENGE(EACH_BLOCK(2,ACHIEVE(CAPTURE(T))))"))
