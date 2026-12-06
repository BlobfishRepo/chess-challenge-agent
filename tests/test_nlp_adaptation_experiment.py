from pathlib import Path

import pytest

from scripts.nlp_adaptation_experiment import target_balanced_draws


def _row(example_id, target):
    return {"example_id": example_id, "text": example_id, "target": {
        "status": "translated", "grammar_version": "1.1.0",
        "rules": [target], "assumptions": [], "reason": ""}}


def test_target_balanced_sampling_is_reproducible_and_target_uniform():
    rows = {"a": [_row("many-1", "CHALLENGE(ACHIEVE(EQ(ACTOR(T),SELF)))"),
                  _row("many-2", "CHALLENGE(ACHIEVE(EQ(ACTOR(T),SELF)))"),
                  _row("one", "CHALLENGE(ACHIEVE(EQ(ACTOR(T),OPP)))")],
            "b": [_row("b", "CHALLENGE(ACHIEVE(EQ(ACTOR(T),SELF)))")]}
    first = target_balanced_draws(rows, {"a": 1.0, "b": 0.0}, 2000, 17)
    second = target_balanced_draws(rows, {"a": 1.0, "b": 0.0}, 2000, 17)
    assert [(d, r["example_id"]) for d, r in first] == [(d, r["example_id"]) for d, r in second]
    one_count = sum(row["example_id"] == "one" for _, row in first)
    assert 900 < one_count < 1100  # targets, not rows, are approximately uniform


def test_target_balanced_sampling_validates_mixture():
    with pytest.raises(ValueError, match="sum to one"):
        target_balanced_draws({"a": [_row("a", "CHALLENGE(ACHIEVE(EQ(ACTOR(T),SELF)))")]}, {"a": .8}, 1, 1)

