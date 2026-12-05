from chess_app.nlp.finalization import assign_splits
from nlp_data.finalize_expanded import reviewed_wording


def test_review_rejects_role_ambiguity_and_preserves_deadline():
    source = {"family": "actor", "grammar": "CAPTURED_TYPE"}
    assert reviewed_wording(source, 1, "There must be a knight capture by you.")[0] is None
    text = ("After each occurrence of you capture a bishop, allow no more than 6 subsequent plies "
            "for this condition to hold: you make a capture.")
    corrected, reason = reviewed_wording({"family": "deadline", "grammar": ""}, 1, text)
    assert reason is None
    assert corrected == text.replace("After each occurrence of", "Each time")


def test_split_connects_linked_families_before_allocating():
    grammar = "CHALLENGE(ACHIEVE(CAPTURE(T)))"
    rows = [{"example_id": str(i), "target": {"rules": [grammar]}} for i in range(10)]
    keys = {"0": {"family:a"}, "1": {"family:a", "family:b"}, "2": {"family:b"}}
    key_for = lambda row: keys.get(row["example_id"], set())
    first = assign_splits(rows, key_for, seed=2026, validation_fraction=.3)
    assert first == assign_splits(list(reversed(rows)), key_for, seed=2026, validation_fraction=.3)
    assert len({first[eid] for eid in keys}) == 1
