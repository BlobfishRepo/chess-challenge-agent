import pytest

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.compositional import combine, patterns, sample_candidates, select, structure
from chess_app.nlp.synthetic import Condition, _depth
from chess_app.grammar import Symbol
from scripts.preview_compositional import split_preview


def test_seeded_compositions_are_bounded_and_round_trip():
    first = list(sample_candidates(9, 20))
    assert first == list(sample_candidates(9, 20))
    for category, (ast, wording, _) in first:
        assert validate_challenge(parse_challenge(challenge_text(ast))) == ast
        assert _depth(ast) <= 12
        if category == "history":
            assert "DEFINED(PREVIOUS_TURN" in challenge_text(ast)
            assert "previous destination" in wording
        if category == "compound":
            assert len(ast.rules) == 2
            assert "your opponent" in wording


def test_abstraction_preserves_scope_and_piece_roles():
    source = "CHALLENGE(FORBID(EXISTS(m,MANS(SELF,QUEEN),ATTACKED(m))))"
    first = parse_challenge(source)
    renamed = parse_challenge(source.replace("(m,", "(q,").replace("(m)", "(q)"))
    assert structure(first) == structure(renamed)
    assert patterns(first) == patterns(renamed)
    assert structure(first) != structure(parse_challenge(source.replace("SELF", "OPP")))
    moving = parse_challenge("CHALLENGE(FORBID(EQ(TYPE(MAN(T)),PAWN)))")
    captured = parse_challenge("CHALLENGE(FORBID(EQ(CAPTURED_TYPE(T),PAWN)))")
    assert structure(moving) != structure(captured)


def test_selection_prefers_new_structure_and_rejects_duplicate_conditions():
    original = {"shape": ("known",), "patterns": {("new",)}}
    novel = {"shape": ("novel",), "patterns": set()}
    assert select({"x": [original, novel]}, {("known",)}, set(), {"x": 1}) == [novel]
    condition = Condition(Symbol("T"), "event", "fixture")
    with pytest.raises(ValueError, match="Duplicate"):
        combine("AND", condition, condition)


def test_compositional_holdout_is_structurally_disjoint():
    rows = [{"id": str(i), "abstract_structure": str(i // 3), "operators": ["FORBID", "EQ"]}
            for i in range(30)]
    split = split_preview(rows)
    shapes = lambda ids: {rows[int(i)]["abstract_structure"] for i in ids}
    assert split["compositional_validation"]
    assert shapes(split["train"]).isdisjoint(shapes(split["compositional_validation"]))
    assert shapes(split["familiar_validation"]) <= shapes(split["train"])
    assert sorted(i for ids in split.values() for i in ids) == sorted(row["id"] for row in rows)


def test_selected_contrast_pair_stays_in_one_split():
    pair = [{"id": str(i), "shape": (op,), "patterns": set(), "contrast_key": "pair",
             "contrast_variant": op, "operators": ["EQ"], "abstract_structure": op}
            for i, op in enumerate(("AND", "OR"))]
    selected = select({"category": pair}, set(), set(), {"category": 2})
    assert selected[0]["contrast_family"] == selected[1]["contrast_family"]
    selected.append({"id": "other", "abstract_structure": "unrelated", "operators": ["EQ"]})
    split = split_preview(selected)
    assert any({"0", "1"} <= set(ids) for ids in split.values())
