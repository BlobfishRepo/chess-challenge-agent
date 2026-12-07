import pytest

from chess_app.grammar import FunctionCall, parse_challenge
from chess_app.nlp.compositional_contrasts import distinguishing_evidence, specifications
from chess_app.nlp.compositional_quality import expression, quality_flags, render
from chess_app.nlp.target_realization import batch_targets
from scripts.contrastive_synthesis import assign_components
from scripts.refine_compositional import cases, verify


def test_explicit_contrasts_have_shared_evidence():
    expected = {"moving_vs_captured", "piece_role_reversal", "temporal_order", "temporal_obligation",
                "polarity", "connective", "quantification", "ownership", "historical_actor",
                "historical_reference", "counting_comparison", "turn_scope"}
    witnessed = set()
    for factor, members in specifications():
        if factor in witnessed:
            continue
        try:
            for member in members:
                assert verify(member)
            evidence = distinguishing_evidence(members, cases)
        except ValueError:
            continue
        if evidence:
            witnessed.add(factor)
            assert render(members[0]) != render(members[1])
            assert all(len(set(witness["completed"])) == 2 for witness in evidence)
    assert witnessed == expected


def test_renderer_exposes_bound_and_flags_fixed_piece_type():
    grammar = ("CHALLENGE(ACHIEVE(EXISTS(m,MANS(SELF,KNIGHT),"
               "AND(LTE(DISTANCE(SQUARE(m),TO(T)),2),EQ(TYPE(MAN(T)),TYPE(m))))))")
    ast = parse_challenge(grammar)
    assert "is at most 2" in render(ast)
    assert "exceeds 3" in render(parse_challenge(grammar.replace("LTE", "GT").replace(",2)", ",3)")))
    assert quality_flags(ast) == ["fixed_bound_piece_type"]
    with pytest.raises(ValueError, match="UNKNOWN"):
        expression(FunctionCall("UNKNOWN", ()))


def test_overlapping_families_share_one_batch_even_above_nominal_size():
    rows = {key: {"target_id": key, "grammar_sha256": key} for key in "abc"}
    assign_components(rows, [{"id": "one", "factor": "actor", "members": ["a", "b"]},
                             {"id": "two", "factor": "ownership", "members": ["b", "c"]}])
    assert len(rows["b"]["contrast_memberships"]) == 2
    assert len(batch_targets({"targets": list(rows.values())}, 2)[0]["targets"]) == 3
