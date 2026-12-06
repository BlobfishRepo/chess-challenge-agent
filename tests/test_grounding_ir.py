import pytest

from chess_app.grammar.parser import parse_challenge
from chess_app.grammar.reward_machine import compile_reward_machines
from chess_app.grammar.validator import validate_challenge
from chess_app.nlp.grounding_ir import compile_ir, encode, extract, oracle, serialize
from chess_app.nlp.model import Seq2SeqTranslator, parse_target_output


@pytest.mark.parametrize("grammar", [
    "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T),EQ(TYPE(MAN(T)),PAWN))))",
    "CHALLENGE(BEFORE(CAPTURE(T),CHECK(T)),WITHIN(4,CHECK(T)))",
    "CHALLENGE(AT_END(EXISTS(X,MANS(SELF,KNIGHT),ATTACKED(X))))",
    "CHALLENGE(ACHIEVE(AND(DEFINED(PREVIOUS_TURN(T,SELF)),NOT(CHECK(T)))))",
])
def test_typed_round_trip(grammar):
    expected = validate_challenge(parse_challenge(grammar))
    for grouped in (False, True):
        ir = encode(grammar, grouped=grouped)
        actual = validate_challenge(parse_challenge(compile_ir(ir)))
        assert actual == expected
        compile_reward_machines(actual)


@pytest.mark.parametrize("predicate", ["MOVER()", "EVENT(T)", "ACTING(PAWN)",
                                       "MOVE(EVENT(CHECK))", "MOVE(CHECK(T),CAPTURE(T))"])
def test_invalid_intermediate_representation(predicate):
    with pytest.raises(ValueError):
        compile_ir(f"CHALLENGE(FORBID({predicate}))")


def test_extractor_preserves_roles_and_abstains():
    tags, unresolved = extract("You cannot capture a knight with a pawn.")
    assert set(tags[2]) == {"ACTING=SELF", "CAPTURED=KNIGHT", "MOVER=PAWN"}
    assert not unresolved
    assert "MOVER" in extract("A pawn and a rook are nearby.")[1]


def test_associated_annotations_keep_distinct_clauses():
    grammar = "CHALLENGE(BEFORE(CAPTURE(T),CAPTURE(T)))"
    assert serialize(oracle(grammar)).count("Event=CAPTURE") == 1
    assert serialize(oracle(grammar, associated=True)).count("Event=CAPTURE@") == 2


def test_model_output_compiles_against_authoritative_reference():
    grammar = "CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))"
    raw = "TRANSLATED " + encode(grammar)
    assert parse_target_output(raw, "conservative-ir") == parse_target_output("TRANSLATED " + grammar)
    with pytest.raises(ValueError):
        parse_target_output(raw)
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.target_representation = "conservative-ir"
    assert translator._inspect_output(raw, False, False)["translation"] is None
    assert translator._inspect_output(raw, True, False)["translation"]["rules"] == [grammar]
    assert translator._inspect_output(raw[:-1], True, False)["validation_error"]
    with pytest.raises(ValueError, match="unconstrained"):
        translator._constraint()


def test_ir_preserves_rejection_status():
    raw = "AMBIGUOUS unclear actor"
    assert parse_target_output(raw, "conservative-ir") == parse_target_output(raw)
