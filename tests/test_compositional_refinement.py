import random

import chess

from chess_app.grammar import (EvaluationContext, challenge_text, evaluate_expression, parse_challenge,
                               validate_challenge)
from chess_app.nlp.compositional import structure
from chess_app.nlp.compositional_builders import FAMILIES, generate
from scripts.refine_compositional import export_targets
from chess_app.nlp.semantic_compatibility import semantic_compatibility
from chess_app.nlp.target_realization import batch_targets, import_target_wordings


def shape(expression):
    return structure(parse_challenge(f"CHALLENGE(FORBID({expression}))"))


def test_constants_are_typed_and_repeated_constants_remain_linked():
    assert shape("EQ(FILE(TO(T)),D)") == shape("EQ(FILE(TO(T)),E)")
    assert shape("EQ(RANK(TO(T)),4)") != shape("EQ(FILE(TO(T)),D)")
    assert shape("AND(EQ(FILE(FROM(T)),D),EQ(FILE(TO(T)),D))") != shape(
        "AND(EQ(FILE(FROM(T)),D),EQ(FILE(TO(T)),E))")
    assert shape("EQ(COLOR(TO(T)),LIGHT)") == shape("EQ(COLOR(TO(T)),DARK)")
    assert shape("EQ(ACTOR(T),SELF)") != shape("EQ(ACTOR(T),OPP)")


def test_order_sensitive_guards_and_order_preserving_flattening():
    guard = "DEFINED(PREVIOUS_TURN(T,SELF))"
    check = "CHECK(PREVIOUS_TURN(T,SELF))"
    assert shape(f"AND({guard},{check})") != shape(f"AND({check},{guard})")
    assert shape(f"AND({guard},AND({check},CAPTURE(T)))") == shape(f"AND({guard},{check},CAPTURE(T))")


def test_every_generation_family_round_trips_and_advanced_rules_are_built():
    rng = random.Random(214)
    kinds = set()
    for families in FAMILIES.values():
        for family in families:
            for _ in range(5):
                ast, wording, natural = generate(rng, family)
                assert validate_challenge(parse_challenge(challenge_text(ast))) == ast
                assert wording
                if family != "special_events":
                    assert natural is None
                kinds.update(rule.kind for rule in ast.rules)
    assert {"AT_END", "BEFORE", "SEQUENCE", "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"} <= kinds


def test_target_export_does_not_promote_controlled_descriptions_to_training():
    row = {"id": "test", "grammar": "CHALLENGE()", "controlled_description": "A semantic description.",
           "semantic_tree": {"rules": []}}
    result = export_targets([row])["targets"]
    assert len(result) == 1
    assert result[0]["wording_role"] == "controlled_description"
    assert result[0]["training_eligible"] is False
    assert result[0]["requested_natural_wordings"] == 3


def test_mandatory_opponent_checkmate_is_rejected_but_forbidden_is_not():
    impossible = parse_challenge(
        "CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),OPP),CHECKMATE(T))))")
    restriction = parse_challenge(
        "CHALLENGE(FORBID(AND(EQ(ACTOR(T),OPP),CHECKMATE(T))))")
    assert semantic_compatibility(impossible)["status"] == "rejected"
    assert semantic_compatibility(restriction)["status"] == "pass"


def test_terminal_event_ordering_and_compound_contradiction_are_rejected():
    ordered = parse_challenge(
        "CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),CHECKMATE(T)),AND(EQ(ACTOR(T),SELF),CHECK(T))))")
    contradiction = parse_challenge(
        "CHALLENGE(FORBID(CHECK(T)),ACHIEVE(CHECK(T)))")
    assert {f["code"] for f in semantic_compatibility(ordered)["findings"]} >= {
        "required_event_after_checkmate"}
    assert semantic_compatibility(contradiction)["status"] == "rejected"


def test_target_batches_keep_contrasts_together_and_import_checks_integrity():
    rows = [{"id": f"t{i}", "grammar": "CHALLENGE()", "controlled_description": "description",
             "semantic_tree": {"rules": []}, "category": "fundamental", "family": "test",
             "complexity": {}, "contrast_family": "pair" if i < 2 else None,
             "provisional_split": "train"} for i in range(3)]
    exported = export_targets(rows)
    batches = batch_targets(exported, 2)
    assert [len(batch["targets"]) for batch in batches] == [2, 1]
    source = exported["targets"][0]
    response = {"schema": "target-realization-response-v1", "batch_id": "batch", "targets": [{
        "target_id": source["target_id"], "grammar_sha256": source["grammar_sha256"],
        "wordings": ["A precise future natural wording.", "A precise future natural wording."]}]}
    result = import_target_wordings(exported, response)
    assert len(result["accepted"]) == 1
    assert result["accepted"][0]["training_eligible"] is False
    assert result["rejected"][0]["reason"] == "duplicate_wording"


def test_capture_history_counts_the_current_legal_capture():
    ast = validate_challenge(parse_challenge(
        "CHALLENGE(ACHIEVE(EQ(COUNT_EVENTS(AND(EQ(ACTOR(T),SELF),CAPTURE(T),"
        "EQ(CAPTURED_TYPE(T),PAWN))),1)))"))
    board = chess.Board("4k3/8/8/3p4/4P3/8/8/4K3 w - - 0 1")
    take = chess.Move.from_uci("e4d5")
    quiet = chess.Move.from_uci("e4e5")
    assert board.is_capture(take) and board.piece_type_at(take.to_square) == chess.PAWN
    assert not board.is_capture(quiet)
    predicate = ast.rules[0].expression
    assert evaluate_expression(predicate, EvaluationContext(board, take, chess.WHITE))
    assert not evaluate_expression(predicate, EvaluationContext(board, quiet, chess.WHITE))
