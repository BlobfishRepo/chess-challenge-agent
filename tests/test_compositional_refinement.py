import random

import chess

from chess_app.grammar import (EvaluationContext, challenge_text, evaluate_expression, parse_challenge,
                               validate_challenge)
from chess_app.nlp.compositional import structure
from chess_app.nlp.compositional_builders import FAMILIES, generate
from scripts.refine_compositional import export_targets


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
