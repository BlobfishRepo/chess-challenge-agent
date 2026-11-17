import json
from pathlib import Path

import chess

from chess_app.core import ChessGame, TerminationReason
from chess_app.grammar import EvaluationContext, evaluate_expression, parse_challenge, validate_challenge


PAYLOAD = Path(__file__).parents[1] / "data" / "registry" / "imports" / "grammar-batch-126-224-proposed.json"
DERIVED = Path(__file__).parents[1] / "data" / "registry" / "imports" / "grammar-batch-126-224-derived-proposed.json"


def _grammars():
    return {row["challenge_id"]: row["grammar"] for row in json.loads(PAYLOAD.read_text(encoding="utf-8"))
            if "grammar" in row}


def _derived_grammars():
    return {row["root_challenge_id"]: row["grammar"]
            for row in json.loads(DERIVED.read_text(encoding="utf-8"))}


def _condition(challenge_id, fen, move, *, player_turn=1, rule=0):
    expression = parse_challenge(_grammars()[challenge_id]).rules[rule].expression
    context = EvaluationContext(chess.Board(fen), chess.Move.from_uci(move), chess.WHITE,
                                player_turn_index=player_turn)
    return bool(evaluate_expression(expression, context))


def _play(game, *moves):
    for move in moves:
        outcome = game.submit_move(move)
        assert outcome.committed


def test_all_proposed_translations_parse_and_type_check():
    for grammar in _grammars().values():
        validate_challenge(parse_challenge(grammar))
    for row in json.loads(DERIVED.read_text(encoding="utf-8")):
        validate_challenge(parse_challenge(row["grammar"]))


def test_turn_local_candidate_boundaries():
    cases = [
        ("CH000129", "4k3/8/5n2/8/4N3/8/8/4K3 w - - 0 1", "e4f6", True),
        ("CH000129", "4k3/8/5b2/8/4N3/8/8/4K3 w - - 0 1", "e4f6", False),
        ("CH000134", "4k3/8/8/8/3q4/8/3R4/4K3 w - - 0 1", "d2d4", True),
        ("CH000165", "4k3/8/5b2/8/4N3/8/8/4K3 w - - 0 1", "e4f6", True),
        ("CH000165", "4k3/8/5n2/8/4N3/8/8/4K3 w - - 0 1", "e4f6", False),
        ("CH000185", "4k3/8/8/8/r7/8/8/R3K3 w - - 0 1", "a1a4", False),
        ("CH000185", "4k3/8/8/8/8/r7/8/R3K3 w - - 0 1", "a1a3", True),
        ("CH000192", chess.STARTING_FEN, "d2d4", False),
        ("CH000192", chess.STARTING_FEN, "e2e4", True),
        ("CH000195", chess.STARTING_FEN, "g1f3", True),
        ("CH000195", chess.STARTING_FEN, "e2e3", False),
        ("CH000197", "4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "a1a2", True),
        ("CH000197", "4k3/8/8/8/8/8/8/1R2K3 w - - 0 1", "b1a1", False),
        ("CH000199", chess.STARTING_FEN, "b1a3", True),
        ("CH000199", chess.STARTING_FEN, "b1c3", False),
        ("CH000207", "4k3/8/8/8/r7/8/8/R3K3 w - - 0 1", "a1a4", True),
        ("CH000207", "4k3/8/8/8/8/8/r7/R3K3 w - - 0 1", "a1a2", False),
        ("CH000220", "4k3/8/8/8/8/8/r7/R3K3 w - - 0 1", "a1a2", True),
        ("CH000220", chess.STARTING_FEN, "e2e4", False),
    ]
    for challenge_id, fen, move, expected in cases:
        assert _condition(challenge_id, fen, move) is expected


def test_post_board_collection_candidates():
    assert _condition("CH000194", "4k3/8/8/3p4/8/4P3/8/4K3 w - - 0 1", "e3e4")
    assert not _condition("CH000194", "4k3/8/8/3p4/8/8/4P3/4K3 w - - 0 1", "e2e3")
    assert _condition("CH000200", "4k3/8/8/8/3N4/8/8/4K3 w - - 0 1", "e1e2")
    assert not _condition("CH000200", "4k3/8/8/8/3NB3/8/8/4K3 w - - 0 1", "e1e2")
    assert _condition("CH000217", "4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2")
    assert not _condition("CH000217", "4k3/8/8/8/8/8/P7/4K3 w - - 0 1", "e1e2")

    touching = ChessGame(_grammars()["CH000191"], chess.WHITE)
    _play(touching, "g1f3")
    isolated_pawn = ChessGame(_grammars()["CH000191"], chess.WHITE)
    assert isolated_pawn.submit_move("e2e4").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_decisive_victory_components():
    assert _condition("CH000187", "4k3/8/8/8/8/8/r7/R3K3 b - - 0 1", "a2a1")
    assert _condition("CH000187", "4k3/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2", rule=1)
    assert not _condition("CH000187", "4k2r/8/8/8/8/8/8/4K3 w - - 0 1", "e1e2", rule=1)


def test_empty_challenge_and_history_candidates():
    normal = ChessGame(_grammars()["CH000163"], chess.WHITE)
    assert normal.submit_move("e2e4").committed

    same_file = ChessGame(_grammars()["CH000208"], chess.WHITE)
    _play(same_file, "e2e4", "a7a6", "e1e2")
    other_file = ChessGame(_grammars()["CH000208"], chess.WHITE)
    _play(other_file, "e2e4", "a7a6")
    assert other_file.submit_move("g1f3").result.reason == TerminationReason.CHALLENGE_VIOLATION

    en_passant = ChessGame(_grammars()["CH000209"], chess.WHITE,
                           "4k3/3p4/8/4P3/8/8/8/4K3 b - - 0 1")
    _play(en_passant, "d7d5", "e5d6")
    wrong_target = ChessGame(_grammars()["CH000209"], chess.WHITE,
                             "7k/3p4/8/8/2p1R3/8/8/4K3 b - - 0 1")
    _play(wrong_target, "d7d6")
    assert wrong_target.submit_move("e4c4").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_when_and_persistent_history_candidates():
    king_required = ChessGame(_grammars()["CH000182"], chess.WHITE)
    _play(king_required, "e2e4", "e7e5")
    assert king_required.submit_move("g1f3").result.reason == TerminationReason.CHALLENGE_VIOLATION
    king_passes = ChessGame(_grammars()["CH000182"], chess.WHITE,
                            "4k3/p7/8/8/8/8/8/4K3 b - - 0 1")
    _play(king_passes, "a7a6", "e1e2")

    checked = ChessGame(_grammars()["CH000179"], chess.WHITE,
                        "r6k/8/8/8/8/8/R7/4K3 b - - 0 1")
    _play(checked, "a8e8", "a2e2")
    never_checked = ChessGame(_grammars()["CH000179"], chess.WHITE,
                              "7k/8/8/8/8/8/R7/4K3 w - - 0 1")
    assert never_checked.submit_move("a2a3").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_previous_move_geometry_and_queen_response():
    shared = ChessGame(_grammars()["CH000186"], chess.WHITE)
    _play(shared, "e2e4", "e7e5", "g1e2")
    unshared = ChessGame(_grammars()["CH000186"], chess.WHITE)
    _play(unshared, "e2e4", "e7e5")
    assert unshared.submit_move("g1f3").result.reason == TerminationReason.CHALLENGE_VIOLATION

    nearby = ChessGame(_grammars()["CH000189"], chess.WHITE)
    _play(nearby, "e2e4", "e7e5", "d2d3")
    far = ChessGame(_grammars()["CH000189"], chess.WHITE)
    _play(far, "e2e4", "e7e5")
    assert far.submit_move("b1c3").result.reason == TerminationReason.CHALLENGE_VIOLATION

    closer = ChessGame(_grammars()["CH000222"], chess.WHITE,
                       "7k/8/8/8/7q/8/8/K7 b - - 0 1")
    _play(closer, "h4h3", "a1b2")
    not_closer = ChessGame(_grammars()["CH000222"], chess.WHITE,
                           "7k/8/8/8/7q/8/8/K7 b - - 0 1")
    _play(not_closer, "h4h3")
    assert not_closer.submit_move("a1a2").result.reason == TerminationReason.CHALLENGE_VIOLATION


def test_derived_half_switch_and_type_mirror_boundaries():
    halves = _derived_grammars()["CH000177"]
    left = ChessGame(halves, chess.WHITE)
    _play(left, "b1c3")
    right_too_soon = ChessGame(halves, chess.WHITE)
    assert right_too_soon.submit_move("g1f3").result.reason == TerminationReason.CHALLENGE_VIOLATION

    expression = parse_challenge(halves).rules[0].expression
    right_phase = EvaluationContext(chess.Board(), chess.Move.from_uci("e2e4"), chess.WHITE,
                                    player_turn_index=6)
    left_in_right_phase = EvaluationContext(chess.Board(), chess.Move.from_uci("b1c3"), chess.WHITE,
                                            player_turn_index=6)
    assert not evaluate_expression(expression, right_phase)
    assert evaluate_expression(expression, left_in_right_phase)

    same_type = ChessGame(_derived_grammars()["CH000190"], chess.WHITE)
    _play(same_type, "e2e4", "e7e5", "g1f3", "g8f6", "b1c3")
    wrong_type = ChessGame(_derived_grammars()["CH000190"], chess.WHITE)
    _play(wrong_type, "e2e4", "e7e5", "g1f3", "g8f6")
    assert wrong_type.submit_move("d2d3").result.reason == TerminationReason.CHALLENGE_VIOLATION
