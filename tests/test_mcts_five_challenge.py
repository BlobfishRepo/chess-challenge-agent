import json
from pathlib import Path

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.five_challenge import approved_challenges, prove_line, validate_task_splits
from chess_app.mcts.search import MCTSAgent, SearchConfig
from chess_app.mcts.short_tasks import generate_short_tasks
from chess_app.rl.mate_positions import generate_suite


def test_selected_challenges_have_matching_human_approval_hashes():
    selected = approved_challenges(Path('data/registry'))
    assert len({c['name'] for c in selected}) == 5
    assert all(c['review_id'] for c in selected)


def test_split_audit_rejects_symmetry_overlap_even_across_different_challenges():
    tasks = [dict(challenge='one', split=split, source_group=split, groups=[split])
             for split in ('train','validation','test')]
    validate_task_splits(tasks)
    tasks[1]['groups'].append('train')
    with pytest.raises(ValueError, match='overlap'):
        validate_task_splits(tasks)


def test_proof_checks_every_defender_reply_and_respects_challenge_mask():
    tasks = generate_short_tasks(generate_suite(20, 2026))
    task = next(t for t in tasks if t.winning_move)
    game = ChessGame('CHALLENGE()', task.attacker, task.fen)
    proof = prove_line(game, task.winning_move)
    assert proof and all(row['wins'] for row in proof)
    move = chess.Move.from_uci(task.winning_move)
    # A forbidden winning first move must not be accepted as a valid proof.
    restricted = ChessGame(f'CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TO(T),{chess.square_name(move.to_square)}))))', task.attacker, task.fen)
    assert prove_line(restricted, task.winning_move) is None


def test_q_diagnostics_equal_actual_visit_weighted_backups():
    result = MCTSAgent(SearchConfig(simulations=8), seed=31).search(ChessGame())
    expected = sum(result.visits[m] * (result.action_values[m] or 0.) for m in result.visits) / result.simulations
    assert result.value == pytest.approx(expected)
    assert result.diagnostics['selected_q'] == result.action_values[result.move]
    assert all(result.action_values[m] is None for m,n in result.visits.items() if not n)


def test_man_reference_keeps_promotion_type_and_postmove_square():
    from chess_app.grammar import EvaluationContext, evaluate_expression, parse_challenge
    board = chess.Board('4k3/P7/8/8/8/8/8/4K3 w - - 0 1')
    event = EvaluationContext(board, chess.Move.from_uci('a7a8q'), chess.WHITE)
    expression = parse_challenge('CHALLENGE(FORBID(AND(EQ(TYPE(MAN(T)),PAWN),EQ(SQUARE(MAN(T)),a8))))').rules[0].expression
    assert evaluate_expression(expression, event)
