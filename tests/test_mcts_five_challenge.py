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


def test_inference_reuses_training_model_on_its_device():
    torch = pytest.importorskip('torch')
    from chess_app.mcts.five_challenge import inference_evaluator
    from chess_app.mcts.network import EngineKnowledgePolicyValueNet
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    assert inference_evaluator(model).model is model
    assert inference_evaluator(model, 'cpu').model is model
    assert next(model.parameters()).device == torch.device('cpu')


def test_cuda_request_fails_before_silent_cpu_fallback(monkeypatch):
    torch = pytest.importorskip('torch')
    from chess_app.mcts.five_challenge import runtime_devices
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    for optimization, inference in [('cuda', None), ('cpu', 'cuda')]:
        with pytest.raises(ValueError, match='GPU allocation'):
            runtime_devices(optimization, inference)


def test_cuda_search_probes_and_optimizer_use_cuda_with_cpu_parity():
    torch = pytest.importorskip('torch')
    if not torch.cuda.is_available():
        pytest.skip('CUDA-enabled PyTorch and an available GPU required')
    from copy import deepcopy
    import random
    from chess_app.mcts.five_challenge import (game_for, inference_evaluator, make_samples,
                                               policy_probe, q_probe, runtime_devices, evaluate_games)
    from chess_app.mcts.network import load_checkpoint
    from chess_app.mcts.train import optimize
    from types import SimpleNamespace
    torch.set_num_threads(2)
    document = json.loads(Path('artifacts/mcts/five-challenges-20261118-v1/data-v4/tasks.json').read_text())
    # A real constrained task per challenge; different legal action counts/history.
    tasks = [next(t for t in document['tasks'] if t['split']=='validation' and t['challenge']==c['name'])
             for c in document['challenges']]
    model, _ = load_checkpoint(Path('artifacts/mcts/remote-bootstrap-v1/final.pt'), device='cuda')
    assert runtime_devices('cuda')['inference'] == 'cuda'
    gpu = inference_evaluator(model)
    cpu = inference_evaluator(model, 'cpu')
    assert gpu.model is model and cpu.model is not model
    assert next(model.parameters()).is_cuda
    seen = []
    hook = model.register_forward_pre_hook(lambda _model, inputs: seen.append(inputs[0]['board'].device.type))
    try:
        for task in tasks:
            game = game_for(task, document['challenges'])
            moves = tuple(m.uci() for m in game.compliant_moves())
            actual, value = gpu.evaluate(game, moves)
            expected, cpu_value = cpu.evaluate(game, moves)
            # CPU/CUDA float32 convolution kernels can differ slightly.
            assert actual == pytest.approx(expected, abs=1e-5, rel=5e-4)
            assert value == pytest.approx(cpu_value, abs=2e-6)
        policy_probe(model, tasks, document['challenges'])
        q_probe(model, tasks, document['challenges'], 2)
        evaluate_games(model, tasks[:1], document['challenges'],
                       SimpleNamespace(device='cuda', simulations=2, max_plies=1, game_seconds=30), use_search=True)
        before = deepcopy(model.state_dict())
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003)
        losses = optimize(model, optimizer, make_samples(tasks, document['challenges']),
                          epochs=1, batch_size=64, device='cuda', rng=random.Random(1))
        assert losses['updates'] > 0
        assert any(not torch.equal(before[k], v) for k, v in model.state_dict().items())
        assert model.training  # optimize restores train mode after inference
        assert seen and set(seen) == {'cuda'}
        assert all(p.is_cuda for p in model.parameters())
        assert all(v.is_cuda for state in optimizer.state.values() for key, v in state.items()
                   if torch.is_tensor(v) and key != 'step')
    finally:
        hook.remove()
