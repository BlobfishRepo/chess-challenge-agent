"""Learning pilots: isolated calibration, real search work, and bounded scaling."""
from copy import deepcopy
from dataclasses import replace
import json
import random
from types import SimpleNamespace

import pytest
import torch

from chess_app.core import ChessGame
from chess_app.mcts_training.datasets import load_datasets, split_specs
from chess_app.mcts_training.learning_protocol import opening_audit, scoped_dataset, trajectory_digest, learning_evidence
from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, NeuralEvaluator, enable_learned_value, with_value_blend
from chess_app.mcts_training.parallel_games import GameCollector
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import MCTSAgent, SearchConfig
from chess_app.rl.challenges import ChallengeSpec


def model():
    torch.set_num_threads(1)
    return with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet(value_scale=0)), 0.)


def test_bounded_audit_proves_tunnel_vision_loss_without_changing_registry():
    original = load_datasets(["Core"])
    before = deepcopy(original)
    grammar = next(r["grammar"] for r in original["splits"]["validation"] if r["name"] == "CH000189")
    report = opening_audit("CH000189", grammar)
    assert set(report["witnesses"]) == {"white", "black"}
    assert len(report["witnesses"]["white"]) == 20
    assert not opening_audit("standard", "CHALLENGE()")["forced_opening_loss"]
    # Only a tiny derived fixture is audited; test entries must never be played.
    fixture = deepcopy(original)
    fixture["splits"]["train"] = []
    fixture["splits"]["validation"] = [r for r in fixture["splits"]["validation"] if r["name"] == "CH000189"]
    derived, reports = scoped_dataset(fixture, "core", True)
    assert derived["opening_quarantine"] == ["CH000189"]
    assert derived["splits"]["test"] == fixture["splits"]["test"]
    assert {r["split"] for r in reports} == {"validation"}
    assert original == before


def test_scopes_keep_separate_training_and_development_rules():
    document = load_datasets(["Core"])
    standard, _ = scoped_dataset(document, "standard")
    assert all(len(split_specs(standard, split)) == 1 for split in ("train", "validation", "test"))
    small, _ = scoped_dataset(document, "core-small")
    assert {s.name for s in split_specs(small, "train")} == {"standard", "CH001038", "CH001047", "CH001062"}
    assert {s.name for s in split_specs(small, "validation")} == {"standard", "CH001073", "CH001074"}
    assert len(split_specs(small, "test")) == 1


def test_report_only_validation_does_not_close_search_gate():
    from chess_app.mcts_training.full_game_value import check_values
    network = model()
    network.value_neural_weight = .15
    report = check_values(network, [], ["unseen"], device="cpu", train_games=100, apply_gate=False)
    assert not report["gate"]["passed"] and not report["gate"]["applied"]
    assert network.value_neural_weight == .15


def test_passing_gate_changes_values_used_by_actual_search(monkeypatch):
    from .helpers import completed_game
    from chess_app.mcts_training.full_game_value import check_values
    network = model()
    samples, _ = completed_game()
    cohort = [{"challenge": "standard", "color": bool(i % 2), "return": -1., "samples": samples} for i in range(4)]
    # Control inference quality to test the gate/search connection. Real gradient
    # learning and real calibration collection are tested separately.
    monkeypatch.setattr("chess_app.mcts_training.train.sample_predictions", lambda model, batch, device:
                        (None, torch.tensor([s.value for s in batch]), None, None))
    game = ChessGame("CHALLENGE()", True)
    for move in ("e2e4", "d7d5", "e4d5", "e7e6"):
        game.submit_move(move)
    evaluator = NeuralEvaluator(network)
    moves = tuple(m.uci() for m in game.compliant_moves())
    _, before = evaluator.evaluate(game, moves)
    report = check_values(network, cohort, ["standard"], device="cpu", train_games=32, min_dev_games=4)
    assert report["gate"]["passed"] and network.value_neural_weight == .05
    _, after = evaluator.evaluate(game, moves)
    assert abs(before) > 0.001 and after == pytest.approx(.95 * before)
    result = MCTSAgent(SearchConfig(simulations=2), evaluator).search(game)
    control = MCTSAgent(SearchConfig(simulations=2), NeuralEvaluator(with_value_blend(network, 0.))).search(game)
    assert result.value != control.value


def test_actual_calibration_retries_training_overlap_and_never_adds_replay(tmp_path):
    from chess_app.mcts_training.value_feedback import calibrate_values
    network = model()
    spec = ChallengeSpec("deadline", "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))")
    args = SimpleNamespace(device="cpu", calibration_games=4, calibration_attempts=3,
        calibration_seconds=60, calibration_seed=1000, calibration_minimum_games=4,
        development_max_plies=8, value_validation_game_seconds=30)
    state = {"attempts": 64, "value_train_games": 32, "replay": ["sentinel"], "value_games": {},
             "training_trajectory_hashes": [], "heldout_trajectory_hashes": []}
    from chess_app.mcts_training.parallel_games import GameRequest
    config = SearchConfig(simulations=1)
    with GameCollector(1) as collector:
        # Exactly the first calibration seed already appeared in optimization.
        _, _, record = next(collector.collect(network, config, [GameRequest(spec.name, spec.text, True, 1000)],
            device="cpu", max_plies=8, game_seconds=30, budget=RunBudget(60), forbidden_groups=set()))
        record["challenge"] = spec.name
        excluded = trajectory_digest(record)
        state["training_trajectory_hashes"] = [excluded]
        before = {k: v.clone() for k, v in network.state_dict().items()}
        report = calibrate_values(network, (spec,), args, tmp_path, RunBudget(60), collector, state, config)
        again = calibrate_values(network, (spec,), args, tmp_path, RunBudget(60), collector, state, config)
    assert report["optimization_samples"] == 0 and state["replay"] == ["sentinel"] and state["value_games"] == {}
    assert excluded not in state["heldout_trajectory_hashes"]
    rows = [json.loads(line) for line in (tmp_path / "value-calibration/check-0000/games.jsonl").read_text().splitlines()]
    assert rows[0]["seen_training_trajectory"] and not rows[0]["value_development_eligible"]
    assert {trajectory_digest(r) for r in rows if r["value_development_eligible"]} <= set(state["heldout_trajectory_hashes"])
    assert report["seed"] + 12 == again["seed"] and state["calibration_index"] == 2
    assert all(torch.equal(v, network.state_dict()[k]) for k, v in before.items())


def test_interrupted_calibration_preserves_previous_search_weight(tmp_path):
    from chess_app.mcts_training.value_feedback import calibrate_values
    network = model()
    network.value_neural_weight = .1
    args = SimpleNamespace(device="cpu", calibration_games=4, calibration_attempts=2,
        calibration_seconds=1, calibration_seed=1000, calibration_minimum_games=4,
        development_max_plies=8, value_validation_game_seconds=1)
    budget = SimpleNamespace(training_done=True, remaining=lambda _: 0.)
    state = {"attempts": 64, "value_train_games": 32}
    with GameCollector(1) as collector:
        report = calibrate_values(network, (ChallengeSpec("standard", "CHALLENGE()"),), args,
                                  tmp_path, budget, collector, state, SearchConfig(simulations=1))
    assert network.value_neural_weight == .1
    assert report["gate"]["stage_interrupted"] and not report["gate"]["applied"]


def test_capped_optimizer_still_learns_terminal_values():
    from .helpers import completed_game
    from chess_app.mcts_training.full_game import optimize_policy
    from chess_app.mcts_training.full_game_value import retain_value_game
    network = model()
    samples, record = completed_game()
    pools = {}
    retain_value_game(pools, "standard", samples, record)
    before = network.value[-1].weight.clone()
    losses = optimize_policy(network, torch.optim.AdamW(network.parameters(), lr=.003), samples * 20,
        epochs=5, batch_size=4, device="cpu", rng=random.Random(3), value_games=pools, max_updates=3)
    assert losses["updates"] == 3 and losses["value_observations"] == 12
    assert not torch.equal(before, network.value[-1].weight)


def test_search_benchmark_and_game_statistics_measure_completed_work(tmp_path):
    from chess_app.mcts_training.search_diagnostics import benchmark_search
    from chess_app.mcts_training.validation import evaluate_matches
    network = model().train()
    initial = model().eval()
    before = {k: v.clone() for k, v in network.state_dict().items()}
    config = SearchConfig(simulations=100, move_seconds=1e-9)
    spec = ChallengeSpec("deadline", "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))")
    match = evaluate_matches(lambda seed: MCTSAgent(config, seed=seed), (spec,), games=2,
        opponent_factory=lambda seed: MCTSAgent(replace(config, simulations=3, move_seconds=0), seed=seed),
        max_plies=8, opening_plies=0, max_seconds=30, verbose=False)
    stats = match["summary"]["search_statistics"]
    assert stats["candidate"]["simulations_per_decision"] == 1
    assert stats["opponent"]["simulations_per_decision"] == 3
    diagnostic = benchmark_search(network, initial, SearchConfig(simulations=256), device="cpu")
    assert diagnostic["complete"] and len(diagnostic["rows"]) == 12
    assert all(r["simulations"] == 64 for r in diagnostic["rows"] if r["mode"] == "fixed_simulations")
    assert network.training and not initial.training
    assert all(torch.equal(v, network.state_dict()[k]) for k, v in before.items())


def test_pilot_requires_repeated_playing_improvement_and_actual_neural_value_games():
    state = {"probes": [{"adequate": True, "score": .2, "ordinary_score": .2, "attempts": 0}],
             "value_observations": 100, "optimizer_updates": 10, "neural_value_games": 0}
    state["probes"] += [{"adequate": True, "score": .4, "ordinary_score": .4, "attempts": n} for n in (64, 128)]
    assert not learning_evidence(state, .05)["passed"]
    state["neural_value_games"] = 1
    assert learning_evidence(state, .05)["passed"]
    state["probes"][-1]["stage_interrupted"] = True
    assert not learning_evidence(state, .05)["passed"]
