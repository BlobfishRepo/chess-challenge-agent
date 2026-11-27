"""Knowledge initialization, permutation consistency, and retained teacher replay."""
import json
import random
from pathlib import Path

import chess
import numpy as np
import pytest

torch = pytest.importorskip("torch")
from chess_app.core import ChessGame
from chess_app.mcts.network import (KnowledgePolicyValueNet, SpatialKnowledgePolicyValueNet,
                                    NeuralEvaluator, load_checkpoint, save_checkpoint)
from chess_app.mcts.search import HeuristicEvaluator, MCTSAgent, SearchConfig


@pytest.mark.parametrize("grammar", [
    "CHALLENGE()",
    "CHALLENGE(WITHIN(20,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))",
    "CHALLENGE(WHEN(AND(EQ(ACTOR(T),OPP),CAPTURE(T)),AND(EQ(ACTOR(T),SELF),CAPTURE(T))))",
    "CHALLENGE(SEQUENCE(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),PAWN)),AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),KNIGHT))))",
])
def test_fast_search_encoding_matches_public_snapshot_including_repetition(grammar):
    from chess_app.mcts.state import encode_game_observation
    from chess_app.rl.observations import encode_observation

    game = ChessGame(grammar, chess.WHITE)
    for move in ("e2e4", "d7d5", "e4d5", "d8d5", "b1c3", "d5d8", "g1f3", "g8f6", "f3g1", "f6g8"):
        if game.is_over:
            break
        if move not in {candidate.uci() for candidate in game.compliant_moves()}:
            break
        before = game.snapshot()
        actual = encode_game_observation(game)
        expected = encode_observation(before)
        assert all(np.array_equal(actual[key], expected[key]) for key in actual)
        assert game.snapshot() == before
        game.submit_move(move)
    actual, expected = encode_game_observation(game), encode_observation(game.snapshot())
    assert all(np.array_equal(actual[key], expected[key]) for key in actual)


@pytest.mark.parametrize("grammar,history", [
    ("CHALLENGE()", []),
    ("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN))))", ["e2e4", "e7e5"]),
    ("CHALLENGE(WITHIN(20,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))", ["e2e4"]),
])
@pytest.mark.parametrize("model_type", [KnowledgePolicyValueNet, SpatialKnowledgePolicyValueNet])
def test_zero_correction_exactly_matches_heuristic_search(grammar, history, model_type):
    torch.set_num_threads(1)
    game = ChessGame(grammar, chess.WHITE)
    for move in history:
        game.submit_move(move)
    before = game.snapshot()
    moves = tuple(move.uci() for move in game.compliant_moves())
    model = model_type()
    actual = NeuralEvaluator(model).evaluate(game, moves)
    assert actual == HeuristicEvaluator().evaluate(game, moves)
    expected = MCTSAgent(SearchConfig(simulations=8), seed=42).search(game)
    result = MCTSAgent(SearchConfig(simulations=8), NeuralEvaluator(model), seed=42).search(game)
    assert result.move == expected.move and result.visits == expected.visits
    assert result.value == expected.value
    assert game.snapshot() == before


@pytest.mark.parametrize("model_type", [KnowledgePolicyValueNet, SpatialKnowledgePolicyValueNet])
def test_residual_learning_updates_and_keeps_move_permutation_consistency(tmp_path, model_type):
    from chess_app.mcts.knowledge import knowledge_inputs
    from chess_app.mcts.train import Sample, optimize
    from chess_app.mcts.pretrain import measure
    from chess_app.rl.encoding import encode_move
    from chess_app.rl.observations import encode_observation

    torch.set_num_threads(1)
    torch.manual_seed(7)
    game = ChessGame()
    moves = tuple(move.uci() for move in game.compliant_moves())
    base, value, features = knowledge_inputs(game, moves)
    target = [float(move == "e2e4") for move in moves]
    sample = Sample(encode_observation(game.snapshot()), [encode_move(chess.Move.from_uci(move)) for move in moves],
                    target, .1, base, value, features, "teacher_search_estimate")
    model = model_type()
    before = measure(model, [sample])["objective"]
    optimize(model, torch.optim.AdamW(model.parameters(), lr=.01), [sample], epochs=30,
             batch_size=1, device="cpu", rng=random.Random(7))
    assert measure(model, [sample])["objective"] < before
    assert model.move_head[-1].weight.abs().sum() > 0
    model.policy_scale, model.value_scale = .5, .25
    evaluator = NeuralEvaluator(model)
    normal, normal_value = evaluator.evaluate(game, moves)
    permuted, permuted_value = evaluator.evaluate(game, moves[::-1])
    assert permuted == pytest.approx(normal, abs=1e-6)
    assert permuted_value == pytest.approx(normal_value)
    assert all(np.isfinite(list(normal.values()))) and sum(normal.values()) == pytest.approx(1)
    path = tmp_path / "residual.pt"
    save_checkpoint(path, model)
    restored, document = load_checkpoint(path)
    assert document["schema"]["format"] in ("reward-machine-mcts-residual-v2", "reward-machine-mcts-residual-v3")
    assert restored.policy_scale == .5 and restored.value_scale == .25
    assert NeuralEvaluator(restored).evaluate(game, moves)[0] == pytest.approx(normal)


def test_distillation_corpus_is_disjoint_and_replay_survives_resume(tmp_path):
    from chess_app.mcts.pretrain import main, load_corpus
    from chess_app.mcts.__main__ import main as train_main
    from chess_app.rl.mate_positions import generate_suite, write_suite

    suite = tmp_path / "suite.json"
    write_suite(suite, generate_suite(20, 123))
    output = tmp_path / "pretrained"
    assert main(["--output", str(output), "--suite", str(suite), "--positions", "32", "--simulations", "2",
                 "--epochs", "2", "--threads", "1", "--seed", "11", "--policy-temperature", ".5"]) == 0
    _, pretrained = load_checkpoint(output / "final.pt")
    replay_path = Path(pretrained["metadata"]["teacher_replay"])
    train, validation, metadata = load_corpus(replay_path)
    raw_train, _, raw_metadata = load_corpus(output / "teacher.npz")
    assert replay_path != output / "teacher.npz" and metadata["policy_temperature"] == .5
    assert "policy_temperature" not in raw_metadata
    # Uniform/one-hot targets from tiny searches legitimately remain unchanged.
    assert all(np.isclose(sum(sample.probabilities), 1) for sample in train)
    assert train and validation
    assert all(sample.target_kind == "teacher_search_estimate" for sample in train + validation)
    manifest = json.loads((output / "teacher-manifest.json").read_text())
    groups = {split: {row["group_sha256"] for row in manifest["positions_index"] if row["split"] == split}
              for split in ("train", "validation")}
    assert not groups["train"] & groups["validation"]
    assert metadata["positions"] == len(train) + len(validation)
    continued = tmp_path / "continued"
    assert train_main(["train", "--resume", str(output / "final.pt"), "--output", str(continued),
                       "--curriculum", "mates", "--iterations", "1", "--games-per-iteration", "2",
                       "--epochs", "1", "--simulations", "2", "--threads", "1"]) == 0
    configuration = json.loads((continued / "configuration.json").read_text())
    assert configuration["teacher_replay_samples"] == len(train)
    iteration = json.loads((continued / "iteration-0001.json").read_text())
    assert iteration["teacher_replay_samples"] >= len(train)
    summary = json.loads((continued / "summary.json").read_text())
    assert summary["training_signal"]["value_targets"] == {"win": 2, "loss": 0, "draw": 0}
    _, checkpoint = load_checkpoint(continued / "final.pt")
    assert checkpoint["metadata"]["teacher_replay"] == str(replay_path.resolve())
    expanded = tmp_path / "expanded"
    assert main(["--output", str(expanded), "--suite", str(suite), "--positions", "48", "--simulations", "1",
                 "--generate-only", "--threads", "1", "--seed", "11",
                 "--reserve-manifest", str(output / "teacher-manifest.json")]) == 0
    expanded_index = json.loads((expanded / "teacher-manifest.json").read_text())["positions_index"]
    for row in expanded_index:
        assert row["group_sha256"] not in groups["validation" if row["split"] == "train" else "train"]


def test_spatial_scorer_can_distinguish_moves_with_identical_chess_features():
    from chess_app.mcts.knowledge import knowledge_inputs
    from chess_app.mcts.train import Sample, optimize, sample_predictions
    from chess_app.rl.encoding import encode_move
    from chess_app.rl.observations import encode_observation

    torch.set_num_threads(1)
    torch.manual_seed(99)
    game = ChessGame()
    moves = tuple(move.uci() for move in game.compliant_moves())
    base, value, features = knowledge_inputs(game, moves)
    assert np.array_equal(features[moves.index("b1c3")], features[moves.index("g1f3")])
    sample = Sample(encode_observation(game.snapshot()), [encode_move(chess.Move.from_uci(move)) for move in moves],
                    [float(move == "b1c3") for move in moves], value, base, value, features)
    model = SpatialKnowledgePolicyValueNet(policy_scale=.25, value_scale=0)
    optimize(model, torch.optim.AdamW(model.parameters(), lr=.01), [sample], epochs=25,
             batch_size=1, device="cpu", rng=random.Random(99))
    probabilities, _ = NeuralEvaluator(model).evaluate(game, moves)
    assert probabilities["b1c3"] > probabilities["g1f3"] + 1e-4
    with torch.inference_mode():
        logits, _, _, _ = sample_predictions(model, [sample], "cpu")
    assert logits[0].softmax(0).tolist() == pytest.approx([probabilities[move] for move in moves], abs=1e-6)
