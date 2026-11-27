"""Search trust must not attenuate value learning or silently change old checkpoints."""
import hashlib
import json
from pathlib import Path
import random

import chess
import pytest

torch = pytest.importorskip("torch")
from chess_app.core import ChessGame
from chess_app.mcts.network import (BlendedValuePolicyValueNet, NeuralEvaluator,
                                    enable_learned_value, load_checkpoint, save_checkpoint,
                                    with_value_blend)
from chess_app.mcts.train import Sample, optimize, sample_predictions

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/mcts/remote-bootstrap-v1"


def position_sample():
    from chess_app.mcts.knowledge import knowledge_inputs
    from chess_app.rl.encoding import encode_move
    from chess_app.rl.observations import encode_observation

    game = ChessGame(fen="7k/8/8/8/8/8/6Q1/K7 w - - 0 1")
    moves = tuple(move.uci() for move in game.compliant_moves())
    policy, value, features = knowledge_inputs(game, moves)
    return game, moves, Sample(encode_observation(game.snapshot()),
                               [encode_move(chess.Move.from_uci(move)) for move in moves],
                               policy, -1.0, policy, value, features)


@pytest.mark.parametrize("weight", [0, .25, 1])
def test_search_blends_values_without_changing_policy_or_terminal_decisions(tmp_path, weight):
    from chess_app.mcts.search import MCTSAgent, SearchConfig

    torch.set_num_threads(1)
    parent, document = load_checkpoint(BUNDLE / "final.pt")
    learned = enable_learned_value(parent)
    with torch.no_grad():
        learned.value[-1].bias.fill_(.7)
    before = {name: value.clone() for name, value in learned.state_dict().items()}
    blended = with_value_blend(learned, weight)
    assert all(torch.equal(value, before[name]) for name, value in blended.state_dict().items())
    game, moves, _ = position_sample()
    policy, heuristic = NeuralEvaluator(parent).evaluate(game, moves)
    neural_policy, neural = NeuralEvaluator(learned).evaluate(game, moves)
    blended_policy, blended_value = NeuralEvaluator(blended).evaluate(game, moves)
    assert blended_policy == pytest.approx(neural_policy, abs=1e-7)
    assert blended_policy == pytest.approx(policy, abs=1e-7)
    assert blended_value == pytest.approx((1 - weight) * heuristic + weight * neural, abs=1e-7)
    path = tmp_path / "blend.pt"
    save_checkpoint(path, blended, metadata=document["metadata"])
    loaded, checkpoint = load_checkpoint(path)
    assert isinstance(loaded, BlendedValuePolicyValueNet)
    assert checkpoint["schema"]["format"] == "reward-machine-mcts-blended-value-v6"
    assert loaded.value_neural_weight == weight
    assert NeuralEvaluator(loaded).evaluate(game, moves)[1] == pytest.approx(blended_value)
    mate = ChessGame(fen="7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    result = MCTSAgent(SearchConfig(simulations=2), NeuralEvaluator(loaded), seed=9).search(mate)
    assert mate.submit_move(result.move).committed and mate.is_over
    assert mate.result.winner == chess.WHITE


def test_zero_search_trust_still_trains_full_value_and_matches_full_trust_gradients():
    torch.set_num_threads(1)
    parent, _ = load_checkpoint(BUNDLE / "final.pt")
    learned = enable_learned_value(parent)
    _, _, sample = position_sample()
    results = []
    for weight in (0, .25, 1):
        model = with_value_blend(learned, weight)
        _, values, _, _ = sample_predictions(model, [sample], "cpu")
        # The head starts at zero; the positive material heuristic must not enter this loss.
        assert values.item() == 0
        (values - sample.value).square().mean().backward()
        gradient = model.value[-1].weight.grad.clone()
        assert gradient.abs().sum() > 0
        report = optimize(model, torch.optim.AdamW(model.parameters(), lr=.001), [sample],
                          epochs=1, batch_size=1, device="cpu", rng=random.Random(4))
        assert report["updates"] == 1
        results.append((gradient, model.value[-1].weight.detach().clone(), report["value_loss"]))
    for gradient, weights, loss in results[1:]:
        assert torch.equal(gradient, results[0][0])
        assert torch.equal(weights, results[0][1])
        assert loss == results[0][2]


@pytest.mark.parametrize("weight", [-.1, 1.1, float("nan"), float("inf")])
def test_invalid_blend_is_rejected(weight):
    with pytest.raises(ValueError, match="finite and in"):
        BlendedValuePolicyValueNet(value_neural_weight=weight)


def test_old_heuristic_head_cannot_be_blended_without_calibration():
    parent, _ = load_checkpoint(BUNDLE / "final.pt")
    with pytest.raises(ValueError, match="calibrate"):
        with_value_blend(parent, .25)


def test_comparison_override_is_read_only_and_records_actual_blend(tmp_path):
    from chess_app.mcts.compare import main

    parent, document = load_checkpoint(BUNDLE / "final.pt")
    candidate = tmp_path / "candidate.pt"
    save_checkpoint(candidate, enable_learned_value(parent), metadata=document["metadata"])
    paths = [candidate, BUNDLE / "final.pt"]
    before = [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths]
    output = tmp_path / "comparison.json"
    assert main(["--candidate", str(candidate), "--parent", str(paths[1]),
                 "--suite", str(BUNDLE / "positions.json"), "--output", str(output),
                 "--value-neural-weight", ".25", "--games", "2", "--simulations", "1",
                 "--max-plies", "1", "--threads", "1"]) == 0
    report = json.loads(output.read_text())
    assert report["candidate_blend_override"] == .25
    assert report["value_neural_weights"] == {"candidate": .25, "parent": None}
    assert report["value_evaluators"] == {"candidate": "blended", "parent": "heuristic"}
    assert set(report["matches"]) == {"parent", "heuristic"}
    assert [hashlib.sha256(path.read_bytes()).hexdigest() for path in paths] == before
    assert not report["playing_strength_validated"]


def test_train_and_resume_preserve_search_blend_and_optimizer_history(tmp_path):
    from chess_app.mcts.__main__ import main
    from chess_app.mcts.io import suite_fingerprint
    from chess_app.rl.mate_positions import load_suite

    torch.set_num_threads(1)
    parent, _ = load_checkpoint(BUNDLE / "final.pt")
    learned = enable_learned_value(parent)
    optimizer = torch.optim.AdamW(learned.parameters(), lr=.001)
    learned.value[-1].bias.grad = torch.ones_like(learned.value[-1].bias)
    optimizer.step()
    source = tmp_path / "learned.pt"
    save_checkpoint(source, learned, optimizer=optimizer,
                    metadata={"suite_sha256": suite_fingerprint(load_suite(BUNDLE / "positions.json"))})
    common = ["--suite", str(BUNDLE / "positions.json"), "--curriculum", "mates",
              "--iterations", "1", "--games-per-iteration", "2", "--bootstrap-iterations", "0",
              "--simulations", "1", "--epochs", "1", "--threads", "1", "--max-plies", "4"]
    output = tmp_path / "blend"
    assert main(["train", "--resume", str(source), "--output", str(output),
                 "--value-neural-weight", ".25", *common]) == 0
    blended, checkpoint = load_checkpoint(output / "final.pt")
    summary = json.loads((output / "summary.json").read_text())
    assert summary["value_evaluator"] == "blended" and summary["value_learning_enabled"]
    assert summary["value_neural_weight"] == .25 and summary["optimizer_updates"] > 0
    assert checkpoint["metadata"]["value_neural_weight"] == .25
    names = [name for name, _ in blended.named_parameters()]
    state_ids = checkpoint["optimizer"]["param_groups"][0]["params"]
    value_state = checkpoint["optimizer"]["state"][state_ids[names.index("value.2.bias")]]
    assert int(value_state["step"]) == 1 + summary["optimizer_updates"]
    config = json.loads((output / "configuration.json").read_text())
    assert config["value_loss_prediction"] == "unblended neural value"
    continuation = tmp_path / "continued"
    assert main(["train", "--resume", str(output / "final.pt"), "--output", str(continuation), *common]) == 0
    resumed, _ = load_checkpoint(continuation / "final.pt")
    assert resumed.value_neural_weight == .25
    # Increasing trust explicitly also preserves every trained tensor.
    increased = with_value_blend(resumed, .5)
    assert all(torch.equal(a, b) for a, b in zip(increased.parameters(), resumed.parameters()))


def test_v4_blended_training_still_requires_outcome_warmup(tmp_path):
    from chess_app.mcts.__main__ import main

    output = tmp_path / "must-not-exist"
    with pytest.raises(SystemExit):
        main(["train", "--resume", str(BUNDLE / "final.pt"), "--suite", str(BUNDLE / "positions.json"),
              "--output", str(output), "--learn-value", "--value-neural-weight", ".25"])
    assert not output.exists()
    grammar = "CHALLENGE(WITHIN(2,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))"
    game = ChessGame(grammar, chess.WHITE)
    for move in ("e2e4", "e7e5"):
        assert game.submit_move(move).committed
    assert game.is_over
    experience = tmp_path / "experience.jsonl"
    experience.write_text(json.dumps({"grammar": grammar, "initial_fen": chess.STARTING_FEN,
                                     "challenged_color": chess.WHITE, "moves": ["e2e4", "e7e5"],
                                     "outcome": "completed", "winner": game.result.winner,
                                     "reason": game.result.reason.value}) + "\n", encoding="utf-8")
    assert main(["train", "--resume", str(BUNDLE / "final.pt"), "--suite", str(BUNDLE / "positions.json"),
                 "--output", str(output), "--learn-value", "--value-neural-weight", ".25",
                 "--value-replay", str(experience), "--value-warmup-epochs", "1", "--curriculum", "mates",
                 "--iterations", "1", "--games-per-iteration", "2", "--bootstrap-iterations", "0",
                 "--simulations", "1", "--epochs", "1", "--threads", "1", "--max-plies", "4"]) == 0
    blended, _ = load_checkpoint(output / "final.pt")
    assert isinstance(blended, BlendedValuePolicyValueNet) and blended.value_neural_weight == .25
    summary = json.loads((output / "summary.json").read_text())
    assert summary["value_warmup_updates"] == 1 and summary["optimizer_updates"] > 0
