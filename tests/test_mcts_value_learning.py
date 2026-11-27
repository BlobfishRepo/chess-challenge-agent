"""Learned values must receive outcome gradients and survive remote checkpoint resumes."""
import hashlib
import json
from pathlib import Path
import random

import chess
import pytest

torch = pytest.importorskip("torch")
from chess_app.core import ChessGame
from chess_app.mcts.network import (EngineKnowledgePolicyValueNet, LearnedValuePolicyValueNet,
                                    NeuralEvaluator, combine_knowledge, enable_learned_value,
                                    load_checkpoint, save_checkpoint)
from chess_app.mcts.value_learning import load_value_replay, warmup_value

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/mcts/remote-bootstrap-v1"


def episode(grammar, fen, moves):
    game = ChessGame(grammar, chess.WHITE, fen)
    for move in moves:
        assert game.submit_move(move).committed
    assert game.is_over
    return {"outcome": "completed", "grammar": grammar, "initial_fen": fen,
            "challenged_color": chess.WHITE, "moves": moves,
            "winner": game.result.winner, "reason": game.result.reason.value}


def write_experience(path):
    rows = [
        episode("CHALLENGE(WITHIN(2,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))",
                chess.STARTING_FEN, ["e2e4", "e7e5"]),
        episode("CHALLENGE()", "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1", ["g6g7"]),
        episode("CHALLENGE()", "7k/5K2/8/6Q1/8/8/8/8 w - - 0 1", ["g5g6"]),
        {"outcome": "truncated", "moves": ["e2e4"], "winner": chess.WHITE},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return rows


def test_outcomes_are_recomputed_with_rm_perspective_and_cutoffs_are_excluded(tmp_path):
    path = tmp_path / "experience.jsonl"
    write_experience(path)
    before = path.read_bytes()
    examples, metadata = load_value_replay(path, forbidden_groups=set(), max_samples=20)
    assert [example.value for example in examples] == [-1, 1, 1, 0]
    assert metadata["targets"] == {"win": 2, "draw": 1, "loss": 1}
    assert metadata["completed_episodes"] == 3
    assert metadata["skipped_unfinished_episodes"] == 1
    assert metadata["source_sha256"] == hashlib.sha256(before).hexdigest()
    assert path.read_bytes() == before


def test_value_replay_rejects_fabricated_terminal_results_and_excludes_reserved_games(tmp_path):
    from chess_app.rl.mate_positions import symmetry_group

    path = tmp_path / "experience.jsonl"
    rows = write_experience(path)
    examples, metadata = load_value_replay(path, forbidden_groups={symmetry_group(chess.Board())}, max_samples=20)
    assert metadata["excluded_reserved_episodes"] == 1
    assert len(examples) == 2 and all(example.value >= 0 for example in examples)
    rows[0]["winner"] = chess.WHITE
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    with pytest.raises(ValueError, match="terminal result"):
        load_value_replay(path, forbidden_groups=set(), max_samples=20)


def test_conversion_preserves_policy_and_neural_values_ignore_heuristic(tmp_path):
    torch.set_num_threads(1)
    model, _ = load_checkpoint(BUNDLE / "final.pt")
    game = ChessGame(fen="7k/8/8/8/8/8/6Q1/K7 w - - 0 1")
    moves = tuple(move.uci() for move in game.compliant_moves())
    old_policy, old_value = NeuralEvaluator(model).evaluate(game, moves)
    converted = enable_learned_value(model)
    policy, value = NeuralEvaluator(converted).evaluate(game, moves)
    assert policy == pytest.approx(old_policy, abs=1e-7)
    assert old_value != 0 and value == 0
    corrections = torch.tensor([[.2, -.2]])
    result = [combine_knowledge(converted, corrections, torch.tensor([.7]),
                                torch.tensor([[.6, .4]]), torch.tensor([base]))[1]
              for base in (-.99, .99)]
    assert torch.equal(result[0], result[1])
    path = tmp_path / "learned.pt"
    save_checkpoint(path, converted)
    loaded, document = load_checkpoint(path)
    assert isinstance(loaded, LearnedValuePolicyValueNet)
    assert document["schema"]["format"] == "reward-machine-mcts-policy-value-v5"
    assert loaded.value_scale == 1 and loaded.policy_scale == model.policy_scale
    assert NeuralEvaluator(loaded).evaluate(game, moves)[0] == pytest.approx(policy)


def test_value_warmup_reduces_error_without_changing_any_policy_features(tmp_path):
    torch.set_num_threads(1)
    torch.manual_seed(31)
    path = tmp_path / "experience.jsonl"
    write_experience(path)
    examples, _ = load_value_replay(path, forbidden_groups=set(), max_samples=20)
    model = enable_learned_value(EngineKnowledgePolicyValueNet(value_scale=0))
    before = {name: weight.clone() for name, weight in model.state_dict().items()}
    report = warmup_value(model, examples, epochs=40, batch_size=4,
                         learning_rate=.01, device="cpu", seed=3)
    assert report["final_training_mse"] < report["initial_training_mse"]
    assert any(not torch.equal(before[name], weight) for name, weight in model.state_dict().items()
               if name.startswith("value."))
    assert all(torch.equal(before[name], weight) for name, weight in model.state_dict().items()
               if not name.startswith("value."))


@pytest.mark.parametrize("learned", [False, True])
def test_terminal_value_error_reaches_the_head_only_when_enabled(learned):
    from chess_app.mcts.knowledge import knowledge_inputs
    from chess_app.mcts.train import Sample, sample_predictions, optimize
    from chess_app.rl.encoding import encode_move
    from chess_app.rl.observations import encode_observation

    torch.set_num_threads(1)
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    if learned:
        model = enable_learned_value(model)
    game = ChessGame()
    moves = tuple(move.uci() for move in game.compliant_moves())
    policy, base_value, features = knowledge_inputs(game, moves)
    sample = Sample(encode_observation(game.snapshot()),
                    [encode_move(chess.Move.from_uci(move)) for move in moves],
                    policy, 1.0, policy, base_value, features)
    _, values, _, _ = sample_predictions(model, [sample], "cpu")
    (values - 1).square().mean().backward()
    gradient = float(model.value[-1].weight.grad.abs().sum())
    assert (gradient > 0) == learned
    if learned:
        initial = model.value[-1].weight.detach().clone()
        optimize(model, torch.optim.AdamW(model.parameters(), lr=.001), [sample],
                 epochs=1, batch_size=1, device="cpu", rng=random.Random(4))
        assert not torch.equal(initial, model.value[-1].weight)


def test_real_policy_only_bootstrap_converts_and_resumes_with_learned_values(tmp_path):
    from chess_app.mcts.__main__ import main

    torch.set_num_threads(1)
    experience = tmp_path / "experience.jsonl"
    write_experience(experience)
    source_hash = hashlib.sha256((BUNDLE / "final.pt").read_bytes()).hexdigest()
    source = str(BUNDLE / "final.pt")
    output = tmp_path / "policy-value"
    common = ["--suite", str(BUNDLE / "positions.json"), "--curriculum", "mates",
              "--iterations", "1", "--games-per-iteration", "2", "--bootstrap-iterations", "0",
              "--simulations", "2", "--epochs", "1", "--threads", "1", "--max-plies", "4",
              "--device", "cpu", "--inference-device", "cpu"]
    with pytest.raises(SystemExit):
        main(["train", "--resume", source, "--output", str(output), "--learn-value", *common])
    assert not output.exists()
    assert main(["train", "--resume", source, "--output", str(output), "--learn-value",
                 "--value-replay", str(experience), "--value-warmup-epochs", "2", *common]) == 0
    model, checkpoint = load_checkpoint(output / "final.pt")
    assert isinstance(model, LearnedValuePolicyValueNet)
    assert checkpoint["metadata"]["value_evaluator"] == "neural"
    summary = json.loads((output / "summary.json").read_text())
    assert summary["value_learning_enabled"] and summary["value_evaluator"] == "neural"
    assert summary["value_warmup_updates"] == 2 and summary["optimizer_updates"] > 0
    assert not summary["playing_strength_validated"]
    configuration = json.loads((output / "configuration.json").read_text())
    assert configuration["value_replay"]["skipped_unfinished_episodes"] == 1
    continuation = tmp_path / "continued"
    assert main(["train", "--resume", str(output / "final.pt"), "--output", str(continuation), *common]) == 0
    loaded, _ = load_checkpoint(continuation / "final.pt")
    assert isinstance(loaded, LearnedValuePolicyValueNet) and loaded.value_scale == 1
    assert source_hash == hashlib.sha256((BUNDLE / "final.pt").read_bytes()).hexdigest()


def test_comparison_plays_parent_and_heuristic_with_paired_colors(tmp_path):
    from chess_app.mcts.compare import main

    model, document = load_checkpoint(BUNDLE / "final.pt")
    candidate = tmp_path / "candidate.pt"
    save_checkpoint(candidate, enable_learned_value(model), metadata=document["metadata"])
    output = tmp_path / "comparison.json"
    args = ["--candidate", str(candidate), "--parent", str(BUNDLE / "final.pt"),
            "--suite", str(BUNDLE / "positions.json"), "--output", str(output),
            "--games", "2", "--simulations", "1", "--max-plies", "1", "--threads", "1"]
    assert main(args) == 0
    report = json.loads(output.read_text())
    assert report["value_evaluators"] == {"candidate": "neural", "parent": "heuristic"}
    for name in ("parent", "heuristic"):
        matches = report["matches"][name]
        assert matches["summary"]["truncated"] == 2
        assert matches["summary"]["draws"] == 0
        assert [row["color"] for row in matches["episodes"]] == ["white", "black"]
        assert matches["episodes"][0]["opening"] == matches["episodes"][1]["opening"]
    assert not report["playing_strength_validated"]
    with pytest.raises(ValueError, match="already exists"):
        main(args)


def test_conversion_restores_policy_optimizer_but_discards_stale_value_moments(tmp_path):
    from chess_app.mcts.__main__ import main

    torch.set_num_threads(1)
    model, document = load_checkpoint(BUNDLE / "final.pt")
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    # Model a real remote checkpoint with existing Adam moments on both heads.
    model.move_head[-1].bias.grad = torch.ones_like(model.move_head[-1].bias)
    model.value[-1].bias.grad = torch.ones_like(model.value[-1].bias)
    optimizer.step()
    source = tmp_path / "remote-parent.pt"
    save_checkpoint(source, model, optimizer=optimizer, metadata=document["metadata"])
    experience = tmp_path / "experience.jsonl"
    write_experience(experience)
    output = tmp_path / "converted"
    assert main(["train", "--resume", str(source), "--suite", str(BUNDLE / "positions.json"),
                 "--output", str(output), "--learn-value", "--value-replay", str(experience),
                 "--value-warmup-epochs", "1", "--curriculum", "mates", "--iterations", "1",
                 "--games-per-iteration", "2", "--bootstrap-iterations", "0", "--simulations", "1",
                 "--epochs", "1", "--threads", "1", "--max-plies", "4"]) == 0
    restored, checkpoint = load_checkpoint(output / "final.pt")
    updates = json.loads((output / "summary.json").read_text())["optimizer_updates"]
    parameters = list(restored.named_parameters())
    state_ids = checkpoint["optimizer"]["param_groups"][0]["params"]
    states = {name: checkpoint["optimizer"]["state"].get(identifier, {})
              for (name, _), identifier in zip(parameters, state_ids)}
    assert int(states["move_head.2.bias"]["step"]) == 1 + updates
    assert int(states["value.2.bias"]["step"]) == updates
