"""Outcome-trained residual values, preserved checkpoints and honest qualification."""
from dataclasses import replace
import json
import random

import pytest
import torch

from chess_app.mcts.full_game import optimize_policy
from chess_app.mcts.full_game_value import check_values, retain_value_game, spaced_samples
from chess_app.mcts.network import (BlendedValuePolicyValueNet, EngineKnowledgePolicyValueNet,
    BLENDED_VALUE_SCHEMA, NeuralEvaluator, enable_learned_value, load_checkpoint, save_checkpoint, with_value_blend)
from chess_app.mcts.parallel_games import freeze_model, restore_model
from chess_app.mcts.train import sample_predictions


def residual_model():
    torch.set_num_threads(1)
    torch.manual_seed(8)
    return with_value_blend(enable_learned_value(EngineKnowledgePolicyValueNet(value_scale=0)),
                           0., value_parameterization="heuristic_residual")


def test_zero_correction_starts_at_heuristic_but_does_not_earn_gate_credit(tmp_path):
    from test_mcts_full_game_value import completed_game
    model = residual_model()
    samples, _ = completed_game()
    _, predictions, _, _ = sample_predictions(model, samples, "cpu")
    assert predictions.tolist() == pytest.approx([s.base_value for s in samples], abs=1e-6)
    cohort = [{"challenge": "standard", "color": bool(i % 2), "return": -1., "samples": samples}
              for i in range(4)]
    report = check_values(model, cohort, ["standard"], device="cpu", train_games=100, min_dev_games=4)
    assert report["neural_mse"] == pytest.approx(report["heuristic_mse"], abs=1e-6)
    assert not report["gate"]["passed"] and model.value_neural_weight == 0
    assert "neural error must beat heuristic and zero baselines by 0.01" in report["gate"]["reasons"]
    stats = report["prediction_statistics"]
    assert stats["positions"] == 16 and sum(stats["target_counts"].values()) == 16
    assert stats["mean_abs"] > 0 and report["value_parameterization"] == "heuristic_residual"


def test_real_outcome_gradients_are_independent_of_search_blend_and_reduce_training_error():
    from test_mcts_full_game_value import completed_game
    samples, record = completed_game()
    model = residual_model()
    _, before, _, _ = sample_predictions(model, samples, "cpu")
    targets = before.new_tensor([s.value for s in samples])
    before_mse = (before - targets).square().mean().item()
    gradients = []
    for weight in (0., 1.):
        candidate = with_value_blend(model, weight)
        _, prediction, _, _ = sample_predictions(candidate, samples, "cpu")
        (prediction-targets).square().mean().backward()
        gradients.append(candidate.value[-1].weight.grad.clone())
    assert torch.equal(*gradients) and gradients[0].abs().sum() > 0
    pool = {}
    retain_value_game(pool, "standard", samples, record, sampling="uniform_and_tail")
    cutoffs = [replace(s, value=None, target_kind="search_policy_only") for s in samples]
    result = optimize_policy(model, torch.optim.AdamW(model.parameters(), lr=.0001), cutoffs * 1024,
        epochs=8, batch_size=128, device="cpu", rng=random.Random(9), value_games=pool, max_updates=256)
    _, after, _, _ = sample_predictions(model, samples, "cpu")
    assert (after-targets).square().mean().item() < before_mse * .8
    assert result["value_gradient_l2"] > 0 and result["value_observations"] == 32768
    assert sum(result["value_target_counts"].values()) == 32768
    assert model.value_neural_weight == 0 and all(s.value is None for s in cutoffs)


def test_parameterization_survives_worker_checkpoint_and_blend_override(tmp_path):
    from test_mcts_value_blend import position_sample
    model = residual_model()
    game, moves, sample = position_sample()
    with torch.no_grad():
        model.value[-1].bias.fill_(.4)
    learned = with_value_blend(model, .2)
    expected = NeuralEvaluator(learned).evaluate(game, moves)
    restored = restore_model(freeze_model(learned), "cpu")
    assert restored.value_parameterization == "heuristic_residual"
    assert NeuralEvaluator(restored).evaluate(game, moves)[1] == pytest.approx(expected[1])
    path = tmp_path / "residual.pt"
    save_checkpoint(path, restored)
    loaded, document = load_checkpoint(path)
    assert document["model_config"]["value_parameterization"] == "heuristic_residual"
    assert document["schema"]["format"] == "reward-machine-mcts-residual-value-v7"
    assert NeuralEvaluator(loaded).evaluate(game, moves)[1] == pytest.approx(expected[1])
    direct = BlendedValuePolicyValueNet()
    legacy_path = tmp_path / "legacy.pt"
    legacy = dict(document, schema=BLENDED_VALUE_SCHEMA, state_dict=direct.state_dict(),
                  model_config={"value_neural_weight": .25})
    torch.save(legacy, legacy_path)
    assert load_checkpoint(legacy_path)[0].value_parameterization == "direct"
    invalid_path = tmp_path / "missing-formula.pt"
    torch.save(dict(document, model_config={"value_neural_weight": .2}), invalid_path)
    with pytest.raises(ValueError, match="prediction formula"):
        load_checkpoint(invalid_path)


def test_training_tail_mixture_never_changes_uniform_calibration_or_labels():
    from test_mcts_full_game_value import completed_game
    samples, record = completed_game()
    sequence = [replace(samples[i % 4]) for i in range(100)]
    pool = {}
    assert retain_value_game(pool, "standard", sequence, record, sampling="uniform_and_tail")
    selected = pool["standard"][0]
    assert selected[:32] == spaced_samples(sequence) and selected[32:] == sequence[-32:]
    assert len(spaced_samples(sequence)) == 32 and len(selected) == 64
    assert {s.value for s in selected} == {-1., 1.}
    assert not retain_value_game(pool, "standard", sequence, dict(record, outcome="truncated"),
                                 sampling="uniform_and_tail")
    assert len(pool["standard"]) == 1


def test_calibration_minimum_applies_to_every_condition_not_only_total(monkeypatch):
    from test_mcts_full_game_value import completed_game
    samples, _ = completed_game()
    model = residual_model()
    cohort = [{"challenge": name, "color": bool(i % 2), "return": -1., "samples": samples}
              for name, count in (("thin", 2), ("covered", 10)) for i in range(count)]
    monkeypatch.setattr("chess_app.mcts.train.sample_predictions", lambda model, batch, device:
        (None, torch.tensor([s.value for s in batch]), None, None))
    report = check_values(model, cohort, ["thin", "covered"], device="cpu", train_games=100,
                          min_dev_games=12, min_condition_games=4)
    assert report["gate"]["reasons"] == ["insufficient completed development games for thin"]


def test_new_pipeline_recipe_is_bounded_and_retains_strength_requirements():
    from chess_app.mcts.learning_pipeline import plan, settings
    from pathlib import Path
    doc = plan(Path("fixture"))
    assert all(s["seconds"] == 14400 for s in doc["stages"][1:5])
    for scope in ("standard", "core-small", "core"):
        args = settings(scope)
        assert args["CORE_VALUE_PARAMETERIZATION"] == "heuristic_residual"
        assert args["CORE_VALUE_REPLAY_GAMES"] == "128" and args["CORE_GAMES_PER_UPDATE"] == "8"
        assert args["CORE_UPDATES_PER_ROUND"] == "16" and args["CORE_SIMULATIONS"] == "128"
        assert int(args["CORE_CALIBRATION_GAMES"]) > int(args["CORE_CALIBRATION_MINIMUM_GAMES"])
        if scope != "core":
            assert args["CORE_REQUIRE_IMPROVEMENT"] == "1"


def test_residual_trainer_exact_resume_preserves_formula_and_replay(tmp_path, small_protocol):
    # small_protocol is supplied by test_mcts_extensive, imported below.
    from chess_app.mcts.extensive import main
    from chess_app.mcts.extensive_state import load_state
    common, _ = small_protocol
    common += ["--value-parameterization", "heuristic_residual", "--value-replay-sampling", "uniform_and_tail"]
    whole, first, resumed = (tmp_path / name for name in ("whole", "first", "resumed"))
    assert main([*common, "--output", str(whole), "--rounds", "2"]) == 0
    assert main([*common, "--output", str(first), "--rounds", "1"]) == 0
    assert main(["--resume", str(first / "resume.pt"), "--output", str(resumed),
                 "--device", "cpu", "--game-workers", "1", "--threads", "1", "--rounds", "1"]) == 0
    left, _ = load_checkpoint(whole / "final.pt")
    right, _ = load_checkpoint(resumed / "final.pt")
    assert right.value_parameterization == left.value_parameterization == "heuristic_residual"
    assert all(torch.equal(tensor, right.state_dict()[key]) for key, tensor in left.state_dict().items())
    state = load_state(resumed / "resume.pt")
    assert state["settings"]["value_replay_sampling"] == "uniform_and_tail"
    assert json.loads((resumed / "summary.json").read_text())["rl_verified"]


from test_mcts_extensive import small_protocol
