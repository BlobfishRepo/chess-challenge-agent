"""Outcome supervision, game-held-out development, and guarded search values."""
from dataclasses import replace
import json
from pathlib import Path
import random
from types import SimpleNamespace

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.full_game import DEFAULT_VALUE_MANIFEST, load_manifest, optimize_policy
from chess_app.mcts.full_game_value import retain_value_game, gate_decision, check_values


class Foolsmate:
    novelty = None
    novelty_weight = 0

    def __init__(self):
        self.moves = iter(["f2f3", "e7e5", "g2g4", "d8h4"])

    def search(self, *_args, **_kwargs):
        move = next(self.moves)
        return SimpleNamespace(move=move, policy={move: 1.}, seconds=0.,
            value=0., diagnostics={"selected_q": 0.})


def completed_game():
    from chess_app.mcts.train import collect_game
    return collect_game(ChessGame("CHALLENGE()", chess.WHITE), Foolsmate(),
                        max_plies=10, seed=123, knowledge=True, keep_cutoff_policy=True)


def value_model(device="cpu"):
    import torch
    from chess_app.mcts.network import load_checkpoint, enable_learned_value, with_value_blend
    torch.set_num_threads(2)
    parent, _ = load_checkpoint(Path("artifacts/mcts/remote-bootstrap-v1/final.pt"), device=device)
    return with_value_blend(enable_learned_value(parent), 0.)


def test_value_manifest_excludes_forced_failure_and_auxiliary_filters_it():
    from chess_app.mcts.full_game import load_auxiliary, DEFAULT_AUXILIARY
    document, specs = load_manifest(DEFAULT_VALUE_MANIFEST)
    assert len(specs) == 6 and "CH000060" not in {s.name for s in specs}
    assert document["excluded_challenges"][0]["name"] == "CH000060"
    pools, _, info = load_auxiliary(DEFAULT_AUXILIARY, specs)
    assert len(pools) == 4 and "CH000060" not in pools
    assert info["train_roots"] == 480 and sum(info["train_roots_by_challenge"].values()) == 480


def test_value_targets_flip_with_side_to_move_and_cutoffs_never_enter_value_replay():
    samples, record = completed_game()
    assert record["reason"] == "checkmate"
    assert [s.value for s in samples] == [-1., 1., -1., 1.]
    pools = {}
    assert retain_value_game(pools, "standard", samples, record)
    cutoff = {**record, "outcome": "truncated"}
    assert not retain_value_game(pools, "standard", samples, cutoff)
    assert len(pools["standard"]) == 1
    with pytest.raises(ValueError, match="real terminal"):
        retain_value_game(pools, "standard", [replace(samples[0], value=None)], record)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_joint_optimization_updates_value_head_from_completed_games_only(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    model = value_model(device)
    samples, record = completed_game()
    cutoffs = [replace(s, value=None, target_kind="search_policy_only") for s in samples]
    pool = {}
    retain_value_game(pool, "standard", samples, record)
    before = model.value[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
    losses = optimize_policy(model, optimizer, cutoffs, epochs=3, batch_size=4,
        device=device, rng=random.Random(12), value_games=pool)
    assert losses["value_observations"] == 12 and losses["value_loss"] > 0
    assert not torch.equal(before, model.value[-1].weight)
    assert all(s.value is None for s in cutoffs)
    assert model.value_neural_weight == 0.  # Training the head alone never enables search.
    assert next(model.parameters()).device.type == device
    assert all(s["exp_avg"].device.type == device for s in optimizer.state.values() if "exp_avg" in s)
    bad_pool = {"standard": [cutoffs]}
    with pytest.raises(ValueError, match="completed-game"):
        optimize_policy(model, optimizer, samples, epochs=1, batch_size=4, device=device,
                        rng=random.Random(1), value_games=bad_pool)


def good_report():
    return {"games": 24, "decisive_games": 10, "neural_mse": .4,
        "heuristic_mse": .7, "zero_mse": .8, "proposed_blend_mse": .6,
        "by_challenge": {name: {"neural_mse": .4, "heuristic_mse": .7,
                                "colors": {"white": 2, "black": 2}} for name in ["a", "b"]}}


def test_blend_gate_requires_coverage_baseline_improvement_and_resets_after_regression():
    report = good_report()
    decision = lambda r, w=0.: gate_decision(r, ["a", "b"], train_games=30, previous_weight=w)
    assert decision(report)["weight"] == .05
    assert decision(report, .24)["weight"] == .25
    for key, value in [("games", 3), ("decisive_games", 0), ("neural_mse", .9),
                       ("proposed_blend_mse", .8)]:
        rejected = decision({**report, key: value}, .2)
        assert rejected["weight"] == 0 and rejected["reasons"]
    report["by_challenge"]["b"]["colors"] = {"white": 4}
    assert not decision(report)["passed"]
    report = good_report()
    report["by_challenge"]["b"]["neural_mse"] = 1.
    assert decision(report, .2)["weight"] == 0


def test_value_checks_are_inference_only_and_do_not_change_weights():
    torch = pytest.importorskip("torch")
    model = value_model()
    samples, record = completed_game()
    cohort = [{"challenge": "standard", "color": True, "return": -1., "samples": samples}]
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    report = check_values(model, cohort, ["standard"], device="cpu", train_games=50)
    assert report["games"] == 1 and report["zero_mse"] == 1.
    assert report["neural_mse"] == 1.  # Neutral head, before any value updates.
    assert report["gate"]["weight"] == 0 and report["calibration"]
    assert all(torch.equal(before[name], p) for name, p in model.named_parameters())
    empty = check_values(model, [], ["standard"], device="cpu", train_games=50)
    assert empty["neural_mse"] is None and empty["gate"]["weight"] == 0


def test_gate_changes_search_weight_and_checkpoint_restores_it(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    from chess_app.mcts.network import save_checkpoint, load_checkpoint
    model = value_model()
    samples, _ = completed_game()
    cohort = [{"challenge": "standard", "color": bool(i % 2), "return": -1., "samples": samples}
              for i in range(4)]
    # Isolate gate wiring with known predictions; actual gradient updates are
    # covered by the optimizer and full-game integration tests above/below.
    def perfect(_model, batch, device):
        return None, torch.tensor([s.value for s in batch], device=device), None, None
    monkeypatch.setattr("chess_app.mcts.train.sample_predictions", perfect)
    for _ in range(6):
        report = check_values(model, cohort, ["standard"], device="cpu", train_games=30, min_dev_games=4)
        assert report["gate"]["passed"]
    assert model.value_neural_weight == .25
    path = tmp_path / "gated.pt"
    save_checkpoint(path, model)
    restored, _ = load_checkpoint(path)
    assert restored.value_neural_weight == .25
    def bad(_model, batch, device):
        return None, torch.tensor([-s.value for s in batch], device=device), None, None
    monkeypatch.setattr("chess_app.mcts.train.sample_predictions", bad)
    report = check_values(model, cohort, ["standard"], device="cpu", train_games=30, min_dev_games=4)
    assert not report["gate"]["passed"] and model.value_neural_weight == 0


def test_real_value_training_heldout_isolation_checkpoint_and_exports(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from chess_app.mcts.full_game import main
    from chess_app.mcts.network import load_checkpoint, BlendedValuePolicyValueNet
    from chess_app.mcts.reporting import load_run
    import chess_app.mcts.full_game_value as value_module
    import chess_app.mcts.full_game as full_module

    heldout_ids = set()
    collector, optimizer = value_module.collect_validation, full_module.optimize_policy
    def heldout(*args, **kwargs):
        cohort = collector(*args, **kwargs)
        heldout_ids.update(id(s) for g in cohort for s in g["samples"])
        return cohort
    def checked_optimizer(model, opt, samples, **kwargs):
        train_ids = {id(s) for s in samples}
        train_ids.update(id(s) for games in kwargs["value_games"].values() for game in games for s in game)
        assert not train_ids & heldout_ids
        return optimizer(model, opt, samples, **kwargs)
    monkeypatch.setattr(value_module, "collect_validation", heldout)
    monkeypatch.setattr(full_module, "optimize_policy", checked_optimizer)
    run = tmp_path / "value-run"
    main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
          "--learn-value", "--device", "cpu", "--auxiliary-fraction", "0", "--iterations", "3",
          "--games-per-iteration", "2", "--simulations", "2", "--max-plies", "12", "--epochs", "1",
          "--value-validation-games", "2", "--value-validation-seconds", "120", "--seconds", "300", "--export-plots"])
    config = json.loads((run / "configuration.json").read_text())
    summary = json.loads((run / "summary.json").read_text())
    assert config["value_learning_enabled"] and summary["value_observations"] > 0
    assert summary["value_search_weight"] == 0  # Inadequate cohort must not unlock a blend.
    assert heldout_ids and summary["value_validation"]["games"] > 0
    model, _ = load_checkpoint(run / "final.pt")
    assert isinstance(model, BlendedValuePolicyValueNet) and model.value_neural_weight == 0
    assert torch.count_nonzero(model.value[-1].weight) > 0
    train_games = [json.loads(line) for line in (run / "experience.jsonl").read_text().splitlines()]
    dev_games = [json.loads(line) for line in (run / "value-validation/games.jsonl").read_text().splitlines()]
    assert not {g["seed"] for g in train_games} & {g["seed"] for g in dev_games}
    from chess_app.mcts.full_game_value import trajectory_key
    assert not {trajectory_key(g) for g in train_games if g["retained_training_samples"]} & {
        trajectory_key(g) for g in dev_games if g["value_development_eligible"]}
    assert not any(g["challenge"] == "CH000060" for g in train_games + dev_games)
    data = load_run(run)
    assert data["iterations"][-1]["value_mse"] is not None
    assert data["value_validation"]["calibration"]
    for name in ["value", "value_validation", "value_blend", "value_calibration", "policy", "search_q"]:
        for suffix in ["pdf", "png", "svg"]:
            assert (run / "plots/final" / f"{name}.{suffix}").stat().st_size > 1000
    main(["evaluate", "--run", str(run), "--device", "cpu", "--games-per-challenge", "2",
          "--simulations", "1", "--max-plies", "2", "--seconds", "300"])
    result = json.loads((run / "evaluation/results.json").read_text())
    assert result["evaluation_complete"] and len(result["matches"]) == 5
    assert "trained-mcts-heuristic" in result["matches"]
    assert all(m["summary"]["games"] == 12 and m["summary"]["agent_errors"] == 0 for m in result["matches"].values())
    assert len(load_run(run)["evaluations"]) == 30

    # Alternate evaluation must use the requested snapshot (including its saved
    # blend), isolate figures from the endpoint results, and preserve old files.
    from chess_app.mcts.network import save_checkpoint, with_value_blend
    from chess_app.mcts.full_game import sha256
    candidate = run / "iteration-0727.pt"
    save_checkpoint(candidate, with_value_blend(model, .1), metadata={"iteration": 727})
    initial_hash = sha256(run / "initial.pt")
    final_hash = sha256(run / "final.pt")
    endpoint_hash = sha256(run / "evaluation/results.json")
    output = run / "evaluation-0727"
    command = ["evaluate", "--run", str(run), "--checkpoint", candidate.name,
               "--output", str(output), "--seed", "2030112001", "--device", "cpu",
               "--games-per-challenge", "2", "--simulations", "1", "--max-plies", "2", "--seconds", "300"]
    main(command)
    alternate = json.loads((output / "results.json").read_text())
    assert alternate["evaluation_complete"]
    assert alternate["candidate_checkpoint_sha256"] == sha256(candidate) != final_hash
    assert alternate["value_search_weights"]["trained-mcts"] == .1
    assert alternate["value_search_weights"]["trained-mcts-heuristic"] == 0
    assert "exploratory" in alternate["evaluation_role"]
    assert "iteration-0727.pt" in (output / "RESULTS.md").read_text()
    assert sha256(run / "initial.pt") == initial_hash
    assert sha256(run / "final.pt") == final_hash
    assert sha256(run / "evaluation/results.json") == endpoint_hash
    assert len(load_run(run)["evaluations"]) == 30
    isolated = load_run(run, [output / "results.json"], include_default_evaluation=False)
    assert len(isolated["evaluations"]) == 30
    exported = json.loads((output / "plots/metrics.json").read_text())
    assert len(exported["evaluations"]) == 30
    assert (output / "plots/evaluation.pdf").stat().st_size > 1000
    with pytest.raises(FileExistsError, match="never overwritten"):
        main(command)


def test_cutoff_only_run_saves_but_does_not_claim_value_training(tmp_path):
    pytest.importorskip("torch")
    from chess_app.mcts.full_game import main
    run = tmp_path / "all-cutoffs"
    with pytest.raises(ValueError, match="No completed-game value update"):
        main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
              "--learn-value", "--device", "cpu", "--auxiliary-fraction", "0", "--iterations", "1",
              "--simulations", "1", "--max-plies", "1", "--epochs", "1", "--seconds", "120",
              "--value-validation-games", "2", "--value-validation-seconds", "60"])
    summary = json.loads((run / "summary.json").read_text())
    assert summary["value_observations"] == 0 and summary["value_search_weight"] == 0
    assert (run / "final.pt").exists()


@pytest.mark.parametrize("seed", [11, 20])
def test_final_evaluation_rejects_training_or_development_seed_overlap(tmp_path, seed):
    from chess_app.mcts.full_game import main
    manifest = json.loads(DEFAULT_VALUE_MANIFEST.read_text())
    (tmp_path / "configuration.json").write_text(json.dumps({
        "profile": "full-starting-board-policy-value-v2", "manifest": manifest,
        "value_learning_enabled": True, "arguments": {"seed": 10},
        "value_protocol": {"validation_seed": 20, "validation_games_per_condition": 2}}))
    (tmp_path / "summary.json").write_text(json.dumps({"attempts": 3}))
    with pytest.raises(ValueError, match="seeds overlap"):
        main(["evaluate", "--run", str(tmp_path), "--seed", str(seed)])
    assert not (tmp_path / "evaluation").exists()


@pytest.mark.parametrize("extra, message", [
    (["--checkpoint", "iteration-0727.pt"], "requires --output"),
    (["--checkpoint", "iteration-0727.pt", "--output", "unused", "--seed", "50"],
     "overlap the original endpoint"),
])
def test_alternate_evaluation_requires_isolation_and_fresh_seeds(tmp_path, extra, message):
    from chess_app.mcts.full_game import main
    (tmp_path / "configuration.json").write_text(json.dumps({
        "profile": "full-starting-board-policy-value-v2",
        "manifest": {"challenges": [], "include_standard_chess": True},
        "value_learning_enabled": True, "arguments": {"seed": 10},
        "value_protocol": {"validation_seed": 20, "validation_games_per_condition": 2,
                           "evaluation_seed": 50}}))
    (tmp_path / "summary.json").write_text(json.dumps({"attempts": 3}))
    with pytest.raises(ValueError, match=message):
        main(["evaluate", "--run", str(tmp_path), *extra])
    assert not (tmp_path / "evaluation").exists()
