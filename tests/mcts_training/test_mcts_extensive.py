"""Core hybrid correctness, actual RL, exact continuation, and development controls."""
from dataclasses import replace
import json
from pathlib import Path

import chess
import pytest

torch = pytest.importorskip("torch")

from chess_app.core import ChessGame
from chess_app.mcts_training import extensive
from chess_app.mcts_training.extensive_monitor import StopMonitor
from chess_app.mcts_training.extensive_state import load_state
from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, load_checkpoint, save_checkpoint
from chess_app.mcts_training.search import HeuristicEvaluator, MCTSAgent, SearchConfig
from chess_app.mcts_training.tactical import refine_value
from chess_app.rl.challenges import ChallengeSpec


def test_balanced_weighted_core_cycle():
    specs = tuple(ChallengeSpec(f"rule-{i}", "CHALLENGE(FORBID(CAPTURE(T)))") for i in range(50))
    specs += (ChallengeSpec("standard", "CHALLENGE()"),)
    scheduled = [extensive.weighted_schedule(index, specs) for index in range(150)]
    assert sum(not spec.rules for spec, _ in scheduled) == 50
    assert {(spec.name, color) for spec, color in scheduled if spec.rules} == {
        (spec.name, color) for spec in specs if spec.rules for color in (True, False)}


def test_alpha_beta_preserves_state_and_never_replaces_a_partial_depth():
    game = ChessGame("CHALLENGE()", True, "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1")
    before = game.snapshot()
    value, stats = refine_value(game, HeuristicEvaluator(), -.25, depth=2, nodes=512, seconds=10)
    assert value == 1 and stats["ab_completed_depth"] >= 1
    assert game.snapshot() == before
    value, stats = refine_value(game, HeuristicEvaluator(), -.25, depth=2, nodes=1, seconds=10)
    assert value == -.25 and stats["ab_completed_depth"] == 0
    assert game.snapshot() == before


def test_hybrid_respects_temporal_history_and_visit_accounting():
    game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),EQ(MOD(PLAYER_TURN_NUMBER(T),2),0),"
                     "DEFINED(PREVIOUS_TURN(T,SELF)),NEQ(FROM(T),TO(PREVIOUS_TURN(T,SELF))))))", True)
    game.submit_move("g1f3")
    game.submit_move("e7e5")
    before = game.snapshot()
    result = MCTSAgent(SearchConfig(simulations=3, ab_depth=2, ab_nodes=64, ab_seconds=2), seed=1).search(game)
    assert chess.Move.from_uci(result.move).from_square == chess.F3
    assert result.diagnostics["ab_leaf_calls"] > 0
    assert result.diagnostics["ab_nodes"] > 0
    assert result.diagnostics["ab_completed_iterations"] > 0
    assert sum(result.visits.values()) == result.simulations == 3
    assert sum(result.policy.values()) == pytest.approx(1.)
    assert game.snapshot() == before
    timed = MCTSAgent(SearchConfig(simulations=100, move_seconds=1e-9), seed=1).search(game)
    assert timed.simulations == sum(timed.visits.values()) == 1


def test_core_hybrid_supports_every_registered_condition_without_specialized_backend():
    from chess_app.mcts_training.datasets import load_datasets, split_specs
    document = load_datasets(["Core"])
    config = SearchConfig(simulations=1, ab_depth=1, ab_nodes=1, ab_seconds=.001)
    for split in ("train", "validation", "test"):
        for spec in split_specs(document, split):
            for color in (True, False):
                game = ChessGame(spec.challenge, color)
                result = MCTSAgent(config, seed=1).search(game)
                assert result.move in {move.uci() for move in game.compliant_moves()}


def test_monitor_coverage_burn_in_learning_rate_reduction_and_stop_persist():
    monitor = StopMonitor(burn_in=100, loss_patience=2, strength_patience=2)
    monitor.loss_check({"adequate": True, "loss": 1.}, 0)
    assert monitor.loss_check({"adequate": True, "loss": 2.}, 10)["action"] == "continue"
    assert monitor.loss_check({"adequate": False, "loss": 2.}, 100)["action"] == "insufficient_loss_coverage"
    monitor.loss_check({"adequate": True, "loss": 1.3}, 100)
    assert monitor.loss_check({"adequate": True, "loss": 1.3}, 110)["action"] == "halve_learning_rate"
    resumed = StopMonitor(burn_in=100, loss_patience=2, strength_patience=2,
                          state=json.loads(json.dumps(monitor.state)))
    resumed.loss_check({"adequate": True, "loss": 1.3}, 120)
    assert resumed.loss_check({"adequate": True, "loss": 1.3}, 130)["action"] == "stop"
    assert resumed.state["stop_reason"] == "persistent_development_loss_regression"
    strength = StopMonitor(burn_in=100, strength_patience=2)
    baseline = {"adequate": True, "score": .6, "ordinary_score": .7}
    assert strength.strength_check(baseline, 0)["new_best"]
    assert not strength.strength_check(baseline | {"adequate": False}, 100)["new_best"]
    assert strength.state["strength_bad_checks"] == 0
    assert not strength.strength_check(baseline | {"score": .8, "ordinary_score": .5}, 110)["new_best"]
    assert strength.strength_check(baseline, 120)["action"] == "stop"


@pytest.fixture
def small_protocol(tmp_path, monkeypatch):
    torch.set_num_threads(1)
    parent = tmp_path / "parent.pt"
    save_checkpoint(parent, EngineKnowledgePolicyValueNet(value_scale=0))
    rule = lambda deadline: f"CHALLENGE(WITHIN({deadline},AND(EQ(ACTOR(T),SELF),CASTLE(T))))"
    document = {"schema": "registry-full-game-v1", "datasets": [{"dataset_id": "fixture"}],
        "include_standard_chess": True, "splits": {split: [{"name": f"CH{index:06d}", "grammar": rule(index+2)}]
            for index, split in enumerate(("train", "validation", "test"), 1)}}
    monkeypatch.setattr(extensive, "load_datasets", lambda *_: document)
    # Trainer tests use a controlled, genuinely terminal synthetic cohort.
    # Full starting-board collection/retries are verified independently below.
    def cohort(model, specs, config, args, output, budget, collector):
        from chess_app.mcts_training.train import collect_game
        from chess_app.mcts_training.network import NeuralEvaluator
        rows = []
        for spec in specs:
            for color in (True, False):
                fen = ("7k/5Q2/6K1/8/8/8/8/8 w - - 0 1" if color else
                       "8/8/8/8/8/6k1/5q2/7K b - - 0 1") if not spec.rules else None
                game = ChessGame(spec.challenge, color, fen)
                samples, record = collect_game(game, MCTSAgent(config, NeuralEvaluator(model, device=args.device)),
                    max_plies=4, seed=100 + len(rows), max_seconds=30, progress=False, knowledge=True)
                assert record["outcome"] == "completed"
                rows.append({"challenge": spec.name, "color": color, "challenged_color": color,
                    "seed": 100 + len(rows), "moves": record["moves"],
                    "return": record["reward_diagnostics"]["terminal_return"], "samples": samples})
        return rows
    monkeypatch.setattr(extensive, "collect_value_cohort", cohort)
    common = ["--parent", str(parent), "--device", "cpu", "--threads", "1", "--game-workers", "1",
        "--games-per-update", "6", "--simulations", "1", "--minimum-policy-visits", "1", "--move-seconds", "0",
        "--max-plies", "4", "--epochs", "1", "--seconds", "240", "--value-validation-seconds", "60",
        "--value-validation-game-seconds", "60", "--probe-every-seconds", "0", "--loss-every-games", "2",
        "--minimum-free-gb", "0", "--minimum-dev-games", "4", "--ab-seconds", ".001", "--ab-nodes", "1",
        "--value-gate-source", "validation"]
    return common, document


def test_actual_policy_value_rl_and_exact_resume(tmp_path, small_protocol):
    common, _ = small_protocol
    uninterrupted, first, resumed = (tmp_path / name for name in ("whole", "first", "resumed"))
    assert extensive.main([*common, "--output", str(uninterrupted), "--rounds", "2"]) == 0
    assert extensive.main([*common, "--output", str(first), "--rounds", "1"]) == 0
    assert extensive.main(["--resume", str(first / "resume.pt"), "--output", str(resumed), "--rounds", "1",
                           "--device", "cpu", "--game-workers", "1", "--threads", "1"]) == 0
    whole_model, _ = load_checkpoint(uninterrupted / "final.pt")
    resumed_model, _ = load_checkpoint(resumed / "final.pt")
    assert all(torch.equal(value, resumed_model.state_dict()[key]) for key, value in whole_model.state_dict().items())
    whole, restored = load_state(uninterrupted / "resume.pt"), load_state(resumed / "resume.pt")
    assert whole["attempts"] == restored["attempts"] == 12
    assert whole["python_rng"] == restored["python_rng"]
    assert torch.equal(whole["torch_rng"], restored["torch_rng"])
    assert whole["monitor"] == restored["monitor"]
    assert len(whole["replay"]) == len(restored["replay"])
    assert {key: len(value) for key, value in whole["value_games"].items()} == {
        key: len(value) for key, value in restored["value_games"].items()}
    assert len(whole["cohort"]) == len(restored["cohort"])
    summary = json.loads((resumed / "summary.json").read_text())
    assert summary["rl_verified"] and summary["value_observations"] > 0
    assert summary["head_change_l2"]["policy_head"] > 0 and summary["head_change_l2"]["value_head"] > 0
    assert len(list(resumed.glob("iteration-*.json"))) == 2
    from chess_app.mcts_training.full_game import main as evaluate_main
    with pytest.raises(ValueError, match="overlap playing development"):
        evaluate_main(["evaluate", "--run", str(resumed), "--seed", "2028311902", "--device", "cpu", "--seconds", "1"])
    assert not (resumed / "evaluation").exists()
    with pytest.raises(ValueError, match="cannot change learning_rate"):
        extensive.main(["--resume", str(first / "resume.pt"), "--output", str(tmp_path / "bad"),
                        "--learning-rate", ".01", "--device", "cpu"])


def test_curriculum_replay_exact_resume_and_modified_manifest_rejection(tmp_path, small_protocol):
    from chess_app.mcts_training.engine_teacher import board_group
    common, _ = small_protocol
    board = chess.Board()
    history = ["f2f3", "e7e5", "g2g4"]
    for move in history:
        board.push_uci(move)
    manifest = tmp_path / "curriculum.json"
    manifest.write_text(json.dumps({"positions_index": [{"split": "train", "source": "stockfish_standard_chess",
        "grammar": "CHALLENGE()", "initial_fen": chess.STARTING_FEN, "history": history,
        "board_group": board_group(board)}]}))
    common = [*common, "--curriculum-manifest", str(manifest), "--value-parameterization", "heuristic_residual"]
    whole, first, resumed = (tmp_path / name for name in ("curriculum-whole", "curriculum-first", "curriculum-resumed"))
    assert extensive.main([*common, "--output", str(whole), "--rounds", "2"]) == 0
    assert extensive.main([*common, "--output", str(first), "--rounds", "1"]) == 0
    runtime = ["--device", "cpu", "--game-workers", "1", "--threads", "1", "--rounds", "1"]
    assert extensive.main(["--resume", str(first / "resume.pt"), "--output", str(resumed), *runtime]) == 0
    a, b = load_state(whole / "resume.pt"), load_state(resumed / "resume.pt")
    assert a["curriculum_sha256"] == b["curriculum_sha256"]
    whole_model, _ = load_checkpoint(whole / "final.pt")
    resumed_model, _ = load_checkpoint(resumed / "final.pt")
    assert all(torch.equal(value, resumed_model.state_dict()[key]) for key, value in whole_model.state_dict().items())
    rows = [json.loads(line) for line in (whole / "experience.jsonl").read_text().splitlines()]
    assert any(row["training_start_ply"] == 3 and row["task_type"] == "reachable_position_rl" for row in rows)
    manifest.write_text(manifest.read_text()+"\n")
    with pytest.raises(ValueError, match="Curriculum input changed"):
        extensive.main(["--resume", str(first / "resume.pt"), "--output", str(tmp_path / "changed"), *runtime])


def test_parallel_hybrid_rl_and_exports(tmp_path, small_protocol):
    from chess_app.mcts_training.extensive_reporting import export, read_data, page
    common, _ = small_protocol
    output = tmp_path / "hybrid"
    assert extensive.main([*common, "--output", str(output), "--variant", "hybrid", "--rounds", "1",
                           "--game-workers", "2", "--value-parameterization", "heuristic_residual",
                           "--value-replay-sampling", "uniform_and_tail"]) == 0
    data = read_data(output)
    assert data["summary"]["rl_verified"]
    assert data["configuration"]["search"]["ab_depth"] == 2
    assert data["configuration"]["value_protocol"]["parameterization"] == "heuristic_residual"
    assert data["rounds"][0]["value_gradient_l2"] > 0
    assert data["rounds"][0]["value_observations"] > 0
    games = [json.loads(line) for line in (output / "experience.jsonl").read_text().splitlines()]
    assert all(game["source"] == "self_play_outcome_rl" for game in games)
    assert all(game["reward_diagnostics"]["terminal_return"] is None for game in games if game["outcome"] == "truncated")
    export(output, output / "figures")
    assert (output / "figures/training_value.svg").is_file()
    assert (output / "figures/value_signal.svg").is_file()
    assert (output / "figures/rounds.csv").is_file()
    assert "Stopping decisions" in page(data)
    with pytest.raises(FileExistsError):
        export(output, output / "figures")


def test_resume_rejects_changed_registry_and_sources(tmp_path, small_protocol, monkeypatch):
    common, document = small_protocol
    output = tmp_path / "original"
    extensive.main([*common, "--output", str(output), "--rounds", "1"])
    monkeypatch.setattr(extensive, "source_hashes", lambda: {"changed": "source"})
    with pytest.raises(ValueError, match="schedule or training source changed"):
        extensive.main(["--resume", str(output / "resume.pt"), "--output", str(tmp_path / "bad-source"), "--device", "cpu"])


def test_optimizer_failure_preserves_last_committed_resume(tmp_path, small_protocol, monkeypatch):
    common, _ = small_protocol
    output = tmp_path / "failure"

    def fail(model, optimizer, *_args, **_kwargs):
        with torch.no_grad():
            model.value[-1].bias.add_(1.)
        raise RuntimeError("injected partial optimizer failure")

    monkeypatch.setattr(extensive, "optimize_policy", fail)
    with pytest.raises(RuntimeError, match="partial optimizer"):
        extensive.main([*common, "--output", str(output), "--rounds", "1"])
    saved = load_state(output / "resume.pt")
    assert saved["iteration"] == saved["attempts"] == saved["optimizer_updates"] == 0
    assert (output / "error.json").is_file()


def test_playing_checks_do_not_modify_weights_or_create_training_samples(tmp_path, small_protocol):
    from types import SimpleNamespace
    from chess_app.mcts_training.extensive_monitor import playing_probe
    from chess_app.mcts_training.datasets import split_specs
    from chess_app.mcts_training.run_budget import RunBudget
    common, document = small_protocol
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    before = {key: value.clone() for key, value in model.state_dict().items()}
    args = SimpleNamespace(device="cpu", max_plies=4, probe_seconds=30, probe_simulations=1,
        probe_move_seconds=.01, probe_games=2, ordinary_probe_games=2, probe_game_seconds=2,
        max_probe_cutoff_fraction=.2)
    report = playing_probe(model, model, split_specs(document, "validation"), SearchConfig(simulations=1),
        args, tmp_path, 0, RunBudget(60), seed=2028111902)
    assert report["planned"] == report["played"] == 8
    assert not report["adequate"] and report["training_samples"] == 0
    assert all(torch.equal(value, model.state_dict()[key]) for key, value in before.items())


def test_live_dashboard_is_loopback_read_only_and_handles_startup(tmp_path):
    from threading import Thread
    import urllib.error
    import urllib.request
    from chess_app.mcts_training.extensive_reporting import server
    from chess_app.mcts_training.extensive_state import atomic_json
    atomic_json(tmp_path / "progress.json", {"phase": "collecting_training_games", "attempts": 4})
    with server(tmp_path, 0) as dashboard:
        thread = Thread(target=dashboard.serve_forever, daemon=True)
        thread.start()
        try:
            assert dashboard.server_address[0] == "127.0.0.1"
            base = f"http://127.0.0.1:{dashboard.server_port}"
            with urllib.request.urlopen(base + "/data.json") as response:
                assert json.loads(response.read())["progress"]["attempts"] == 4
            with urllib.request.urlopen(base) as response:
                assert b"Waiting for sufficiently covered measurements" in response.read()
            with pytest.raises(urllib.error.HTTPError) as error:
                urllib.request.urlopen(urllib.request.Request(base, data=b"change", method="POST"))
            assert error.value.code == 501
            assert json.loads((tmp_path / "progress.json").read_text())["attempts"] == 4
        finally:
            dashboard.shutdown()
            thread.join(timeout=5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires an allocated CUDA GPU")
@pytest.mark.parametrize("variant", ["mcts", "hybrid"])
def test_cuda_eight_worker_rl_and_plot_exports(tmp_path, small_protocol, variant):
    from types import SimpleNamespace
    from chess_app.mcts_training.extensive_monitor import playing_probe
    from chess_app.mcts_training.run_budget import RunBudget
    from chess_app.mcts_training.parallel_games import GameCollector
    from chess_app.mcts_training.value_feedback import calibrate_values
    pytest.importorskip("matplotlib")
    common, _ = small_protocol
    output = tmp_path / variant
    assert extensive.main([*common, "--output", str(output), "--device", "cuda", "--game-workers", "8",
        "--games-per-update", "8", "--variant", variant, "--rounds", "1", "--export-plots",
        "--value-parameterization", "heuristic_residual", "--value-replay-sampling", "uniform_and_tail"]) == 0
    model, _ = load_checkpoint(output / "final.pt", device="cuda")
    assert all(parameter.device.type == "cuda" for parameter in model.parameters())
    assert model.value_parameterization == "heuristic_residual"
    assert (output / "plots/final/training_value.pdf").stat().st_size > 1000
    assert json.loads((output / "summary.json").read_text())["rl_verified"]
    args = SimpleNamespace(device="cuda", game_workers=8, probe_seconds=120, probe_simulations=1,
        probe_move_seconds=0, probe_games=2, ordinary_probe_games=2, probe_game_seconds=30,
        development_max_plies=8, max_plies=8, max_probe_cutoff_fraction=.2)
    spec = ChallengeSpec("deadline", "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))")
    config = SearchConfig(simulations=1, ab_depth=2 if variant == "hybrid" else 0,
                          ab_nodes=1, ab_seconds=.001)
    args.calibration_games, args.calibration_attempts = 2, 2
    args.calibration_seconds, args.calibration_seed, args.calibration_minimum_games = 120, 3000, 2
    args.value_validation_game_seconds = 30
    state = {"attempts": 64, "value_train_games": 32, "replay": [], "value_games": {}}
    with GameCollector(8) as collector:
        report = playing_probe(model, model, (spec,), config, args,
            output, 0, RunBudget(180), seed=1000, collector=collector)
        calibration = calibrate_values(model, (spec,), args, output, RunBudget(180), collector, state, config)
    assert report["adequate"] and report["played"] == report["planned"] == 4
    assert calibration["games"] == 2 and state["heldout_trajectory_hashes"]
    assert calibration["optimization_samples"] == 0 and state["replay"] == [] and state["value_games"] == {}


def test_missing_cohort_fails_before_optimization(tmp_path, small_protocol, monkeypatch):
    common, _ = small_protocol
    monkeypatch.setattr(extensive, "collect_value_cohort", lambda *a, **k: [])
    monkeypatch.setattr(extensive, "optimize_policy", lambda *a, **k: pytest.fail("optimizer must not run"))
    output = tmp_path / "unready"
    with pytest.raises(RuntimeError, match="Development readiness failed"):
        extensive.main([*common, "--output", str(output), "--rounds", "1"])
    assert json.loads((output / "error.json").read_text())["attempts"] == 0
    assert not (output / "resume.pt").exists()
    assert not list(output.glob("iteration-*.json"))


@pytest.mark.parametrize("interrupted", [False, True])
def test_inadequate_initial_playing_check_fails_before_optimization(tmp_path, small_protocol, monkeypatch, interrupted):
    common, _ = small_protocol
    if interrupted:
        original = extensive.collect_value_cohort
        def stopped_cohort(*args, **kwargs):
            rows = original(*args, **kwargs)
            args[5].signal = 15
            return rows
        monkeypatch.setattr(extensive, "collect_value_cohort", stopped_cohort)
    monkeypatch.setattr(extensive, "playing_probe", lambda *a, **k: {
        "adequate": False, "score": .2, "ordinary_score": .1, "planned": 8, "played": 8})
    monkeypatch.setattr(extensive, "optimize_policy", lambda *a, **k: pytest.fail("optimizer must not run"))
    output = tmp_path / "bad-playing"
    with pytest.raises(RuntimeError, match="initial playing coverage"):
        extensive.main([*common, "--output", str(output), "--probe-every-seconds", "600", "--rounds", "1"])
    assert json.loads((output / "error.json").read_text())["attempts"] == 0
    assert not (output / "resume.pt").exists()


def test_warm_start_readiness_preserves_weights_then_resumes_training(tmp_path, small_protocol, monkeypatch):
    import importlib.util
    common, _ = small_protocol
    source = tmp_path / "source"
    extensive.main([*common, "--output", str(source), "--rounds", "1"])
    checkpoint = source / "final.pt"
    original, _ = load_checkpoint(checkpoint)
    monkeypatch.setattr(extensive, "playing_probe", lambda *a, **k: {
        "adequate": True, "score": .5, "ordinary_score": .5, "challenge_score": .5,
        "planned": 8, "played": 8, "cells": []})
    output = tmp_path / "ready"
    export_flags = ["--export-plots"] if importlib.util.find_spec("matplotlib") is not None else []
    assert extensive.main([*common[2:], "--warm-start", str(checkpoint), "--output", str(output),
        "--readiness-only", "--probe-every-seconds", "600", *export_flags]) == 0
    ready = load_state(output / "resume.pt")
    prepared, _ = load_checkpoint(output / "initial.pt")
    assert all(torch.equal(v, prepared.state_dict()[k]) for k, v in original.state_dict().items())
    assert ready["attempts"] == ready["optimizer_updates"] == ready["iteration"] == 0
    assert ready["replay"] == [] and ready["optimizer"]["state"] == {}
    assert ready["startup_ready"] and ready["warm_start"]["sha256"]
    assert prepared.value_neural_weight == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["stop_reason"] == "readiness_check_complete" and not summary["rl_verified"]
    if export_flags:
        assert (output / "plots/final/training_value.pdf").stat().st_size > 1000
    resumed = tmp_path / "after-readiness"
    assert extensive.main(["--resume", str(output / "resume.pt"), "--output", str(resumed),
        "--rounds", "1", "--device", "cpu", "--game-workers", "1", "--threads", "1"]) == 0
    assert json.loads((resumed / "summary.json").read_text())["rl_verified"]


def test_repeated_inadequate_checks_stop_without_consuming_strength_patience():
    monitor = StopMonitor(max_inadequate_probes=2)
    good = {"adequate": True, "score": .5, "ordinary_score": .5}
    monitor.strength_check(good, 0)
    monitor.strength_check({"adequate": False, "stage_interrupted": True}, 99)
    assert monitor.state["coverage_bad_checks"] == 0
    monitor.strength_check({"adequate": False}, 100)
    monitor.strength_check(good, 101)
    assert monitor.state["coverage_bad_checks"] == 0
    monitor.strength_check({"adequate": False}, 102)
    restored = StopMonitor(max_inadequate_probes=2, state=json.loads(json.dumps(monitor.state)))
    restored.strength_check({"adequate": False}, 103)
    assert restored.state["stop_reason"] == "development_playing_coverage_unavailable"
    assert restored.state["strength_bad_checks"] == 0


def test_cohort_retries_only_missing_slots_and_keeps_cutoffs_unlabeled(tmp_path):
    from types import SimpleNamespace
    from chess_app.mcts_training.extensive_monitor import collect_value_cohort
    from chess_app.mcts_training.parallel_games import GameCollector
    from chess_app.mcts_training.run_budget import RunBudget
    spec = ChallengeSpec("deadline", "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))")
    args = SimpleNamespace(device="cpu", value_validation_seconds=60, value_validation_games=2,
        value_validation_attempts=2, value_validation_seed=1000, development_max_plies=8,
        value_validation_game_seconds=30)
    torch.set_num_threads(1)
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    submitted = []
    with GameCollector(1) as actual:
        class FirstCutoff:
            def collect(self, model, config, jobs, **options):
                for job in jobs:
                    submitted.append(job.seed)
                    selected = dict(options, max_plies=1 if job.seed == 1000 else 8)
                    yield from actual.collect(model, config, [job], **selected)
        cohort = collect_value_cohort(model, (spec,), SearchConfig(simulations=1), args,
            tmp_path, RunBudget(60), FirstCutoff())
    assert submitted == [1000, 1002, 1001]
    assert len(cohort) == 2 and {g["color"] for g in cohort} == {True, False}
    assert all(s.value in (-1, 0, 1) for g in cohort for s in g["samples"])
    rows = [json.loads(line) for line in (tmp_path / "value-validation/games.jsonl").read_text().splitlines()]
    assert rows[0]["outcome"] == "truncated" and not rows[0]["value_development_eligible"]
    assert rows[0]["reward_diagnostics"]["terminal_return"] is None
    assert json.loads((tmp_path / "value-validation/cohort.json").read_text())["missing_slots"] == []


@pytest.mark.parametrize("workers", [1, 2])
def test_actual_parallel_playing_pairs_have_complete_coverage_without_mutation(tmp_path, workers):
    from types import SimpleNamespace
    from chess_app.mcts_training.extensive_monitor import playing_probe
    from chess_app.mcts_training.run_budget import RunBudget
    spec = ChallengeSpec("deadline", "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))")
    args = SimpleNamespace(device="cpu", game_workers=workers, probe_seconds=60, probe_simulations=1,
        probe_move_seconds=0, probe_games=2, ordinary_probe_games=2, probe_game_seconds=30,
        development_max_plies=8, max_plies=8, max_probe_cutoff_fraction=.2)
    torch.set_num_threads(1)
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    report = playing_probe(model, model, (spec,), SearchConfig(simulations=1), args,
        tmp_path, 0, RunBudget(120), seed=1000)
    assert report["adequate"] and report["played"] == report["planned"] == 4
    assert report["training_samples"] == 0 and report["game_workers"] == workers
    assert all(c["cutoffs"] == 0 and not c["inadequate_reasons"] for c in report["cells"])
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before.items())
    assert json.loads((tmp_path / "development/probe-0000/progress.json").read_text())["complete"]


def test_retry_seed_ranges_are_excluded_from_final_evaluation(tmp_path, small_protocol):
    from chess_app.mcts_training.full_game import main as evaluate_main
    common, _ = small_protocol
    output = tmp_path / "retry-seeds"
    extensive.main([*common, "--output", str(output), "--rounds", "1"])
    with pytest.raises(ValueError, match="overlap training or value development"):
        evaluate_main(["evaluate", "--run", str(output), "--seed", str(2027311902 + 5),
            "--device", "cpu", "--seconds", "1"])
    assert not (output / "evaluation").exists()


def test_diagnostic_command_reports_gates_and_cutoff_cells(tmp_path, capsys):
    from chess_app.mcts_training.extensive_reporting import main
    from chess_app.mcts_training.extensive_state import atomic_json
    atomic_json(tmp_path / "progress.json", {"phase": "stopped", "value_gate": {"passed": False},
        "probes": [{"index": 0, "planned": 4, "played": 4, "adequate": False, "score": .25,
                    "cells": [{"adequate": False, "cutoff_reasons": {"time_limit": 1}}]}]})
    assert main(["--run", str(tmp_path), "--diagnose"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["progress"]["value_gate"]["passed"] is False
    assert result["latest_value_gate"] == {"passed": False}
    assert result["latest_inadequate_cells"][0]["cutoff_reasons"] == {"time_limit": 1}


def test_calibration_gate_health_stop_and_final_eval_seed_isolation(tmp_path, small_protocol, monkeypatch):
    common, _ = small_protocol
    # Isolate the gate health guard; actual playing collection is covered above.
    monkeypatch.setattr(extensive, "playing_probe", lambda *a, **k: {
        "adequate": True, "score": 0., "ordinary_score": 0., "planned": 4, "played": 4})
    output = tmp_path / "closed-calibration"
    code = extensive.main([*common, "--output", str(output), "--rounds", "3",
        "--value-gate-source", "calibration", "--calibration-every-games", "6", "--calibration-games", "2",
        "--calibration-attempts", "1", "--calibration-seconds", "30", "--calibration-minimum-games", "2",
        "--max-games-without-neural-value", "6", "--require-learning-improvement", "--probe-every-seconds", "600"])
    assert code == 3
    summary = json.loads((output / "summary.json").read_text())
    assert summary["attempts"] == 6 and summary["stop_reason"] == "learned_value_gate_persistently_closed"
    assert summary["rl_verified"] and not summary["learning_evidence"]["passed"]
    state = load_state(output / "resume.pt")
    assert state["calibration_index"] == 1 and state["no_neural_value_games"] == 6
    assert not set(state["training_trajectory_hashes"]) & set(state["heldout_trajectory_hashes"])
    from chess_app.mcts_training.full_game import main as evaluate_main
    with pytest.raises(ValueError, match="overlap value calibration"):
        evaluate_main(["evaluate", "--run", str(output), "--seed", "2066111902", "--device", "cpu", "--seconds", "1"])
    assert not (output / "evaluation").exists()


def test_learning_qualification_refuses_disabled_playing_checks(tmp_path, small_protocol):
    common, _ = small_protocol
    output = tmp_path / "disabled-playing"
    with pytest.raises(ValueError, match="requires playing checks enabled"):
        extensive.main([*common, "--output", str(output), "--require-learning-improvement"])
    assert not output.exists()


def test_calibration_exact_resume_keeps_gate_replay_and_counters(tmp_path, small_protocol):
    common, _ = small_protocol
    settings = [*common, "--value-gate-source", "calibration", "--calibration-every-games", "6",
        "--calibration-games", "2", "--calibration-attempts", "1", "--calibration-seconds", "30",
        "--calibration-minimum-games", "2",
        "--development-max-plies", "8"]
    whole, first, resumed = (tmp_path / name for name in ("cal-whole", "cal-first", "cal-resumed"))
    extensive.main([*settings, "--output", str(whole), "--rounds", "2"])
    extensive.main([*settings, "--output", str(first), "--rounds", "1"])
    extensive.main(["--resume", str(first / "resume.pt"), "--output", str(resumed), "--rounds", "1",
        "--device", "cpu", "--game-workers", "1", "--threads", "1"])
    expected, actual = load_state(whole / "resume.pt"), load_state(resumed / "resume.pt")
    for key in ("calibration_index", "last_calibration_attempt", "no_neural_value_games", "neural_value_games",
                "training_trajectory_hashes", "heldout_trajectory_hashes", "optimizer_updates", "value_observations"):
        assert expected[key] == actual[key]
    assert actual["calibration_index"] == 2
    assert expected["latest_calibration"] == actual["latest_calibration"]
    assert expected["python_rng"] == actual["python_rng"]
    assert torch.equal(expected["torch_rng"], actual["torch_rng"])
    expected_model, _ = load_checkpoint(whole / "final.pt")
    actual_model, _ = load_checkpoint(resumed / "final.pt")
    assert expected_model.value_neural_weight == actual_model.value_neural_weight
    assert all(torch.equal(value, actual_model.state_dict()[key]) for key, value in expected_model.state_dict().items())
