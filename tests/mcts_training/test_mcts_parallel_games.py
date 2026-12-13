"""Process isolation, frozen policy rounds, ordered replay, and honest cutoffs."""
import json
import os

import pytest

torch = pytest.importorskip("torch")

from chess_app.mcts_training.network import BlendedValuePolicyValueNet, EngineKnowledgePolicyValueNet
from chess_app.mcts_training.parallel_games import GameCollector, GameRequest, freeze_model, restore_model
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import SearchConfig


def requests(count=4):
    return [GameRequest("standard", "CHALLENGE()", index % 2 == 0, 100 + index)
            for index in range(count)]


def collect(collector, model, jobs, budget=None, **extra):
    return list(collector.collect(model, SearchConfig(simulations=2), jobs, device="cpu",
                max_plies=2, game_seconds=60, budget=budget or RunBudget(120),
                forbidden_groups=set(), **extra))


def test_snapshot_is_independent_and_preserves_the_value_search_blend():
    torch.set_num_threads(1)
    model = BlendedValuePolicyValueNet(policy_scale=.5, value_neural_weight=.15)
    snapshot = freeze_model(model)
    before = model.value[-1].bias.detach().clone()
    with torch.no_grad():
        model.value[-1].bias.add_(2)
    restored = restore_model(snapshot, "cpu")
    assert isinstance(restored, BlendedValuePolicyValueNet)
    assert restored.policy_scale == .5 and restored.value_neural_weight == .15
    assert not restored.training and model.training
    assert torch.equal(restored.value[-1].bias, before)
    assert not torch.equal(restored.value[-1].bias, model.value[-1].bias)


def test_spawned_games_match_serial_seeds_targets_and_receive_each_rounds_weights(monkeypatch):
    torch.set_num_threads(1)
    model = BlendedValuePolicyValueNet(value_neural_weight=.25)
    before = {name: value.clone() for name, value in model.state_dict().items()}
    with GameCollector(1) as collector:
        serial = collect(collector, model, requests())
    with GameCollector(2) as collector:
        parallel = collect(collector, model, requests())
        for (left, ls, lr), (right, rs, rr) in zip(serial, parallel):
            assert left == right
            assert lr["moves"] == rr["moves"]
            assert lr["seed"] == rr["seed"] == left.seed
            assert rr["worker_pid"] != os.getpid()
            assert rr["outcome"] == "truncated" and rr["reward_diagnostics"]["terminal_return"] is None
            assert [s.probabilities for s in ls] == [s.probabilities for s in rs]
            assert all(s.value is None and s.target_kind == "search_policy_only" for s in rs)
        assert [job.seed for job, _, _ in parallel] == [100, 101, 102, 103]
        assert all(torch.equal(value, model.state_dict()[name]) for name, value in before.items())
        # Reuse the same processes after the parent updates a learned value head.
        with torch.no_grad():
            model.value[-1].bias.fill_(2.)
        refreshed = collect(collector, model, requests(1))
        assert refreshed[0][2]["trace"][0]["root_search_value"] != parallel[0][2]["trace"][0]["root_search_value"]
        # An impossible early castling deadline produces genuine rule losses
        # from the standard board, including both challenged-side colors.
        rule = "CHALLENGE(WITHIN(3,AND(EQ(ACTOR(T),SELF),CASTLE(T))))"
        terminal_jobs = [GameRequest("deadline", rule, color, 200 + index)
                         for index, color in enumerate((True, False))]
        terminal = list(collector.collect(model, SearchConfig(simulations=1), terminal_jobs,
            device="cpu", max_plies=8, game_seconds=60, budget=RunBudget(120), forbidden_groups=set()))
        for _, samples, record in terminal:
            assert record["outcome"] == "completed" and samples
            for ply, sample in enumerate(samples):
                assert sample.target_kind == "terminal_outcome"
                assert sample.value == (1. if record["winner"] == (ply % 2 == 0) else -1.)
        from chess_app.core import ChessGame
        from chess_app.rl.mate_positions import symmetry_group
        reserved = {symmetry_group(ChessGame().board)}
        excluded = list(collector.collect(model, SearchConfig(simulations=1), requests(1),
            device="cpu", max_plies=8, game_seconds=60, budget=RunBudget(120), forbidden_groups=reserved))
        assert excluded[0][1] == [] and excluded[0][2]["cutoff"] == "held_out_overlap"
        # A stop request prevents further dispatch; completed/cutoff results
        # from already dispatched games drain before the collector returns.
        budget = RunBudget(120)
        submitted = []
        original_submit = collector.executor.submit

        def submit(*args, **kwargs):
            submitted.append(args[1].seed)
            return original_submit(*args, **kwargs)

        monkeypatch.setattr(collector.executor, "submit", submit)
        games = collector.collect(model, SearchConfig(simulations=1), requests(8), device="cpu",
            max_plies=1, game_seconds=60, budget=budget, forbidden_groups=set())
        first = next(games)
        count_at_stop = len(submitted)
        budget.signal = 15
        stopped = [first, *games]
        assert len(stopped) == len(submitted) == count_at_stop
        assert [job.seed for job, _, _ in stopped] == submitted
        assert all(s.value is None for _, samples, _ in stopped for s in samples)


def test_parallel_deadline_does_not_create_terminal_outcomes_or_dispatch_the_whole_round():
    torch.set_num_threads(1)
    model = EngineKnowledgePolicyValueNet()
    with GameCollector(2) as collector:
        # Startup can itself consume this budget. Dispatched zero-ply games
        # must still be cutoffs; undispatched jobs must have no records.
        games = collect(collector, model, requests(8), budget=RunBudget(.1))
    assert len(games) <= 2
    for _, samples, record in games:
        assert record["outcome"] == "truncated"
        assert record["reward_diagnostics"]["terminal_return"] is None
        assert all(sample.value is None for sample in samples)


def test_worker_error_reaches_the_parent():
    torch.set_num_threads(1)
    with GameCollector(2) as collector, pytest.raises(RuntimeError, match="Game broken, seed 1: ParseError"):
        collect(collector, EngineKnowledgePolicyValueNet(), [GameRequest("broken", "CHALLENGE(", True, 1)])


def test_eight_workers_need_no_named_semaphores_and_stop_cooperatively(monkeypatch):
    import multiprocessing.synchronize

    def unavailable(*_args, **_kwargs):
        raise AssertionError("Named multiprocessing semaphores are unavailable")

    monkeypatch.setattr(multiprocessing.synchronize.SemLock, "__init__", unavailable)
    torch.set_num_threads(1)
    with GameCollector(8) as collector:
        first = collect(collector, EngineKnowledgePolicyValueNet(), requests(8))
        assert len(first) == 8
        assert all(record["worker_pid"] != os.getpid() for _, _, record in first)
        # Stop propagation needs no shared Event, even during a game. A parent
        # stop received after the first result must drain in-flight games only.
        budget = RunBudget(120)
        submitted = []
        original_submit = collector.executor.submit

        def submit(*args, **kwargs):
            submitted.append(args[1].seed)
            return original_submit(*args, **kwargs)

        monkeypatch.setattr(collector.executor, "submit", submit)
        games = collector.collect(EngineKnowledgePolicyValueNet(), SearchConfig(simulations=1),
            requests(24), device="cpu", max_plies=128, game_seconds=1,
            budget=budget, forbidden_groups=set())
        one = next(games)
        count_at_stop = len(submitted)
        budget.signal = 15
        stopped = [one, *games]
        assert len(stopped) == len(submitted) == count_at_stop
        assert [job.seed for job, _, _ in stopped] == submitted
        assert all(sample.value is None for _, samples, record in stopped
                   if record["outcome"] == "truncated" for sample in samples)
        processes = list(collector.executor.processes)
    assert all(not process.is_alive() for process in processes)


def test_abrupt_worker_exit_fails_without_hanging_or_leaking_children():
    torch.set_num_threads(1)
    with pytest.raises(RuntimeError, match="disconnected"):
        with GameCollector(2) as collector:
            collect(collector, EngineKnowledgePolicyValueNet(), requests(2))
            processes = list(collector.executor.processes)
            for process in processes:
                process.terminate()
                process.join(timeout=5)
            collect(collector, EngineKnowledgePolicyValueNet(), requests(2))
    assert all(not process.is_alive() for process in processes)


@pytest.mark.parametrize("flags", [["--game-workers", "0"], ["--game-workers", "-1"],
                                  ["--game-workers", "2", "--novelty-weight", ".03"]])
def test_invalid_parallel_settings_fail_before_creating_output(tmp_path, flags):
    from chess_app.mcts_training.full_game import main
    output = tmp_path / "unused"
    with pytest.raises(SystemExit):
        main(["train", "--parent", "unused", "--output", str(output), *flags])
    assert not output.exists()


def test_eight_game_rounds_finish_before_updates_and_only_parent_writes(tmp_path, monkeypatch):
    from chess_app.mcts_training import full_game
    from chess_app.mcts_training.network import save_checkpoint

    # Build the reviewed fixture from the tracked registry, not a historical
    # experiment directory that is intentionally absent from pipeline snapshots.
    manifest = tmp_path / "challenges.json"
    full_game.prepare(full_game.DEFAULT_REGISTRY.resolve(), manifest)
    monkeypatch.chdir(tmp_path)
    torch.set_num_threads(1)
    parent = tmp_path / "parent.pt"
    save_checkpoint(parent, EngineKnowledgePolicyValueNet(value_scale=0))
    output = tmp_path / "parallel-training"
    original = full_game.optimize_policy
    update_game_counts = []

    def optimize(*args, **kwargs):
        rows = [json.loads(line) for line in (output / "experience.jsonl").read_text().splitlines()]
        update_game_counts.append(len(rows))
        assert len(rows) == len(update_game_counts) * 8
        assert all(row["worker_pid"] != os.getpid() for row in rows)
        return original(*args, **kwargs)

    monkeypatch.setattr(full_game, "optimize_policy", optimize)
    full_game.main(["train", "--manifest", str(manifest), "--parent", str(parent), "--output", str(output),
        "--device", "cpu", "--threads", "1", "--game-workers", "8", "--games-per-iteration", "8",
        "--iterations", "2", "--simulations", "1", "--max-plies", "1", "--epochs", "1",
        "--seconds", "240", "--auxiliary-fraction", "0"])
    summary = json.loads((output / "summary.json").read_text())
    rows = [json.loads(line) for line in (output / "experience.jsonl").read_text().splitlines()]
    assert update_game_counts == [8, 16]
    assert summary["attempts"] == summary["cutoffs"] == 16
    assert summary["optimizer_updates"] == 2 and summary["parameter_change_l2"] > 0
    assert summary["collection"]["game_workers"] == 8
    assert len({row["worker_pid"] for row in rows}) > 1
    assert [row["seed"] for row in rows] == list(range(2026111902, 2026111902 + 16))
    for index in (1, 2):
        round_record = json.loads((output / f"iteration-{index:04d}.json").read_text())
        assert len(round_record["episodes"]) == 8
        assert round_record["phase_seconds"]["self_play"] > 0
        assert round_record["phase_seconds"]["self_play_game_seconds"] > 0
