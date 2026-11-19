"""Full-board starts, real terminations, honest cutoffs, and learned policy updates."""
from io import StringIO
import json
from pathlib import Path
import random
from types import SimpleNamespace

import chess
import chess.pgn
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.full_game import DEFAULT_MANIFEST, ANNOTATION_IDS, load_manifest, pgn_text, schedule


@pytest.fixture
def auxiliary_fixture(tmp_path, monkeypatch):
    from chess_app.mcts.full_game import DEFAULT_AUXILIARY, sha256
    document = json.loads(DEFAULT_AUXILIARY.read_text())
    selected = [next(t for t in document["tasks"] if t["split"] == "train" and t["challenge"] == c["name"])
                for c in document["challenges"]]
    document["tasks"] = selected + [t for t in document["tasks"] if t["split"] != "train"]
    path = tmp_path / "auxiliary-fixture.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    # The fixture is a reduced, disjoint split. Production pins the full audited
    # file; this override never changes any project data or production defaults.
    monkeypatch.setattr("chess_app.mcts.full_game.DEFAULT_AUXILIARY_SHA256", sha256(path))
    return path, document


def test_rollout_defaults_and_saved_evaluation_settings():
    from dataclasses import asdict
    from chess_app.mcts.full_game import search_config
    from chess_app.mcts.search import SearchConfig
    args = SimpleNamespace(simulations=32, search_depth=64, rollout_policy=None, no_rollouts=False,
                           rollout_depth=None, rollout_candidates=None, rollout_weight=None)
    config = search_config(args)
    assert config.rollout_policies == ()
    assert (config.rollout_depth, config.rollout_candidates, config.rollout_weight) == (4, 2, .5)
    assert search_config(args, asdict(config)) == config
    assert search_config(args, asdict(SearchConfig())).rollout_policies == ()
    args.rollout_policy = ["policy", "heuristic", "challenge"]
    enabled = search_config(args)
    assert enabled.rollout_policies == ("policy", "heuristic", "challenge")
    args.rollout_policy = None
    assert search_config(args, asdict(enabled)) == enabled
    args.no_rollouts = True
    assert not search_config(args, asdict(enabled)).rollout_policies


def test_novelty_decay_tracks_elapsed_time_and_clamps_at_budget_end():
    from chess_app.mcts.full_game import novelty_weight_at
    assert novelty_weight_at(.03, 0, 100) == .03
    assert novelty_weight_at(.03, 50, 100) == pytest.approx(.015)
    assert novelty_weight_at(.03, 100, 100) == 0
    assert novelty_weight_at(.03, 110, 100) == 0
    assert novelty_weight_at(.03, -1, 100) == .03
    assert novelty_weight_at(0, 50, 100) == 0


@pytest.mark.parametrize("weight", ["-0.01", "0.26", "nan", "inf"])
def test_invalid_novelty_weight_fails_before_training(weight):
    from chess_app.mcts.full_game import main
    with pytest.raises(SystemExit):
        main(["train", "--parent", "unused", "--output", "unused", "--novelty-weight", weight])


def test_auxiliary_replay_pins_source_and_keeps_all_reserved_positions_out(auxiliary_fixture):
    pytest.importorskip("torch")
    from chess_app.mcts.full_game import load_auxiliary
    path, document = auxiliary_fixture
    _, specs = load_manifest(DEFAULT_MANIFEST)
    pools, reserved, metadata = load_auxiliary(path, specs)
    assert metadata["train_roots"] == 5 and len(pools) == 5
    assert "CH001025" not in pools and "standard" not in pools
    assert set(metadata["training_task_names"]) == {t["name"] for t in document["tasks"] if t["split"] == "train"}
    assert reserved == {g for t in document["tasks"] if t["split"] != "train" for g in t["groups"]}
    assert all(s.target_kind == "exact_three_ply_win_proof" for pool in pools.values() for s in pool)
    with path.open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="audited"):
        load_auxiliary(path, specs)


def test_auxiliary_replay_rejects_heldout_overlap(auxiliary_fixture, monkeypatch):
    from chess_app.mcts.full_game import load_auxiliary, sha256
    path, document = auxiliary_fixture
    train = next(t for t in document["tasks"] if t["split"] == "train")
    heldout = next(t for t in document["tasks"] if t["split"] == "test")
    train["groups"].append(heldout["groups"][0])
    path.write_text(json.dumps(document))
    monkeypatch.setattr("chess_app.mcts.full_game.DEFAULT_AUXILIARY_SHA256", sha256(path))
    with pytest.raises(ValueError, match="overlap"):
        load_auxiliary(path, load_manifest(DEFAULT_MANIFEST)[1])


def test_manifest_matches_current_reviewed_registry_and_covers_both_colors():
    from chess_app.mcts.five_challenge import approved_challenges

    document, specs = load_manifest(DEFAULT_MANIFEST)
    reviewed = approved_challenges(Path("data/registry"), ANNOTATION_IDS)
    assert [r["grammar"] for r in document["challenges"]] == [r["grammar"] for r in reviewed]
    assert document["custom_challenges"] == []
    assert len(specs) == 7 and specs[-1].name == "standard"
    assert specs[-2].name == "CH001025"
    scheduled = [schedule(i, specs) for i in range(14)]
    assert {(s.name, color) for s, color in scheduled} == {(s.name, c) for s in specs for c in (True, False)}
    for spec, color in scheduled:
        game = ChessGame(spec.challenge, color)
        assert game.board.fen() == chess.STARTING_FEN
        assert len(game.board.piece_map()) == 32
        assert not game.is_over


def test_no_queen_rule_masks_a_real_opening_queen_move():
    _, specs = load_manifest(DEFAULT_MANIFEST)
    queen = next(s for s in specs if s.name == "CH001025")
    game = ChessGame(queen.challenge, chess.WHITE)
    for move in ("e2e4", "e7e5"):
        assert game.submit_move(move).committed
    assert "d1h5" in {m.uci() for m in game.legal_moves()}
    assert "d1h5" not in {m.uci() for m in game.compliant_moves()}


class ScriptedGame:
    novelty = None
    novelty_weight = 0

    def __init__(self, moves):
        self.moves = iter(moves)

    def search(self, game, **_):
        move = next(self.moves)
        return SimpleNamespace(policy={move: 1.}, move=move, seconds=0., value=.2,
                               diagnostics={"selected_q": .2})


def test_full_initial_board_can_finish_and_pgn_replays_to_checkmate():
    pytest.importorskip("torch")
    from chess_app.mcts.train import collect_game
    from chess_app.mcts.exploration import NoveltyMemory
    agent = ScriptedGame(["f2f3", "e7e5", "g2g4", "d8h4"])
    agent.novelty, agent.novelty_weight = NoveltyMemory(), .03
    samples, record = collect_game(ChessGame("CHALLENGE()", chess.WHITE), agent, max_plies=400, seed=1,
        max_seconds=60, keep_cutoff_policy=True)
    assert record["outcome"] == "completed" and record["winner"] == chess.BLACK
    assert record["initial_fen"] == chess.STARTING_FEN
    assert record["reward_diagnostics"]["terminal_return"] == -1
    assert record["reward_diagnostics"]["novelty_bonus"] > 0
    assert [s.value for s in samples] == [-1., 1., -1., 1.]
    record.update(challenge="standard", grammar="CHALLENGE()")
    pgn = chess.pgn.read_game(StringIO(pgn_text(record, event="test")))
    assert pgn.headers["Result"] == "0-1"
    assert pgn.end().board().is_checkmate()


def test_cutoff_keeps_move_targets_without_inventing_outcome_and_updates_weights():
    torch = pytest.importorskip("torch")
    from chess_app.mcts.network import load_checkpoint
    from chess_app.mcts.search import MCTSAgent, SearchConfig
    from chess_app.mcts.train import collect_game, optimize
    from chess_app.mcts.full_game import optimize_policy

    torch.set_num_threads(2)
    model, _ = load_checkpoint(Path("artifacts/mcts/remote-bootstrap-v1/final.pt"))
    samples, record = collect_game(ChessGame("CHALLENGE()", True),
        MCTSAgent(SearchConfig(simulations=2), seed=10), max_plies=2, seed=10,
        max_seconds=60, knowledge=True, keep_cutoff_policy=True)
    assert record["outcome"] == "truncated" and record["policy_only_samples"] == 2
    assert record["reward_diagnostics"]["terminal_return"] is None
    assert all(s.value is None and s.target_kind == "search_policy_only" for s in samples)
    assert all("value_target" not in row for row in record["trace"])
    before = {k: v.detach().clone() for k, v in model.named_parameters()}
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    with pytest.raises(ValueError, match="outcome targets"):
        optimize(model, optimizer, samples, epochs=1, batch_size=2, device="cpu", rng=random.Random(1))
    losses = optimize_policy(model, optimizer, samples, epochs=1, batch_size=2, device="cpu", rng=random.Random(1))
    assert losses["updates"] == 1 and losses["value_loss"] is None
    assert any(not torch.equal(before[k], p) for k, p in model.named_parameters())
    record.update(challenge="standard", grammar="CHALLENGE()")
    assert chess.pgn.read_game(StringIO(pgn_text(record, event="test"))).headers["Result"] == "*"


def test_legacy_collector_still_discards_cutoff_samples():
    pytest.importorskip("torch")
    from chess_app.mcts.train import collect_game
    samples, record = collect_game(ChessGame(), ScriptedGame(["e2e4"]), max_plies=1, seed=1)
    assert samples == [] and record["discarded_samples"] == 1


def test_stop_does_not_make_up_unattempted_evaluation_games():
    from chess_app.mcts.validation import evaluate_matches
    from chess_app.rl.challenges import ChallengeSpec
    result = evaluate_matches(lambda seed: None, (ChallengeSpec("standard", "CHALLENGE()"),),
                              games=6, stop_requested=lambda: True)
    assert result["episodes"] == []
    assert result["planned_games"] == 6 and not result["evaluation_complete"]


def test_short_real_training_run_has_standard_starts_actual_updates_and_honest_graphs(tmp_path):
    pytest.importorskip("torch")
    from chess_app.mcts.full_game import main
    from chess_app.mcts.reporting import load_run, dashboard_html
    run = tmp_path / "full-training"
    main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
          "--device", "cpu", "--iterations", "1", "--games-per-iteration", "2", "--simulations", "2",
          "--max-plies", "2", "--epochs", "1", "--seconds", "120", "--auxiliary-fraction", "0"])
    summary = json.loads((run / "summary.json").read_text())
    config = json.loads((run / "configuration.json").read_text())
    assert config["search"]["rollout_policies"] == []
    assert config["exploration"]["novelty_weight"] == 0
    assert summary["novelty_memory_entries"] == 0
    assert summary["attempts"] == 2 and summary["cutoffs"] == 2
    assert summary["optimizer_updates"] > 0 and summary["parameter_change_l2"] > 0
    assert not summary["playing_strength_validated"] and not summary["value_learning_enabled"]
    games = [json.loads(line) for line in (run / "experience.jsonl").read_text().splitlines()]
    assert all(g["initial_fen"] == chess.STARTING_FEN for g in games)
    assert {g["challenged_color"] for g in games} == {True, False}
    data = load_run(run)
    row = data["iterations"][0]
    assert row["terminal_return"] is None
    assert row["target_win"] == row["target_draw"] == row["target_loss"] == 0
    assert row["search_q_mean"] is not None
    assert "Search Q during played games" in dashboard_html(data)


@pytest.mark.parametrize("extras", [False, True], ids=["baseline", "optional-extras"])
def test_training_and_paired_frozen_evaluation_export_real_pdfs(tmp_path, auxiliary_fixture, monkeypatch, extras):
    pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from chess_app.mcts.full_game import main
    from chess_app.mcts.reporting import load_run
    run = tmp_path / "full-training-exports"
    optional_flags = (["--rollout-policy", "policy", "--rollout-policy", "heuristic", "--rollout-policy", "challenge",
                       "--novelty-weight", ".03"] if extras else [])
    main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
          "--device", "cpu", "--iterations", "1", "--games-per-iteration", "2", "--simulations", "2",
          "--max-plies", "2", "--epochs", "1", "--seconds", "120", "--export-plots",
          "--auxiliary-tasks", str(auxiliary_fixture[0]), "--rollout-depth", "1", "--rollout-candidates", "1"] + optional_flags)
    config = json.loads((run / "configuration.json").read_text())
    assert config["auxiliary_replay"]["loss_fraction"] == .2
    assert config["search"]["rollout_policies"] == (["policy", "heuristic", "challenge"] if extras else [])
    assert config["exploration"]["novelty_weight"] == (.03 if extras else 0)
    record = json.loads((run / "iteration-0001.json").read_text())
    losses = record["losses"]
    assert losses["auxiliary_observations"] > 0 and losses["full_game_observations"] > 0
    assert losses["policy_loss"] == pytest.approx(.8 * losses["full_game_policy_loss"] + .2 * losses["auxiliary_policy_loss"])
    assert bool(sum(g["reward_diagnostics"]["rollouts"] for g in record["episodes"])) == extras
    assert bool(sum(g["reward_diagnostics"]["novelty_bonus"] for g in record["episodes"])) == extras
    assert bool(record["novelty_memory_entries"]) == extras
    row = load_run(run)["iterations"][0]
    assert (0 < row["novelty_weight"] <= .03) if extras else row["novelty_weight"] == 0
    assert bool(row["novelty_bonus"]) == extras and row["terminal_return"] is None
    extra_figures = ("rollouts", "novelty_bonus", "novelty_weight")
    figures = ("overview", "policy", "search_q", "parameter_change", "terminal_return", "terminal_outcomes", "runtime")
    for name in figures + (extra_figures if extras else ()):
        for extension in ("pdf", "svg", "png"):
            assert (run / "plots" / "final" / (name + "." + extension)).stat().st_size > 1000
    if not extras:
        assert all(not (run / "plots" / "final" / (name + ".pdf")).exists() for name in extra_figures)
    assert not (run / "plots" / "final" / "mates.pdf").exists()
    def forbidden_novelty(*_args, **_kwargs):
        raise AssertionError("Evaluation must not read or update training novelty")
    with monkeypatch.context() as patch:
        patch.setattr("chess_app.mcts.exploration.NoveltyMemory.peek", forbidden_novelty)
        patch.setattr("chess_app.mcts.exploration.NoveltyMemory.observe", forbidden_novelty)
        main(["evaluate", "--run", str(run), "--device", "cpu", "--games-per-challenge", "2",
              "--simulations", "2", "--max-plies", "2", "--seconds", "240"])
    result = json.loads((run / "evaluation" / "results.json").read_text())
    assert result["evaluation_complete"]
    assert result["search"]["rollout_policies"] == config["search"]["rollout_policies"]
    assert result["search"]["rollout_depth"] == 1
    assert result["exploration"]["novelty_weight"] == 0
    assert result["exploration"]["novelty_memory"] is None
    assert set(result["matches"]) == {"parent-policy", "trained-policy", "parent-mcts", "trained-mcts"}
    reference = None
    for match in result["matches"].values():
        counts = match["summary"]
        assert counts["games"] == 14 and counts["agent_errors"] == 0
        assert sum(counts[k] for k in ("wins", "draws", "losses", "truncated")) == 14
        seeds = [(g["challenge"], g["seed"], g["candidate_seed"], g["color"]) for g in match["episodes"]]
        assert all(g["initial_fen"] == chess.STARTING_FEN and not g["opening"] for g in match["episodes"])
        if reference is None:
            reference = seeds
        else:
            assert seeds == reference
    assert len(load_run(run)["evaluations"]) == 28
    assert (run / "plots" / "evaluated" / "evaluation.pdf").stat().st_size > 1000
    assert (run / "evaluation" / "RESULTS.md").exists()


def test_full_board_policy_optimization_uses_cuda_when_requested(auxiliary_fixture):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA hardware/runtime unavailable")
    from chess_app.mcts.network import load_checkpoint
    from chess_app.mcts.search import MCTSAgent, SearchConfig
    from chess_app.mcts.train import collect_game
    from chess_app.mcts.five_challenge import inference_evaluator
    from chess_app.mcts.full_game import optimize_policy, load_auxiliary
    from chess_app.mcts.exploration import NoveltyMemory

    torch.set_num_threads(2)
    model, _ = load_checkpoint(Path("artifacts/mcts/remote-bootstrap-v1/final.pt"), device="cuda")
    devices = []
    hook = model.register_forward_hook(lambda _, inputs, output: devices.append(output[0].device.type))
    pools, _, _ = load_auxiliary(auxiliary_fixture[0], load_manifest(DEFAULT_MANIFEST)[1])
    samples, record = collect_game(ChessGame("CHALLENGE()", chess.WHITE), MCTSAgent(SearchConfig(simulations=2,
        rollout_policies=("policy", "heuristic", "challenge"), rollout_depth=1, rollout_candidates=1),
        inference_evaluator(model, "cuda"), seed=11, novelty=NoveltyMemory(), novelty_weight=.03),
        max_plies=2, seed=11, knowledge=True, keep_cutoff_policy=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001)
    result = optimize_policy(model, optimizer, samples, epochs=1, batch_size=2, device="cuda", rng=random.Random(1),
                             auxiliary_pools=pools, auxiliary_fraction=.2)
    hook.remove()
    assert record["initial_fen"] == chess.STARTING_FEN and result["updates"] == 1
    assert record["reward_diagnostics"]["rollouts"] > 0 and result["auxiliary_observations"] > 0
    assert record["reward_diagnostics"]["novelty_bonus"] > 0
    assert devices and set(devices) == {"cuda"}
    assert all(p.device.type == "cuda" for p in model.parameters())
    assert all(state["exp_avg"].device.type == "cuda" for state in optimizer.state.values() if "exp_avg" in state)


def test_training_refuses_to_call_unchanged_weights_a_trained_agent(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from chess_app.mcts.full_game import main
    monkeypatch.setattr("chess_app.mcts.full_game.optimize_policy", lambda *args, **kwargs:
                        {"updates": 0, "policy_loss": None, "value_loss": None})
    run = tmp_path / "no-updates"
    with pytest.raises(ValueError, match="No policy weight update"):
        main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
              "--device", "cpu", "--iterations", "1", "--games-per-iteration", "1", "--simulations", "2",
              "--max-plies", "2", "--epochs", "1", "--seconds", "120", "--no-rollouts", "--auxiliary-fraction", "0", "--novelty-weight", "0"])
    assert (run / "final.pt").is_file() and (run / "summary.json").is_file()


def test_novelty_memory_is_shared_across_full_game_rounds(tmp_path):
    pytest.importorskip("torch")
    from chess_app.mcts.full_game import main
    run = tmp_path / "novelty-rounds"
    main(["train", "--parent", "artifacts/mcts/remote-bootstrap-v1/final.pt", "--output", str(run),
          "--device", "cpu", "--iterations", "2", "--games-per-iteration", "2", "--simulations", "2",
          "--max-plies", "2", "--epochs", "1", "--seconds", "120", "--auxiliary-fraction", "0",
          "--rollout-depth", "1", "--rollout-candidates", "1",
          "--rollout-policy", "policy", "--rollout-policy", "heuristic", "--rollout-policy", "challenge",
          "--novelty-weight", ".03"])
    first = json.loads((run / "iteration-0001.json").read_text())
    second = json.loads((run / "iteration-0002.json").read_text())
    assert 0 < first["novelty_memory_entries"] < second["novelty_memory_entries"]
    weights = [g["reward_diagnostics"]["novelty_weight"] for r in (first, second) for g in r["episodes"]]
    assert 0 < weights[-1] < weights[0] <= .03
