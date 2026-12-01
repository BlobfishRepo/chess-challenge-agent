"""Real supervised gradients, replay provenance, frozen confirmation, and pipeline gates."""
from pathlib import Path
from types import SimpleNamespace
import json
import random

import chess
import numpy as np
import pytest
import torch

from chess_app.core import ChessGame
from chess_app.mcts import foundation, learning_pipeline as pipeline
from chess_app.mcts.engine_teacher import board_group
from chess_app.mcts.knowledge import knowledge_inputs
from chess_app.mcts.network import EngineKnowledgePolicyValueNet, load_checkpoint, save_checkpoint
from chess_app.mcts.parallel_games import GameRequest, request_game, GameCollector
from chess_app.mcts.position_curriculum import load_starts, request
from chess_app.mcts.pretrain import save_corpus
from chess_app.mcts.run_budget import RunBudget
from chess_app.mcts.search import MCTSAgent, SearchConfig
from chess_app.mcts.strength_confirmation import interval, summarize
from chess_app.mcts.train import Sample, collect_game
from chess_app.mcts.state import encode_game_observation
from chess_app.rl.challenges import ChallengeSpec
from chess_app.rl.encoding import encode_move
from chess_app.rl.mate_positions import generate_suite


def teacher_sample(position):
    game = ChessGame("CHALLENGE()", True, position.fen)
    moves = tuple(game.compliant_moves())
    policy = [float(move.uci() in position.mating_moves)/len(position.mating_moves) for move in moves]
    base, value, features = knowledge_inputs(game, tuple(move.uci() for move in moves))
    return Sample(encode_game_observation(game), [encode_move(move) for move in moves],
                  policy, 1., base, value, features, "teacher_search_estimate")


def test_foundation_fits_actual_teacher_targets_and_keeps_rl_claim_false(tmp_path):
    suite = generate_suite(20, 17)
    samples = [teacher_sample(position) for position in suite.train+suite.test]
    corpus = tmp_path / "teacher.npz"
    save_corpus(corpus, samples, ["train"]*len(suite.train)+["validation"]*len(suite.test),
                {"format": "knowledge-teacher-corpus-v1"})
    parent = tmp_path / "parent.pt"
    torch.manual_seed(0)
    save_checkpoint(parent, EngineKnowledgePolicyValueNet(value_scale=0))
    args = SimpleNamespace(output=tmp_path / "foundation", corpus=corpus, engine=None,
        threads=1, seed=1, device="cpu", parent=parent, learning_rate=.001,
        batch_size=16, seconds=60, epochs=20, patience=5)
    report = foundation.fit(args)
    assert report["supervised_verified"]
    assert report["final_validation"]["objective"] < report["baseline_validation"]["objective"]
    assert report["optimizer_updates"] > 0 and not report["rl_verified"]
    assert not report["playing_strength_validated"]
    model, _ = load_checkpoint(args.output / "best.pt")
    assert model.value_parameterization == "heuristic_residual" and model.value_neural_weight == 0
    assert (args.output / "metrics.csv").is_file()
    with pytest.raises(FileExistsError):
        foundation.fit(args)


def test_reachable_curriculum_replays_history_and_excludes_reserved_boards(tmp_path):
    def row(history, split="train"):
        board = chess.Board()
        for move in history:
            board.push_uci(move)
        return {"split": split, "source": "stockfish_standard_chess", "grammar": "CHALLENGE()",
                "initial_fen": chess.STARTING_FEN, "history": history, "board_group": board_group(board)}
    train = row(["e2e4", "e7e5", "g1f3"])
    reserved = row(["d2d4", "d7d5"], "validation")
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"positions_index": [train, reserved]}))
    starts = load_starts(path)
    spec = ChallengeSpec("standard", "CHALLENGE()")
    job = request(0, spec, True, 10, starts, max_games=100)
    game = request_game(job)
    assert game.snapshot().history == tuple(train["history"])
    assert len(load_starts(path)) == 1
    assert request(3, spec, False, 13, starts, max_games=100).history == ()
    rule = ChallengeSpec("rule", "CHALLENGE(FORBID(CAPTURE(T)))")
    assert not request(0, rule, True, 10, starts, max_games=100).history
    with pytest.raises(ValueError, match="Custom challenge"):
        request_game(GameRequest("rule", rule.text, True, 10, history=("e2e4",)))
    path.write_text(json.dumps({"positions_index": [train, train | {"split": "validation"}]}))
    with pytest.raises(ValueError, match="overlaps reserved"):
        load_starts(path)


def test_curriculum_outcomes_remain_real_and_prefix_is_preserved():
    # Actual Fool's Mate continuation, reached through legal moves from the initial board.
    prefix = ("f2f3", "e7e5", "g2g4")
    game = request_game(GameRequest("standard", "CHALLENGE()", False, 1, history=prefix))
    samples, record = collect_game(game, MCTSAgent(SearchConfig(simulations=8), seed=1), max_plies=2, seed=1,
                                   max_seconds=10, knowledge=True, keep_cutoff_policy=True, exploration_plies=0)
    assert record["outcome"] == "completed" and record["moves"][:3] == list(prefix)
    assert record["moves"][-1] == "d8h4"
    assert samples and all(sample.target_kind == "terminal_outcome" and sample.value == 1. for sample in samples)
    game = request_game(GameRequest("standard", "CHALLENGE()", True, 1, history=("e2e4",)))
    samples, record = collect_game(game, MCTSAgent(SearchConfig(simulations=1), seed=1), max_plies=1, seed=1,
                                   max_seconds=10, knowledge=True, keep_cutoff_policy=True)
    assert record["outcome"] == "truncated" and all(sample.value is None for sample in samples)


def test_spawned_curriculum_workers_restore_prefix_and_terminal_targets():
    model = EngineKnowledgePolicyValueNet(value_scale=0)
    jobs = [GameRequest("standard", "CHALLENGE()", False, seed, history=("f2f3", "e7e5", "g2g4")) for seed in (1, 2)]
    with RunBudget(60) as budget, GameCollector(2) as collector:
        results = list(collector.collect(model, SearchConfig(simulations=8), jobs, device="cpu", max_plies=2,
            game_seconds=10, budget=budget, forbidden_groups=set()))
    assert len(results) == 2
    assert all(record["outcome"] == "completed" and samples[0].value == 1 for _, samples, record in results)


def test_strength_confirmation_requires_both_scopes_and_keeps_cutoffs_unresolved():
    specs = [ChallengeSpec("standard", "CHALLENGE()"), ChallengeSpec("rule", "CHALLENGE(FORBID(CAPTURE(T)))")]
    records = [{"challenge": spec.name, "role": role, "pair": pair,
                "outcome": "loss" if role == "parent_vs_heuristic" else "win"}
               for spec in specs for pair in range(100) for role in ("parent", "heuristic", "parent_vs_heuristic") for _ in range(2)]
    assert summarize(records, specs, 100)["passed"]
    records[0]["outcome"] = "truncated"
    report = summarize(records, specs, 100)
    assert not report["passed"] and not report["by_scope"]["ordinary"]["adequate"]
    assert report["by_scope"]["challenge"]["passed"]
    assert report["by_condition"]["standard"]["vs_parent"]["pairs"] == 99
    assert interval([1.]*100)["low"] < 1  # Constant wins do not produce zero uncertainty.
    assert interval([.5]*100)["low"] < .5 < interval([.5]*100)["high"]


def test_foundation_pipeline_transfers_weights_and_confirms_before_expansion(tmp_path):
    doc = pipeline.plan(tmp_path, strategy="foundation-rl", teacher_engine="/engine/stockfish")
    stages = {stage["id"]: stage for stage in doc["stages"]}
    assert len(stages) == 20
    assert stages["foundation"]["dependencies"] == ["preflight"]
    for variant in ("mcts", "hybrid"):
        standard = stages[f"standard-{variant}-01"]
        assert standard["dependencies"] == ["foundation"] and standard["warm_start_stage"] == "foundation"
        assert stages[f"core-small-{variant}-01"]["dependencies"] == ["confirm-standard-mcts-01", "confirm-standard-hybrid-01"]
        assert stages[f"core-small-{variant}-01"]["warm_start_stage"] == standard["id"]
        assert stages[f"core-{variant}-01"]["warm_start_stage"] == f"core-small-{variant}-01"
        assert stages[f"core-{variant}-02"]["resume_stage"] == f"core-{variant}-01"
        assert stages[f"confirm-core-{variant}-04"]["dependencies"] == [f"core-{variant}-04"]
    assert doc["recipe"] == "supervised-foundation-curriculum-rl-v2"


def test_solved_condition_does_not_prevent_scope_improvement():
    specs = [ChallengeSpec(name, "CHALLENGE(FORBID(CAPTURE(T)))") for name in ("solved", "improving")]
    records = [{"challenge": spec.name, "role": role, "pair": pair,
                "outcome": "draw" if spec.name == "solved" else "loss" if role == "parent_vs_heuristic" else "win"}
               for spec in specs for pair in range(100) for role in ("parent", "heuristic", "parent_vs_heuristic") for _ in range(2)]
    report = summarize(records, specs, 100)
    assert report["passed"] and report["by_scope"]["challenge"]["passed"]
    assert not report["by_condition"]["solved"]["passed"]  # no improvement in this diagnostic cell
    for row in records:
        if row["challenge"] == "solved" and row["role"] == "heuristic":
            row["outcome"] = "loss"
    assert not summarize(records, specs, 100)["passed"]


def test_pipeline_does_not_promote_supervision_as_rl_or_skip_failed_confirmation(tmp_path, monkeypatch):
    doc = pipeline.plan(tmp_path, strategy="foundation-rl", teacher_engine="/engine/stockfish")
    for name in ("status", "runs", "logs"):
        (tmp_path / name).mkdir()
    doc.update(source=str(tmp_path), revision="test", submission="submitted")
    pipeline.write_json(tmp_path / "pipeline.json", doc)
    pipeline.write_json(tmp_path / "status/preflight.json", {"state": "passed"})
    calls = []
    def child(command, environment, source):
        calls.append(command)
        output = Path(environment["CORE_RUN"])
        pipeline.write_json(output / "summary.json", {"supervised_verified": True, "rl_verified": False})
        return 0
    monkeypatch.setattr(pipeline, "child_process", child)
    assert pipeline.run_stage(tmp_path, "foundation") == 0
    assert "chess_app.mcts.foundation" in calls[0]
    for identity in ("standard-mcts-01",):
        pipeline.write_json(tmp_path / f"status/{identity}.json", {"state": "passed"})
    assert pipeline.run_stage(tmp_path, "confirm-standard-mcts-01") == 3
    assert "chess_app.mcts.strength_confirmation" in calls[-1]


def test_actual_frozen_matches_save_unresolved_results_without_promotion(tmp_path):
    from chess_app.mcts.strength_confirmation import run
    candidate = tmp_path / "candidate.pt"
    parent = tmp_path / "parent.pt"
    save_checkpoint(candidate, EngineKnowledgePolicyValueNet(value_scale=0))
    save_checkpoint(parent, EngineKnowledgePolicyValueNet(value_scale=0))
    args = SimpleNamespace(candidate=candidate, parent=parent, output=tmp_path / "confirmation",
        scope="standard", variant="hybrid", device="cpu", move_seconds=.001, workers=1,
        seconds=60, pairs=1, seed=2120000000, max_plies=1, game_seconds=10)
    report = run(args)
    assert report["played"] == 6 and not report["passed"]
    assert report["candidate_sha256"] and report["parent_sha256"]
    assert report["by_condition"]["standard"]["cutoffs"] == 6
    rows = [json.loads(line) for line in (args.output / "games.jsonl").read_text().splitlines()]
    assert {row["role"] for row in rows} == {"parent", "heuristic", "parent_vs_heuristic"}
    assert all(row["outcome"] == "truncated" for row in rows)
    assert (args.output / "games.pgn").is_file() and (args.output / "metrics.csv").is_file()


def test_foundation_weights_forward_to_each_arm_with_new_learning_state(tmp_path, monkeypatch):
    doc = pipeline.plan(tmp_path, strategy="foundation-rl", teacher_engine="/engine/stockfish")
    doc.update(source=str(tmp_path), revision="test", submission="submitted")
    pipeline.write_json(tmp_path / "pipeline.json", doc)
    pipeline.write_json(tmp_path / "status/foundation.json", {"state": "passed"})
    checkpoint = tmp_path / "runs/foundation/best.pt"
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"selected supervised weights fixture")
    captured = []
    def child(command, environment, source):
        captured.append(environment)
        pipeline.write_json(Path(environment["CORE_RUN"]) / "summary.json", {
            "rl_verified": True, "learning_evidence": {"passed": True}, "stop_reason": "total_time_limit"})
        return 0
    monkeypatch.setattr(pipeline, "child_process", child)
    for variant in ("mcts", "hybrid"):
        assert pipeline.run_stage(tmp_path, f"standard-{variant}-01") == 0
    assert all(row["CORE_WARM_START"] == str(checkpoint) and "CORE_RESUME" not in row for row in captured)
    assert all(row["CORE_CURRICULUM_MANIFEST"].endswith("teacher-manifest.json") for row in captured)


def test_foundation_dashboard_renders_supervision_and_confirmation_reports(tmp_path):
    from chess_app.mcts import pipeline_reporting as reporting
    doc = pipeline.plan(tmp_path, strategy="foundation-rl", teacher_engine="/engine/stockfish")
    doc["submission"] = "submitted"
    pipeline.write_json(tmp_path / "pipeline.json", doc)
    pipeline.write_json(tmp_path / "runs/foundation/progress.json", {
        "phase": "supervised_foundation", "rl_verified": False, "epoch": 2, "validation_policy_kl": .3})
    view = reporting.read_pipeline(tmp_path)
    assert view["selected"] == {}  # Supervision is not displayed as an RL arm.
    assert "supervised_foundation" in reporting.page(view)
    assert "foundation-rl" in reporting.page(view)
