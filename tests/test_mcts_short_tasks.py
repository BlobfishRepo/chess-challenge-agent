"""Verified short tasks produce actual multi-turn chess/RM outcomes."""

import json
import random

import chess
import pytest

from chess_app.mcts.short_tasks import generate_short_tasks
from chess_app.mcts.state import clone_game
from chess_app.rl.mate_positions import generate_suite, mating_moves, symmetry_group


def test_short_tasks_use_training_families_and_have_proven_winning_lines():
    suite = generate_suite(20, 2026)
    tasks = generate_short_tasks(suite)
    assert tasks == generate_short_tasks(suite)
    assert {task.kind for task in tasks} == {"defend_two_ply", "mate_within_four"}
    assert {task.attacker for task in tasks} == {chess.WHITE, chess.BLACK}
    training_groups = {position.group for position in suite.train}
    forbidden = {position.group for position in suite.test}
    for task in tasks:
        game = task.game()
        assert task.source_group in training_groups
        assert symmetry_group(game.board) not in forbidden
        assert not game.is_over and game.board.is_valid()
        if task.winning_move:
            assert not mating_moves(task.fen)
            game.submit_move(task.winning_move)
        assert game.board.turn != task.attacker
        for reply in game.compliant_moves():
            branch = clone_game(game)
            branch.submit_move(reply)
            assert not branch.is_over
            assert symmetry_group(branch.board) not in forbidden
            winners = mating_moves(branch.board.fen())
            assert winners
            branch.submit_move(winners[0])
            assert branch.result.winner == task.attacker
            assert branch.result.reason.value == "checkmate"
            assert not branch.snapshot().challenge_failed


def test_temporal_tasks_end_with_actual_results_within_four_plies():
    tasks = generate_short_tasks(generate_suite(20, 2026))
    for seed in range(5):
        rng = random.Random(seed)
        for task in tasks:
            if task.kind != "mate_within_four":
                continue
            game = task.game()
            for _ in range(4):
                if game.is_over:
                    break
                game.submit_move(rng.choice(game.compliant_moves()))
            assert game.is_over
            assert game.result.reason.value in {"checkmate", "challenge_violation", "no_compliant_moves"}


def test_held_out_overlap_discards_entire_short_episode():
    pytest.importorskip("torch")
    from chess_app.core import ChessGame
    from chess_app.mcts.search import MCTSAgent, SearchConfig
    from chess_app.mcts.train import collect_game

    position = generate_suite(20, 2026).test[0]
    samples, record = collect_game(ChessGame(fen=position.fen), MCTSAgent(SearchConfig(simulations=1)),
                                   max_plies=4, seed=0, forbidden_groups={position.group})
    assert not samples and not record["trace"]
    assert record["outcome"] == "truncated" and record["cutoff"] == "held_out_overlap"


@pytest.mark.parametrize("inference_device", [None, "cpu:0"])
def test_short_training_has_both_value_signs_and_no_false_full_game_claim(tmp_path, inference_device):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.__main__ import main

    output = tmp_path / "short"
    arguments = ["train", "--output", str(output), "--curriculum", "short", "--iterations", "2",
                 "--games-per-iteration", "2", "--epochs", "1", "--mate-positions", "20",
                 "--simulations", "2", "--max-plies", "4", "--threads", "1"]
    if inference_device:
        arguments.extend(["--inference-device", inference_device])
    assert main(arguments) == 0
    summary = json.loads((output / "summary.json").read_text())
    signal = summary["training_signal"]
    assert signal["completed_short_games"] >= 2
    assert signal["completed_full_games"] == 0
    assert signal["value_targets"]["win"] > 0 and signal["value_targets"]["loss"] > 0
    assert summary["optimizer_updates"] > 0 and not summary["playing_strength_validated"]
    tasks = json.loads((output / "short_tasks.json").read_text())
    assert tasks["training_only"] and tasks["tasks"]
    records = [json.loads(line) for line in (output / "experience.jsonl").read_text().splitlines()]
    assert {row["source"] for row in records} == {"heuristic_mcts", "neural_mcts"}
    assert all(row["task_type"] == "short_endgame" for row in records)
    # A separate inference copy must reflect the final optimized weights.
    from chess_app.mcts.network import NeuralEvaluator, load_checkpoint
    from chess_app.mcts.validation import evaluate_mates
    from chess_app.rl.mate_positions import load_suite

    model, checkpoint = load_checkpoint(output / "final.pt")
    actual = evaluate_mates(NeuralEvaluator(model), load_suite(output / "positions.json").test)
    assert [row["move"] for row in actual["cases"]] == [
        row["move"] for row in summary["final_policy_only"]["cases"]]
    assert checkpoint["optimizer"]["state"]


@pytest.mark.parametrize("extra", [["--max-plies", "3"], ["--challenge", "no_queen"]])
def test_short_curriculum_rejects_incompatible_settings_before_writing(tmp_path, extra):
    pytest.importorskip("torch")
    from chess_app.mcts.__main__ import main

    output = tmp_path / "invalid"
    with pytest.raises(SystemExit):
        main(["train", "--output", str(output), "--curriculum", "short", "--mate-positions", "20"] + extra)
    assert not output.exists()
