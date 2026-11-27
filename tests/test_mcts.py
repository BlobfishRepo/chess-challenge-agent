"""Behavioral checks for exact simulation, adversarial search, and learned weights."""

from dataclasses import replace
import json
import random

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.search import MCTSAgent, SearchConfig
from chess_app.mcts.state import clone_game, from_snapshot, terminal_value


def test_branch_isolation_preserves_history_and_temporal_obligations():
    game = ChessGame("CHALLENGE(WITHIN_AFTER(3,EQ(TO(T),e4),CAPTURE(T)))", chess.WHITE)
    game.submit_move("e2e4")
    before = game.snapshot()
    branch = clone_game(game)
    assert branch.snapshot() == before
    for move in ("g8f6", "g1f3", "b8c6"):
        branch.submit_move(move)
    assert branch.is_over
    assert branch.result.winner == chess.BLACK
    assert game.snapshot() == before
    assert branch._monitor.machines[0] is not game._monitor.machines[0]
    assert from_snapshot(before).snapshot() == before


@pytest.mark.parametrize("rule", [
    "FORBID(AND(EQ(ACTOR(T),SELF),EQ(TYPE(MAN(T)),QUEEN)))",
    "ACHIEVE(CAPTURE(T))", "AT_END(CHECKMATE(T))",
    "BEFORE(EQ(TO(T),e4),EQ(TO(T),f3))",
    "SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5))",
    "WHEN(EQ(TO(T),e4),EQ(TO(T),f3))",
    "WITHIN(6,CAPTURE(T))", "WITHIN_AFTER(2,EQ(TO(T),e4),EQ(TO(T),f3))",
    "EACH_BLOCK(4,ACHIEVE(CAPTURE(T)))",
    "FORBID(EXISTS(r,MANS(SELF,ROOK),ATTACKED(r))),ACHIEVE(EVER_OCCURRED(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))",
])
@pytest.mark.parametrize("color", [chess.WHITE, chess.BLACK])
def test_search_fast_path_matches_authoritative_controller(rule, color):
    reference = ChessGame(f"CHALLENGE({rule})", color)
    simulated = clone_game(reference)
    rng = random.Random(19)
    for index in range(16):
        assert simulated.snapshot() == reference.snapshot()
        assert simulated.result == reference.result
        if reference.is_over:
            break
        moves = reference.compliant_moves()
        assert moves == simulated.compliant_moves()
        move = chess.Move.from_uci("e2e4") if index == 0 else rng.choice(moves)
        assert reference.submit_move(move) == simulated.submit_move(move)
    assert reference.snapshot() == simulated.snapshot()


def test_repetition_survives_clone_and_reconstruction():
    game = ChessGame()
    for move in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
        game.submit_move(move)
    for restored in (clone_game(game), from_snapshot(game.snapshot())):
        assert restored.board.is_repetition(3)
        for move in ("g1f3", "g8f6", "f3g1", "f6g8") * 2:
            restored.submit_move(move)
        assert restored.result.reason.value == "fivefold_repetition"
    assert not game.is_over


def test_equal_boards_do_not_erase_different_rule_history():
    grammar = "CHALLENGE(ACHIEVE(EQ(TO(T),f3)))"
    first, second = ChessGame(grammar, chess.WHITE), ChessGame(grammar, chess.WHITE)
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        first.submit_move(move)
    for move in ("b1c3", "b8c6", "c3b1", "c6b8"):
        second.submit_move(move)
    assert first.board.fen() == second.board.fen()
    assert first.snapshot().challenge_progress != second.snapshot().challenge_progress
    assert from_snapshot(first.snapshot()).snapshot() == first.snapshot()
    assert from_snapshot(second.snapshot()).snapshot() == second.snapshot()
    with pytest.raises(ValueError, match="inconsistent"):
        from_snapshot(replace(first.snapshot(), challenge_progress=second.snapshot().challenge_progress))
    with pytest.raises(ValueError, match="initial_fen"):
        from_snapshot(replace(first.snapshot(), initial_fen=None))


@pytest.mark.parametrize("mirror", [False, True])
def test_search_takes_mate_for_both_colors_without_mutating_game(mirror):
    board = chess.Board("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    if mirror:
        board = board.mirror()
    game = ChessGame("CHALLENGE()", board.turn, board.fen())
    before = game.snapshot()
    agent = MCTSAgent(SearchConfig(simulations=8), seed=7)
    result = agent.search(game)
    board.push_uci(result.move)
    assert board.is_checkmate()
    assert game.snapshot() == before
    assert result.value == 1
    assert sum(result.visits.values()) == 8
    assert sum(result.policy.values()) == pytest.approx(1)
    assert agent.choose_move(before) in before.legal_moves


def test_search_opponent_can_win_by_failing_self_challenge():
    game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T),OPP),EQ(TO(T),e5))))", chess.WHITE)
    game.submit_move("e2e4")
    result = MCTSAgent(SearchConfig(simulations=4)).search(game)
    assert result.move == "e7e5"
    game.submit_move(result.move)
    assert terminal_value(game, chess.BLACK) == 1
    assert terminal_value(game, chess.WHITE) == -1


def test_adversarial_backup_sees_loss_after_opponents_reply():
    class ReplyEvaluator:
        def evaluate(self, game, moves):
            chosen = "e7e5" if game.board.turn == chess.BLACK else moves[0]
            return {move: float(move == chosen) for move in moves}, 0.0

    grammar = ("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),NEQ(TO(T),e4))),"
               "FORBID(AND(EQ(ACTOR(T),OPP),EQ(TO(T),e5))))")
    game = ChessGame(grammar, chess.WHITE)
    result = MCTSAgent(SearchConfig(simulations=8), ReplyEvaluator()).search(game)
    assert result.move == "e2e4"
    assert result.value == pytest.approx(-7 / 8)


def test_terminal_objective_is_not_replaced_by_ordinary_checkmate():
    game = ChessGame("CHALLENGE(ACHIEVE(CAPTURE(T)))", chess.WHITE,
                     "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    result = MCTSAgent(SearchConfig(simulations=4)).search(game)
    assert result.move in game.snapshot().compliant_moves
    assert result.move != "g6g7"


def test_noise_and_temperature_are_seeded_and_keep_mask():
    first = MCTSAgent(SearchConfig(simulations=8), seed=42).search(ChessGame(), add_noise=True, temperature=.2)
    second = MCTSAgent(SearchConfig(simulations=8), seed=42).search(ChessGame(), add_noise=True, temperature=.2)
    assert first.move == second.move
    assert first.visits == second.visits


@pytest.mark.parametrize("kwargs", [{"simulations": 0}, {"max_depth": 0}, {"c_puct": float("nan")},
                                    {"noise_fraction": 2}, {"dirichlet_alpha": 0}])
def test_invalid_search_settings_are_rejected(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


def test_terminal_search_is_rejected():
    with pytest.raises(ValueError, match="terminal"):
        MCTSAgent().search(ChessGame(fen="7k/8/8/8/8/8/8/K7 w - - 0 1"))


@pytest.mark.parametrize("fen,move", [
    ("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", "e1g1"),
    ("4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1", "e5d6"),
    ("4k3/P7/8/8/8/8/8/4K3 w - - 0 1", "a7a8n"),
])
def test_branch_special_moves_match_python_chess(fen, move):
    original = ChessGame(fen=fen)
    branch = clone_game(original)
    expected = chess.Board(fen)
    expected.push_uci(move)
    branch.submit_move(move)
    assert branch.board.fen() == expected.fen()
    assert original.board.fen() == chess.Board(fen).fen()


def test_truncated_games_do_not_get_fake_draw_targets():
    pytest.importorskip("torch")
    from chess_app.mcts.train import collect_game

    samples, record = collect_game(ChessGame(), MCTSAgent(SearchConfig(simulations=1)), max_plies=1, seed=3)
    assert not samples
    assert record["outcome"] == "truncated"
    assert record["discarded_samples"] == 1
    assert "value_target" not in record["trace"][0]


def test_wall_time_cutoff_does_not_create_value_targets(monkeypatch):
    pytest.importorskip("torch")
    import itertools
    import chess_app.mcts.train as training

    clock = itertools.count()
    monkeypatch.setattr(training, "perf_counter", lambda: float(next(clock)))
    samples, record = training.collect_game(ChessGame(), MCTSAgent(), max_plies=80, seed=2, max_seconds=.1)
    assert not samples and not record["moves"]
    assert record["outcome"] == "truncated" and record["cutoff"] == "wall_time_limit"


def test_reward_machine_failure_supplies_opposite_training_targets():
    torch = pytest.importorskip("torch")
    from chess_app.mcts.network import PolicyValueNet
    from chess_app.mcts.train import collect_game, optimize

    game = ChessGame("CHALLENGE(WITHIN(2,AND(EQ(ACTOR(T),SELF),CAPTURE(T))))", chess.WHITE)
    samples, record = collect_game(game, MCTSAgent(SearchConfig(simulations=2)), max_plies=8, seed=5)
    assert record["outcome"] == "completed"
    assert record["reason"] == "challenge_violation"
    assert record["winner"] == chess.BLACK
    assert [sample.value for sample in samples] == [-1.0, 1.0]
    torch.set_num_threads(1)
    torch.manual_seed(12)
    model = PolicyValueNet()
    before = model.value[2].weight.detach().clone()
    losses = optimize(model, torch.optim.Adam(model.parameters(), lr=.001), samples,
                      epochs=1, batch_size=2, device="cpu", rng=random.Random(12))
    assert losses["updates"] == 1
    assert not torch.equal(before, model.value[2].weight)


def test_network_learns_search_targets_and_checkpoints_are_separate(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.network import NeuralEvaluator, PolicyValueNet, load_checkpoint, save_checkpoint
    from chess_app.mcts.train import collect_game, optimize

    torch.set_num_threads(1)
    torch.manual_seed(4)
    model = PolicyValueNet()
    game = ChessGame("CHALLENGE()", chess.WHITE, "7k/5K2/6Q1/8/8/8/8/8 w - - 0 1")
    samples, record = collect_game(game, MCTSAgent(SearchConfig(simulations=4)), max_plies=2, seed=4)
    assert record["outcome"] == "completed" and samples[0].value == 1
    starting = ChessGame("CHALLENGE()", chess.WHITE, record["initial_fen"])
    moves = tuple(move.uci() for move in starting.compliant_moves())
    evaluator = NeuralEvaluator(model)
    before, _ = evaluator.evaluate(starting, moves)
    optimizer = torch.optim.Adam(model.parameters(), lr=.005)
    losses = optimize(model, optimizer, samples, epochs=5, batch_size=2, device="cpu", rng=random.Random(4))
    after, _ = evaluator.evaluate(starting, moves)
    target = record["moves"][0]
    assert after[target] > before[target]
    assert losses["updates"] == 5
    path = tmp_path / "new.pt"
    save_checkpoint(path, model, optimizer=optimizer)
    restored, document = load_checkpoint(path)
    assert "optimizer" in document
    actual, _ = NeuralEvaluator(restored).evaluate(starting, moves)
    assert actual == pytest.approx(after)
    with pytest.raises(FileExistsError):
        save_checkpoint(path, restored)
    wrong = tmp_path / "wrong.pt"
    torch.save({"schema": {}}, wrong)
    with pytest.raises(ValueError, match="incompatible"):
        load_checkpoint(wrong)


def test_match_evaluation_pairs_colors_and_keeps_cutoffs_separate():
    pytest.importorskip("gymnasium")
    from chess_app.mcts.validation import evaluate_matches
    from chess_app.rl.challenges import load_challenges
    from chess_app.rl.opponents import make_opponent

    report = evaluate_matches(lambda seed: make_opponent("random", seed), load_challenges(["standard"]),
                              games=2, max_plies=1, verbose=False)
    assert report["summary"]["truncated"] == 2
    assert report["summary"]["draws"] == 0
    assert report["summary"]["score_completed"] is None
    assert [row["color"] for row in report["episodes"]] == ["white", "black"]
    assert report["episodes"][0]["opening"] == report["episodes"][1]["opening"]


def test_gate_cannot_pass_from_tactics_or_tiny_match_alone():
    pytest.importorskip("gymnasium")
    from chess_app.mcts.validation import strength_gate

    summary = {"games": 4, "agent_errors": 0, "completion_rate": 1, "score_lower_bound_95": .9}
    matches = {name: {"summary": summary} for name in ("random", "material")}
    gate = strength_gate({"positions": 20, "accuracy": 1.0}, matches)
    assert not gate["passed"]
    assert any("40" in reason for reason in gate["reasons"])
    summary["games"] = 40
    assert strength_gate({"positions": 20, "accuracy": 1.0}, matches)["passed"]


def test_training_cli_exercises_teacher_selfplay_resume_and_create_only(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.__main__ import main
    from chess_app.mcts.network import load_checkpoint

    output = tmp_path / "run"
    arguments = ["train", "--output", str(output), "--curriculum", "mates", "--iterations", "2",
                 "--games-per-iteration", "2", "--epochs", "1", "--mate-positions", "20",
                 "--simulations", "2", "--threads", "1"]
    assert main(arguments) == 0
    summary = json.loads((output / "summary.json").read_text())
    assert summary["completed_games"] == 4 and summary["optimizer_updates"] == 2
    assert not summary["playing_strength_validated"]
    records = [json.loads(line) for line in (output / "experience.jsonl").read_text().splitlines()]
    assert records[0]["source"] == "heuristic_mcts"
    assert records[-1]["source"] == "neural_mcts"
    initial, _ = load_checkpoint(output / "initial.pt")
    final, _ = load_checkpoint(output / "final.pt")
    assert any(not torch.equal(initial.state_dict()[key], value) for key, value in final.state_dict().items())
    with pytest.raises(SystemExit):
        main(arguments)
    continued = tmp_path / "continued"
    arguments[arguments.index(str(output))] = str(continued)
    assert main(arguments + ["--resume", str(output / "final.pt")]) == 0
    assert (continued / "final.pt").is_file()
    mismatched = tmp_path / "mismatched"
    arguments[arguments.index(str(continued))] = str(mismatched)
    from chess_app.rl.mate_positions import generate_suite, write_suite

    other_suite = tmp_path / "other-suite.json"
    write_suite(other_suite, generate_suite(20, 73))
    with pytest.raises(SystemExit):
        main(arguments + ["--resume", str(output / "final.pt"), "--suite", str(other_suite)])
    assert not mismatched.exists()


def test_pipeline_writes_evidence_and_stops_at_failed_strength_gate(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.__main__ import main

    output = tmp_path / "pipeline"
    assert main(["pipeline", "--output", str(output), "--iterations", "1",
                 "--games-per-iteration", "2", "--epochs", "1", "--curriculum", "mates",
                 "--mate-positions", "20", "--simulations", "1", "--games", "2",
                 "--max-plies", "1", "--threads", "1"]) == 2
    report = json.loads((output / "validation.json").read_text())
    assert not report["gate"]["passed"]
    assert not report["gate"]["automatic_large_training_started"]
    assert report["policy_only_tactics"] is not None
    assert (output / "training" / "final.pt").is_file()
    assert (output / "benchmark.json").is_file()
    assert (output / "data_status.json").is_file()


def test_checkpoint_validation_rejects_a_different_position_split(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.__main__ import main
    from chess_app.mcts.io import suite_fingerprint
    from chess_app.mcts.network import PolicyValueNet, save_checkpoint
    from chess_app.rl.mate_positions import generate_suite, write_suite

    model = tmp_path / "checkpoint.pt"
    save_checkpoint(model, PolicyValueNet(), metadata={"suite_sha256": suite_fingerprint(generate_suite(20, 1))})
    different = tmp_path / "different.json"
    write_suite(different, generate_suite(20, 2))
    output = tmp_path / "report.json"
    with pytest.raises(SystemExit):
        main(["validate", "--agent", "neural", "--model", str(model), "--suite", str(different),
              "--output", str(output), "--simulations", "1", "--games", "2", "--max-plies", "1"])
    assert not output.exists()


def test_training_refuses_to_publish_a_final_model_without_gradient_updates(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("gymnasium")
    from chess_app.mcts.__main__ import main

    output = tmp_path / "no-outcomes"
    with pytest.raises(SystemExit):
        main(["train", "--output", str(output), "--curriculum", "games", "--iterations", "1",
              "--games-per-iteration", "1", "--epochs", "1", "--mate-positions", "20",
              "--simulations", "1", "--max-plies", "1", "--threads", "1"])
    summary = json.loads((output / "summary.json").read_text())
    assert summary["optimizer_updates"] == 0
    assert summary["training_signal"]["completed_full_games"] == 0
    assert not (output / "final.pt").exists()
