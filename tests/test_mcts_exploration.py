"""Exploration must affect search, preserve exact rules, and never contaminate evaluation."""
from dataclasses import replace
import json
from pathlib import Path

import chess
import pytest

from chess_app.core import ChessGame
from chess_app.mcts.exploration import NoveltyMemory, guide_root, novelty_key, rule_progress, subgoal_status
from chess_app.mcts.search import MCTSAgent, Node, SearchConfig


def test_novelty_shares_deadline_concepts_but_not_predicates_or_progress():
    a = ChessGame("CHALLENGE(WITHIN(20,CAPTURE(T)))", chess.WHITE)
    b = ChessGame("CHALLENGE(WITHIN(40,CAPTURE(T)))", chess.WHITE)
    c = ChessGame("CHALLENGE(WITHIN(20,CHECK(T)))", chess.WHITE)
    assert novelty_key(a) == novelty_key(b) != novelty_key(c)
    memory = NoveltyMemory(capacity=2)
    assert memory.observe(a) == 1
    assert memory.peek(b) == pytest.approx(2 ** -.5)
    a._board.halfmove_clock = 25
    a._board.fullmove_number = 30
    assert novelty_key(a) == novelty_key(b)
    a.submit_move("e2e4")
    memory.observe(a)
    memory.observe(c)
    assert len(memory.counts) == 2
    achieved = ChessGame("CHALLENGE(ACHIEVE(EQ(TO(T),f3)))", chess.WHITE)
    untouched = ChessGame("CHALLENGE(ACHIEVE(EQ(TO(T),f3)))", chess.WHITE)
    for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
        achieved.submit_move(move)
    for move in ("b1c3", "b8c6", "c3b1", "c6b8"):
        untouched.submit_move(move)
    assert achieved.board.fen() == untouched.board.fen()
    assert novelty_key(achieved) != novelty_key(untouched)


def test_multi_policy_rollouts_are_isolated_and_never_increment_real_counts():
    game = ChessGame("CHALLENGE(WITHIN(20,CAPTURE(T)))", chess.WHITE)
    memory = NoveltyMemory()
    memory.observe(game)
    before, counts = game.snapshot(), dict(memory.counts)
    config = SearchConfig(simulations=4, rollout_policies=("policy", "heuristic", "challenge"),
                          rollout_depth=1, rollout_candidates=2, rm_progress_weight=.15)
    result = MCTSAgent(config, novelty=memory, novelty_weight=.03, seed=11).search(game)
    assert result.diagnostics["rollouts"] == 6
    assert result.diagnostics["rollout_plies"] == 6
    assert sum(result.visits.values()) == 4
    assert sum(result.policy.values()) == pytest.approx(1)
    assert game.snapshot() == before and dict(memory.counts) == counts


def test_rollouts_find_adversarial_rm_terminal_and_terminal_states_earn_no_novelty():
    game = ChessGame("CHALLENGE(FORBID(AND(EQ(ACTOR(T),SELF),NEQ(TO(T),e4))),"
                     "FORBID(AND(EQ(ACTOR(T),OPP),EQ(TO(T),e5))))", chess.WHITE)
    config = SearchConfig(simulations=2, rollout_policies=("challenge",), rollout_depth=1)
    agent = MCTSAgent(config, novelty=NoveltyMemory(), novelty_weight=.25)
    node = Node(game)
    agent._expand(node)
    stats = guide_root(agent, node)
    assert stats["rollout_terminals"] == stats["rollout_rm_failures"] == 1
    assert not game.is_over
    game.submit_move("e2e4")
    game.submit_move("e7e5")
    assert game.is_over and game.result.winner == chess.BLACK
    assert agent.novelty.observe(game) == 0 and not agent.novelty.counts


def test_progress_advice_changes_real_search_targets_without_changing_outcomes():
    game = ChessGame("CHALLENGE(ACHIEVE(EQ(TO(T),e4)))", chess.WHITE)

    class EqualEvaluator:
        def evaluate(self, game, moves):
            return dict.fromkeys(moves, 1 / len(moves)), 0.

    # One simulation makes the prior's effect directly observable. No fake visits.
    config = SearchConfig(simulations=1, rollout_candidates=32, rm_progress_weight=1.)
    baseline = MCTSAgent(replace(config, rm_progress_weight=0), EqualEvaluator(), seed=9).search(game)
    advised = MCTSAgent(config, EqualEvaluator(), seed=9).search(game)
    assert advised.move == "e2e4" and advised.policy["e2e4"] == 1
    assert advised.diagnostics["selected_shaping"] == 1.
    assert baseline.diagnostics["selected_shaping"] == 0.
    assert baseline.move != advised.move
    assert not game.is_over and rule_progress(game) == 0


def test_immediate_mate_overrides_all_advice_for_both_colors():
    for board in (chess.Board("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1"),
                  chess.Board("7k/5K2/6Q1/8/8/8/8/8 w - - 0 1").mirror()):
        game = ChessGame("CHALLENGE()", board.turn, board.fen())
        config = SearchConfig(simulations=4, rollout_policies=("challenge",), rm_progress_weight=1.)
        result = MCTSAgent(config, novelty=NoveltyMemory(), novelty_weight=.25).search(game)
        board.push_uci(result.move)
        assert board.is_checkmate() and result.value == 1
        assert result.diagnostics["rollouts"] == 0


def test_zero_advice_weight_preserves_seeded_baseline_including_noise():
    game = ChessGame("CHALLENGE()", chess.WHITE)
    config = SearchConfig(simulations=8)
    plain = MCTSAgent(config, seed=42).search(game, add_noise=True, temperature=.5)
    disabled = MCTSAgent(replace(config, rollout_policies=("policy", "challenge"), rollout_weight=0),
                         novelty=NoveltyMemory(), novelty_weight=.25, seed=42).search(
                             game, add_noise=True, temperature=.5)
    assert plain.move == disabled.move and plain.visits == disabled.visits
    assert disabled.diagnostics["rollouts"] == 0


def test_novelty_changes_visit_targets_but_evaluation_factories_ignore_training_bonus():
    from types import SimpleNamespace
    from chess_app.mcts.__main__ import make_factory
    from chess_app.mcts.state import clone_game

    class EqualEvaluator:
        def evaluate(self, game, moves):
            return dict.fromkeys(moves, 1 / len(moves)), 0.

    game = ChessGame("CHALLENGE()", chess.WHITE)
    config = SearchConfig(simulations=1, rollout_candidates=32)
    plain = MCTSAgent(config, EqualEvaluator(), seed=9).search(game)
    selected = next(move.uci() for move in game.compliant_moves() if move.uci() != plain.move)
    memory = NoveltyMemory()
    for move in game.compliant_moves():
        branch = clone_game(game)
        branch.submit_move(move)
        if move.uci() != selected:
            memory.counts[novelty_key(branch)] = 100
    result = MCTSAgent(config, EqualEvaluator(), novelty=memory, novelty_weight=.25, seed=9).search(game)
    assert result.move == selected and result.policy[selected] == 1
    evaluation = make_factory(SimpleNamespace(agent="heuristic", model=None, simulations=1, novelty_weight=.25))(9)
    assert evaluation.novelty is None and evaluation.novelty_weight == 0


@pytest.mark.parametrize("kwargs", [dict(rollout_policies=("wrong",)), dict(rollout_depth=-1),
    dict(rollout_policies=("policy", "policy")), dict(rm_progress_weight=float("nan")),
    dict(rollout_candidates=0), dict(rollout_weight=9)])
def test_invalid_advice_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        SearchConfig(**kwargs)


def test_real_short_training_logs_rewards_and_decays_novelty(tmp_path):
    torch = pytest.importorskip("torch")
    from chess_app.mcts.__main__ import main, make_factory
    from chess_app.mcts.reporting import load_run
    from chess_app.mcts.network import load_checkpoint

    bundle = Path(__file__).resolve().parents[1] / "artifacts/mcts/remote-bootstrap-v1"
    output = tmp_path / "short"
    assert main(["train", "--resume", str(bundle / "final.pt"), "--suite", str(bundle / "positions.json"),
        "--teacher-replay", str(bundle / "teacher.npz"), "--policy-validation", str(bundle / "teacher.npz"),
        "--output", str(output), "--curriculum", "short", "--iterations", "2", "--games-per-iteration", "4",
        "--bootstrap-iterations", "0", "--simulations", "4", "--threads", "1", "--epochs", "1",
        "--batch-size", "128", "--max-plies", "6", "--max-game-seconds", "30",
        "--rollout-policy", "challenge", "--rollout-policy", "heuristic", "--rollout-depth", "1",
        "--rollout-candidates", "2", "--rm-progress-weight", ".15", "--novelty-weight", ".03"]) == 0
    data = load_run(output)
    first, last = data["iterations"]
    assert first["rollouts_per_decision"] > 0
    assert first["novelty_bonus"] > 0 and last["novelty_bonus"] == 0
    assert all(r["terminal_return"] is not None for r in data["episodes"])
    assert data["configuration"]["exploration"]["evaluation"].startswith("novelty disabled")
    model, _ = load_checkpoint(output / "final.pt")
    assert model.value_scale == 0 and (output / "final.pt").is_file()
    assert first["cumulative_updates"] > 0
    assert data["initial_policy_validation"]["validation"]["samples"] == 598


def test_cutoff_has_no_task_return_and_rm_rewards_do_not_change_terminal_targets():
    pytest.importorskip("torch")
    from chess_app.mcts.train import collect_game

    game = ChessGame("CHALLENGE(ACHIEVE(EQ(TO(T),e4)))", chess.WHITE)
    samples, row = collect_game(game, MCTSAgent(SearchConfig(simulations=1)), max_plies=1, seed=2)
    assert not samples and row["reward_diagnostics"]["terminal_return"] is None
    assert row["outcome"] == "truncated"


def test_subgoal_denominators_and_selected_shaping_are_real_measurements():
    pytest.importorskip("torch")
    from chess_app.mcts.train import collect_game

    safety = ChessGame("CHALLENGE(FORBID(CASTLE(T)))", chess.WHITE)
    assert subgoal_status(safety) == {"subgoals_completed": 0, "subgoals_total": 0, "subgoal_completion": None}
    sequence = ChessGame("CHALLENGE(SEQUENCE(EQ(TO(T),e4),EQ(TO(T),e5)))", chess.WHITE)
    sequence.submit_move("e2e4")
    assert subgoal_status(sequence)["subgoal_completion"] == .5
    sequence.submit_move("e7e5")
    assert subgoal_status(sequence)["subgoal_completion"] == 1

    class EqualEvaluator:
        def evaluate(self, game, moves):
            return dict.fromkeys(moves, 1 / len(moves)), 0.

    agent = MCTSAgent(SearchConfig(simulations=1, rollout_candidates=32, rm_progress_weight=1), EqualEvaluator())
    game = ChessGame("CHALLENGE(ACHIEVE(EQ(TO(T),e4)))", chess.WHITE)
    samples, row = collect_game(game, agent, max_plies=1, seed=0, exploration_plies=0)
    assert not samples  # External cutoff still supplies no optimization sample.
    assert row["reward_diagnostics"]["terminal_return"] is None
    assert row["reward_diagnostics"]["shaping_return"] == 1
    assert row["reward_diagnostics"]["subgoal_completion"] == 1
    assert row["trace"][0]["reward_diagnostics"]["shaping_advice"] == 1


def test_legacy_signals_remain_missing_instead_of_becoming_zero(tmp_path):
    from chess_app.mcts.reporting import load_run

    run = tmp_path / "legacy"
    run.mkdir()
    (run / "iteration-0001.json").write_text(json.dumps({"iteration": 1, "episodes": [{
        "outcome": "completed", "moves": ["e2e4"], "reward_diagnostics": {"terminal_return": 1}}]}))
    row = load_run(run)["iterations"][0]
    assert row["shaping_return"] is None and row["subgoal_completion"] is None
    assert row["return_wins"] == 1 and row["return_missing"] == 0


def test_handled_interrupt_exports_completed_reports_after_saving_checkpoint(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from chess_app.mcts.__main__ import main
    import chess_app.mcts.train as trainer
    import chess_app.mcts.reporting as reporting

    calls, exports = [], []
    original = trainer.collect_game

    def interrupt_second_game(*args, **kwargs):
        calls.append(1)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return original(*args, **kwargs)

    monkeypatch.setattr(trainer, "collect_game", interrupt_second_game)
    monkeypatch.setattr(reporting, "plotting_available", lambda: None)

    def capture_export(run, output, **kwargs):
        if output.name == "interrupted":
            assert (run / "interrupted.pt").is_file()
            assert (run / "iteration-0001.json").is_file()
        exports.append(output.name)

    monkeypatch.setattr(reporting, "export_report", capture_export)
    bundle = Path(__file__).resolve().parents[1] / "artifacts/mcts/remote-bootstrap-v1"
    output = tmp_path / "interrupted"
    with pytest.raises(KeyboardInterrupt):
        main(["train", "--resume", str(bundle / "final.pt"), "--suite", str(bundle / "positions.json"),
              "--teacher-replay", str(bundle / "teacher.npz"), "--output", str(output),
              "--training-plots", "--curriculum", "mates", "--iterations", "2", "--games-per-iteration", "1",
              "--bootstrap-iterations", "0", "--simulations", "1", "--threads", "1", "--epochs", "1",
              "--batch-size", "128", "--max-plies", "2"])
    assert exports == ["iteration-0001", "interrupted"]
    assert not (output / "final.pt").exists()


def test_reward_exports_exclude_cutoffs_from_terminal_mean_and_preserve_sources(tmp_path):
    pytest.importorskip("matplotlib.pyplot")
    from chess_app.mcts.reporting import export_report

    run = tmp_path / "reward-run"
    run.mkdir()
    (run / "configuration.json").write_text(json.dumps({"value_evaluator": "heuristic", "exploration": {"novelty_weight": .03}}))
    (run / "iteration-0001.json").write_text(json.dumps({"iteration": 1, "episodes": [
        {"outcome": "completed", "moves": ["e2e4"], "reward_diagnostics": {
            "terminal_return": 1., "novelty_bonus": 0., "rm_transition_reward": 1., "progress_final": 1.,
            "progress_gain": 1., "rollouts": 2, "rollout_plies": 3,
            "shaping_return": .12, "subgoals_completed": 1, "subgoals_total": 2, "subgoal_completion": .5}},
        {"outcome": "truncated", "moves": ["d2d4"], "reward_diagnostics": {
            "terminal_return": None, "novelty_bonus": .03, "rollouts": 2, "rollout_plies": 3,
            "shaping_return": -.02, "subgoals_total": 0, "subgoal_completion": None}}]}))
    before = {path: path.read_bytes() for path in run.iterdir()}
    output = tmp_path / "plots"
    data = export_report(run, output)
    assert data["iterations"][0]["terminal_return"] == 1
    assert data["iterations"][0]["novelty_bonus"] == .015
    assert data["iterations"][0]["rollouts_per_decision"] == 2
    assert data["iterations"][0]["shaping_return"] == pytest.approx(.05)
    assert data["iterations"][0]["subgoal_completion"] == .5
    for name in ("rewards", "rm_rewards", "rm_transition_rewards", "rollouts", "reward_overview",
                 "terminal_return", "terminal_outcomes", "challenge_failure_rate", "subgoal_completion",
                 "shaping_return", "novelty_bonus"):
        for extension in ("png", "svg", "pdf"):
            assert (output / f"{name}.{extension}").stat().st_size > 500
    assert "terminal_return" in (output / "episodes.csv").read_text()
    assert all(path.read_bytes() == raw for path, raw in before.items())
