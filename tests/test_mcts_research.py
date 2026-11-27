"""Fixed diagnostics must not train on their targets or inflate experimental evidence."""
import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from chess_app.mcts.research import FixedPolicyValidation, board_key, paired_score_interval
from chess_app.mcts.io import suite_fingerprint
from chess_app.mcts.network import load_checkpoint
from chess_app.rl.mate_positions import load_suite

BUNDLE = Path(__file__).resolve().parents[1] / "artifacts/mcts/remote-bootstrap-v1"


def test_fixed_validation_never_changes_weights_or_admits_reserved_board_under_other_rules():
    torch.set_num_threads(1)
    diagnostic = FixedPolicyValidation(BUNDLE / "teacher.npz", suite_fingerprint(load_suite(BUNDLE / "positions.json")))
    assert len(diagnostic.validation) == 598 and len(diagnostic.train) == 2228
    reserved = diagnostic.validation[0]
    from copy import deepcopy
    under_other_rules = deepcopy(reserved)
    under_other_rules.observation["grammar"][:] = 0
    under_other_rules.observation["metadata"][1] = 1 - under_other_rules.observation["metadata"][1]
    under_other_rules.observation["metadata"][6:] = 0
    assert board_key(under_other_rules.observation) == board_key(reserved.observation)
    assert not diagnostic.exclude_reserved([under_other_rules])
    assert len(diagnostic.exclude_reserved(diagnostic.train)) == len(diagnostic.train)
    model, _ = load_checkpoint(BUNDLE / "final.pt")
    model.train()
    before = {key: weight.clone() for key, weight in model.state_dict().items()}
    first = diagnostic.measure(model, device="cpu", batch_size=128)
    second = diagnostic.measure(model, device="cpu", batch_size=67)
    assert first["validation"]["cross_entropy"] == pytest.approx(second["validation"]["cross_entropy"], abs=1e-6)
    assert first["validation"]["policy_kl"] >= 0
    assert model.training and all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    assert all(p.grad is None for p in model.parameters())


def test_paired_intervals_are_wide_for_small_samples_and_cutoffs_are_not_draws():
    episodes = [{"seed": 1, "color": "white", "outcome": "win"},
                {"seed": 1, "color": "black", "outcome": "truncated"}]
    interval = paired_score_interval(episodes)
    assert interval["score"] == .5 and interval["pairs"] == 1
    assert interval["lower"] == 0 and interval["upper"] == 1
    with pytest.raises(ValueError, match="paired-color"):
        paired_score_interval(episodes[:1])


def test_real_training_logs_fixed_validation_and_initial_periodic_final_matches(tmp_path, monkeypatch):
    from chess_app.mcts.__main__ import main
    from chess_app.mcts.reporting import load_run
    import chess_app.mcts.train as trainer

    reserved = FixedPolicyValidation(BUNDLE / "teacher.npz", suite_fingerprint(load_suite(BUNDLE / "positions.json"))).reserved
    optimize = trainer.optimize

    def audited_optimize(model, optimizer, samples, **kwargs):
        assert not any(board_key(sample.observation) in reserved for sample in samples)
        return optimize(model, optimizer, samples, **kwargs)

    monkeypatch.setattr(trainer, "optimize", audited_optimize)

    output = tmp_path / "training"
    assert main(["train", "--resume", str(BUNDLE / "final.pt"), "--suite", str(BUNDLE / "positions.json"),
        "--output", str(output), "--require-heuristic-values", "--teacher-replay", str(BUNDLE / "teacher.npz"),
        "--policy-validation", str(BUNDLE / "teacher.npz"), "--curriculum", "mates", "--iterations", "2",
        "--games-per-iteration", "2", "--simulations", "1", "--epochs", "1", "--threads", "1",
        "--max-plies", "1", "--bootstrap-iterations", "0", "--checkpoint-eval-every", "2",
        "--checkpoint-eval-games", "2", "--checkpoint-challenge-games", "2",
        "--challenge", "capture_within_20"]) == 0
    assert (output / "benchmarks/iteration-0000/summary.json").exists()
    assert not (output / "benchmarks/iteration-0001").exists()
    assert (output / "benchmarks/iteration-0002/summary.json").exists()
    data = load_run(output)
    assert data["configuration"]["teacher_replay_sha256"] == data["configuration"]["fixed_policy_validation"]["corpus_sha256"]
    assert data["initial_policy_validation"]["validation"]["samples"] == 598
    assert all(r["fixed_validation_ce"] is not None for r in data["iterations"])
    assert {r["iteration"] for r in data["strength"]} == {0, 2}
    for name in ("standard-parent", "standard-heuristic", "challenges-parent", "challenges-heuristic"):
        initial = json.loads((output / f"benchmarks/iteration-0000/{name}.json").read_text())
        final = json.loads((output / f"benchmarks/iteration-0002/{name}.json").read_text())
        assert [r["opening"] for r in initial["episodes"]] == [r["opening"] for r in final["episodes"]]
        assert initial["summary"]["truncated"] == 2 and initial["summary"]["draws"] == 0
    model, _ = load_checkpoint(output / "final.pt")
    assert model.value_scale == 0


def seed_fixture(tmp_path, seed, values, *, parent="same-parent", iterations=(1, 2)):
    path = tmp_path / f"seed-{seed}"
    path.mkdir()
    config = {"arguments": {"seed": seed, "iterations": 2}, "parent_checkpoint_sha256": parent,
              "fixed_policy_validation": {"corpus_sha256": "same-corpus"}, "value_evaluator": "heuristic"}
    (path / "configuration.json").write_text(json.dumps(config))
    for iteration, value in zip(iterations, values):
        record = {"iteration": iteration, "episodes": [], "losses": {}, "policy_validation": {
            "training_reference": {"cross_entropy": value - .1}, "validation": {"cross_entropy": value}}}
        (path / f"iteration-{iteration:04d}.json").write_text(json.dumps(record))
    return path


def test_seed_report_requires_distinct_comparable_runs_and_uses_actual_sample_sd(tmp_path):
    from chess_app.mcts.research_report import aggregate_runs

    a = seed_fixture(tmp_path, 101, [1., 2.])
    b = seed_fixture(tmp_path, 202, [3., 4.])
    c = seed_fixture(tmp_path, 303, [5.], iterations=(1,))
    report = aggregate_runs([a, b, c])
    point = next(r for r in report["curves"] if r["series"] == "fixed_validation_ce")
    assert point == {"series": "fixed_validation_ce", "iteration": 1, "seeds": 3, "mean": 3., "sample_sd": 2.}
    assert {r["iteration"] for r in report["curves"]} == {1}
    assert "not a confidence interval" in report["band"]
    with pytest.raises(ValueError, match="distinct"):
        aggregate_runs([a, a])
    with pytest.raises(ValueError, match="at least two"):
        aggregate_runs([a])
    different = seed_fixture(tmp_path, 404, [1., 2.], parent="different-parent")
    with pytest.raises(ValueError, match="runs differ"):
        aggregate_runs([a, different])
    config = json.loads((b / "configuration.json").read_text())
    config["teacher_replay_samples"] = 10
    (b / "configuration.json").write_text(json.dumps(config))
    with pytest.raises(ValueError, match="training teacher-corpus hash"):
        aggregate_runs([a, b])


def test_seed_export_has_paper_formats_and_create_only_data(tmp_path):
    pytest.importorskip("matplotlib")
    from chess_app.mcts.research_report import export_seed_report

    a = seed_fixture(tmp_path, 101, [1., 2.])
    b = seed_fixture(tmp_path, 202, [2., 3.])
    for run, score in ((a, .2), (b, .8)):
        path = run / "benchmarks/iteration-0001"
        path.mkdir(parents=True)
        summary = {"games": 40, "wins": round(40 * score), "losses": round(40 * (1-score)),
                   "draws": 0, "truncated": 0, "score_all": score, "completion_rate": 1.,
                   "score_interval": {"lower": 0., "upper": 1.}}
        match = {"summary": summary, "score_interval": summary["score_interval"],
                 "by_challenge": {"standard": summary}}
        (path / "summary.json").write_text(json.dumps({"iteration": 1,
            "matches": {"standard-parent": match, "challenges-parent": match}}))
    output = tmp_path / "paper"
    export_seed_report([a, b], output)
    assert (output / "seed_comparison.pdf").read_bytes().startswith(b"%PDF")
    assert b"<svg" in (output / "seed_comparison.svg").read_bytes()
    assert (output / "curves.csv").exists() and (output / "seed_curves.csv").exists()
    assert (output / "challenge_seed_comparison.pdf").read_bytes().startswith(b"%PDF")
    with pytest.raises(FileExistsError):
        export_seed_report([a, b], output)
