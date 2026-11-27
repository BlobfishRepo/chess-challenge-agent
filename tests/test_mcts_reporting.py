"""Plots must preserve source data and distinguish fixed errors from actual learning."""
import csv
import hashlib
import json
from pathlib import Path

import pytest

from chess_app.mcts.reporting import dashboard_html, export_report, load_run

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "artifacts/mcts/remote-bootstrap-v1"


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


def fixture_run(tmp_path):
    run = tmp_path / "research-run"
    run.mkdir()
    write_json(run / "configuration.json", {"value_evaluator": "heuristic", "arguments": {"seed": 42},
                                            "code_revision": "fixture-not-a-training-result"})
    write_json(run / "initial_validation.json", {"accuracy": .75})
    for iteration in (1, 2):
        games = [
            {"challenge": "capture_within_20", "outcome": "completed", "winner": False,
             "challenged_color": True, "reason": "challenge_violation", "samples": 3,
             "initial_fen": "8/8/8/8/8/8/8/8 w - - 0 1", "moves": ["a", "b", "c"], "seconds": 9},
            {"challenge": "no_queen", "outcome": "completed", "winner": None,
             "reason": "stalemate", "samples": 2, "moves": ["a", "b"], "seconds": 4},
            {"challenge": "no_queen", "outcome": "truncated", "cutoff": "wall_time_limit",
             "winner": None, "samples": 0, "moves": ["a"] * 7, "seconds": 30},
        ]
        write_json(run / f"iteration-{iteration:04d}.json", {
            "iteration": iteration, "episodes": games, "losses": {"updates": 3, "policy_loss": 2 / iteration,
                                                                    "policy_kl": .5 / iteration, "value_loss": .4},
            "policy_only_validation": {"accuracy": 1}, "phase_seconds": {"self_play": 43, "optimization": 2},
            "replay_samples": 5 * iteration, "teacher_replay_samples": 2, "elapsed_seconds": 45 * iteration})
    return run


def test_reporting_separates_completion_from_rm_success_and_never_labels_cutoffs(tmp_path):
    run = fixture_run(tmp_path)
    data = load_run(run)
    assert data["value_evaluator"] == "heuristic"
    first = data["iterations"][0]
    assert first["completed"] == 2 and first["truncated"] == 1
    assert first["completion_rate"] == pytest.approx(2 / 3)
    assert (first["target_win"], first["target_draw"], first["target_loss"]) == (1, 2, 2)
    assert data["iterations"][-1]["cumulative_updates"] == 6
    capture = next(row for row in data["challenges"] if row["challenge"] == "capture_within_20")
    assert capture["completed"] == 2 and capture["rm_losses"] == 2
    assert data["termination_reasons"]["wall_time_limit"] == 2
    assert any("disabled" in note for note in data["notes"])


def test_live_reader_tolerates_only_the_newest_partial_report_and_keeps_missing_metrics_missing(tmp_path):
    run = fixture_run(tmp_path)
    (run / "iteration-0003.json").write_text('{"iteration":', encoding="utf-8")
    data = load_run(run)
    assert len(data["iterations"]) == 2 and data["warnings"]
    assert data["iterations"][0]["validation_seconds"] is None
    (run / "iteration-0001.json").write_text('{"iteration":', encoding="utf-8")
    with pytest.raises(ValueError, match="completed iteration"):
        load_run(run)


def test_dashboard_escapes_embedded_data(tmp_path):
    data = load_run(fixture_run(tmp_path))
    data["run"] = "</script><script>alert(1)</script>"
    html = dashboard_html(data)
    assert data["run"] not in html and "\\u003c/script>" in html
    assert "Fixed heuristic value error" in html


def test_dashboard_serves_updated_reports_read_only_on_loopback(tmp_path):
    import threading
    from urllib.request import urlopen
    from chess_app.mcts.reporting import dashboard_server

    run = fixture_run(tmp_path)
    before = {path: path.read_bytes() for path in run.iterdir()}
    with dashboard_server(run, 0) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_port}"
            with urlopen(url + "/data.json", timeout=5) as response:
                assert response.headers["Cache-Control"] == "no-store"
                assert len(json.load(response)["iterations"]) == 2
            with urlopen(url, timeout=5) as response:
                assert b"MCTS training diagnostics" in response.read()
            # A newly completed iteration is visible without restarting the viewer.
            extra = json.loads((run / "iteration-0002.json").read_text())
            extra["iteration"] = 3
            write_json(run / "iteration-0003.json", extra)
            with urlopen(url + "/data.json", timeout=5) as response:
                assert len(json.load(response)["iterations"]) == 3
            assert all(path.read_bytes() == raw for path, raw in before.items())
        finally:
            server.shutdown()
            thread.join(timeout=5)


def test_exports_are_vector_and_raster_create_only_and_include_provenance(tmp_path):
    pytest.importorskip("matplotlib")
    run = fixture_run(tmp_path)
    before = {path: path.read_bytes() for path in run.iterdir()}
    output = tmp_path / "figures"
    export_report(run, output)
    for name in ("overview", "policy", "value", "mates", "completion", "targets", "challenges", "runtime"):
        assert (output / f"{name}.png").read_bytes().startswith(b"\x89PNG")
        assert b"<svg" in (output / f"{name}.svg").read_bytes()
        assert (output / f"{name}.pdf").read_bytes().startswith(b"%PDF")
    assert "Fixed heuristic error (not trained)" in (output / "value.svg").read_text()
    with (output / "iterations.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert rows[0]["target_draw"] == "2" and rows[-1]["cumulative_updates"] == "6"
    manifest = json.loads((output / "manifest.json").read_text())
    for path, raw in before.items():
        assert path.read_bytes() == raw
        assert manifest["source_sha256"][str(path.resolve())] == hashlib.sha256(raw).hexdigest()
    with pytest.raises(FileExistsError):
        export_report(run, output)


def test_evaluation_export_keeps_losses_draws_and_cutoffs_distinct(tmp_path):
    pytest.importorskip("matplotlib")
    run = fixture_run(tmp_path)
    evaluation = tmp_path / "comparison.json"
    summary = {"games": 4, "wins": 1, "draws": 1, "losses": 1, "truncated": 1, "agent_errors": 0}
    write_json(evaluation, {"matches": {"parent": {"summary": summary, "by_challenge": {"standard": summary}}}})
    output = tmp_path / "with-evaluation"
    data = export_report(run, output, evaluations=[evaluation])
    assert data["evaluations"][0]["truncated"] == 1
    assert (output / "evaluation.pdf").exists() and (output / "evaluations.csv").exists()


def test_training_exports_and_guard_preserve_fixed_heuristic_values(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("matplotlib")
    from chess_app.mcts.__main__ import main
    from chess_app.mcts.network import enable_learned_value, load_checkpoint, save_checkpoint

    common = ["--suite", str(BUNDLE / "positions.json"), "--curriculum", "mates", "--iterations", "1",
              "--games-per-iteration", "2", "--bootstrap-iterations", "0", "--simulations", "1",
              "--epochs", "1", "--threads", "1", "--max-plies", "4", "--require-heuristic-values"]
    output = tmp_path / "training"
    assert main(["train", "--resume", str(BUNDLE / "final.pt"), "--output", str(output),
                 "--training-plots", *common]) == 0
    model, _ = load_checkpoint(output / "final.pt")
    assert model.value_scale == 0
    assert (output / "plots/iteration-0001/overview.pdf").exists()
    assert (output / "plots/final/policy.svg").exists()
    metrics = load_run(output)
    assert metrics["value_evaluator"] == "heuristic"
    assert metrics["iterations"][0]["policy_kl"] is not None
    assert metrics["configuration"]["parent_checkpoint_sha256"]
    candidate = tmp_path / "learned.pt"
    model, document = load_checkpoint(BUNDLE / "final.pt")
    save_checkpoint(candidate, enable_learned_value(model), metadata=document["metadata"])
    forbidden = tmp_path / "refused"
    with pytest.raises(SystemExit):
        main(["train", "--resume", str(candidate), "--output", str(forbidden), *common])
    assert not forbidden.exists()


def test_optimizer_metrics_weight_uneven_batches_by_positions():
    torch = pytest.importorskip("torch")
    import random
    from chess_app.mcts.network import PolicyValueNet
    from chess_app.mcts.train import Sample, optimize, sample_predictions
    from chess_app.core import ChessGame
    from chess_app.rl.observations import encode_observation

    torch.set_num_threads(1)
    model = PolicyValueNet()
    obs = encode_observation(ChessGame().snapshot())
    samples = [Sample(obs, [0, 1], list(p), value)
               for p, value in [((1., 0.), 1.), ((.5, .5), 0.), ((.2, .8), -1.)]]
    _, values, _, _ = sample_predictions(model, samples, "cpu")
    logits, _, mask, target = sample_predictions(model, samples, "cpu")
    expected = -(target * logits.masked_fill(~mask, -1e9).log_softmax(1)).sum(1).mean().item()
    report = optimize(model, torch.optim.SGD(model.parameters(), lr=0), samples,
                      epochs=1, batch_size=2, device="cpu", rng=random.Random(3))
    assert report["policy_loss"] == pytest.approx(expected, abs=1e-6)
    assert report["value_loss"] == pytest.approx(float(((values.detach() - torch.tensor([1., 0., -1.])) ** 2).mean()), abs=1e-6)
    assert report["observations"] == 3
    assert report["policy_kl"] >= 0 and report["target_entropy"] > 0
