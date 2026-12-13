"""A partner must get reproducible inputs or a useful failure before submission."""
import io
import json
import subprocess
import tarfile
from types import SimpleNamespace

import pytest

from chess_app.mcts_training import pipeline


def config_file(tmp_path):
    directory = tmp_path / "configs"
    directory.mkdir()
    for name in ("policy", "corpus", "nnue"):
        (tmp_path / name).write_bytes(name.encode())
    config = {"schema": "core-mcts-pipeline-v1", "project_root": "..",
              "inputs": {name: name for name in ("policy", "corpus", "nnue")},
              "output_root": "outputs", "training": {"seconds": 259200, "rounds": 100000,
              "workers": 8, "device": "cpu", "seed": 42, "rm_residual": True},
              "evaluate": True, "slurm": {"account": "root", "partition": "unlimited"}}
    path = directory / "partner.json"
    path.write_text(json.dumps(config))
    return path


def test_config_is_relative_to_its_location_and_check_does_not_create_outputs(tmp_path):
    config = pipeline.load_config(config_file(tmp_path))
    assert config["inputs"]["policy"] == str(tmp_path / "policy")
    report = pipeline.check(config, files_only=True)
    assert report["input_sha256"]["policy"] == pipeline.sha256(tmp_path / "policy")
    assert not (tmp_path / "outputs").exists()
    config["input_sha256"] = report["input_sha256"]
    (tmp_path / "policy").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed since submission"):
        pipeline.check(config, files_only=True)


def test_missing_input_and_invalid_worker_count_are_actionable(tmp_path, capsys):
    path = config_file(tmp_path)
    (tmp_path / "nnue").unlink()
    assert pipeline.main(["--config", str(path), "check", "--files-only"]) == 2
    assert "Missing nnue" in capsys.readouterr().err
    config = json.loads(path.read_text())
    config["training"]["workers"] = 9
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError, match="between 1 and 8"):
        pipeline.load_config(path)


def test_environment_drops_inherited_experiment_flags(tmp_path, monkeypatch):
    config = pipeline.load_config(config_file(tmp_path))
    monkeypatch.setenv("CORE_TABLEBASE", "unexpected-tablebase")
    monkeypatch.setenv("CORE_SECONDS", "1")
    env = pipeline.environment(config, tmp_path / "run")
    assert "CORE_TABLEBASE" not in env
    assert env["CORE_SECONDS"] == "259200" and env["CORE_RM_RESIDUAL"] == "1"
    assert env["CORE_DEVICE"] == "cpu" and env["CORE_EVALUATE"] == "1"


@pytest.mark.parametrize("stdout,stderr", [("", "sbatch.real: Job rejected"), ("not-a-job", "")])
def test_slurm_rejection_with_zero_exit_is_not_reported_as_success(tmp_path, monkeypatch, stdout, stderr):
    config = pipeline.load_config(config_file(tmp_path))
    calls = []
    def fake(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=stdout, stderr=stderr)
    monkeypatch.setattr(pipeline.subprocess, "run", fake)
    with pytest.raises(RuntimeError, match="Check squeue"):
        pipeline.submit(config, tmp_path / "run", {})
    command, options = calls[0]
    assert options["stdin"] == subprocess.DEVNULL
    assert not any("cpus-per-task" in arg for arg in command)


def test_valid_slurm_id_accepts_cluster_suffix(tmp_path, monkeypatch):
    config = pipeline.load_config(config_file(tmp_path))
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k:
                        SimpleNamespace(returncode=0, stdout="12345;cluster\n", stderr=""))
    assert pipeline.submit(config, tmp_path / "run", {}) == "12345"


def test_source_snapshot_is_create_only_and_pins_config_and_input_hashes(tmp_path, monkeypatch):
    config = pipeline.load_config(config_file(tmp_path))
    content = io.BytesIO()
    with tarfile.open(fileobj=content, mode="w") as archive:
        data = b"# pinned source\n"
        entry = tarfile.TarInfo("chess_app/module.py")
        entry.size = len(data)
        archive.addfile(entry, io.BytesIO(data))
    def output(command, **kwargs):
        if "ls-files" in command:
            return b""
        if "rev-parse" in command:
            return "source-commit\n"
        assert "archive" in command
        return content.getvalue()
    monkeypatch.setattr(pipeline.subprocess, "check_output", output)
    monkeypatch.setattr(pipeline.subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    run, metadata = pipeline.prepare(config, tmp_path / "new-run")
    assert (run / "source/chess_app/module.py").read_bytes() == b"# pinned source\n"
    saved = json.loads((run / "config.json").read_text())
    assert saved["input_sha256"] == metadata["input_sha256"]
    assert metadata["source_commit"] == "source-commit"
    with pytest.raises(FileExistsError):
        pipeline.prepare(config, run)
    assert (run / "source/chess_app/module.py").exists()


def test_runtime_preflight_loads_actual_checkpoint_and_teacher_and_closes_helper(tmp_path, monkeypatch):
    import chess
    import sys
    monkeypatch.setitem(sys.modules, "matplotlib", SimpleNamespace(__version__="fixture"))
    from chess_app.mcts_training.network import EngineKnowledgePolicyValueNet, save_checkpoint
    from chess_app.mcts_training.pretrain import save_corpus
    from chess_app.mcts_training.knowledge import knowledge_inputs
    from chess_app.mcts_training.train import Sample
    from chess_app.core import ChessGame
    from chess_app.rl.encoding import encode_move
    from chess_app.rl.observations import encode_observation
    import chess_app.mcts_training.frozen_nnue as nnue
    config = pipeline.load_config(config_file(tmp_path))
    (tmp_path / "policy").unlink()
    (tmp_path / "corpus").unlink()
    save_checkpoint(tmp_path / "policy", EngineKnowledgePolicyValueNet())
    game = ChessGame("CHALLENGE()", chess.WHITE)
    moves = tuple(m.uci() for m in game.compliant_moves())
    baseline, value, features = knowledge_inputs(game, moves)
    sample = Sample(encode_observation(game.snapshot()), [encode_move(chess.Move.from_uci(m)) for m in moves], baseline, value,
                    baseline, value, features, "teacher_search_estimate")
    save_corpus(tmp_path / "corpus", [sample, sample], ["train", "validation"],
                {"format": "knowledge-teacher-corpus-v1"})
    closed = []
    class Helper:
        def __init__(self, path):
            pass
        def centipawns(self, board):
            assert board.fen() == chess.Board().fen()
            return 17
        def close(self):
            closed.append(True)
    monkeypatch.setattr(nnue, "StaticNNUE", Helper)
    report = pipeline.check(config)
    assert report["teacher_train_positions"] == report["teacher_validation_positions"] == 1
    assert report["core_rules"]["train"] == 50 and report["static_start_cp"] == 17
    assert closed == [True]
