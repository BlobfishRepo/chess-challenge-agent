"""The remote bootstrap must run after moving to a different checkout root."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

pytest.importorskip("torch")
from chess_app.mcts.io import suite_fingerprint
from chess_app.mcts.network import EngineKnowledgePolicyValueNet, load_checkpoint
from chess_app.mcts.pretrain import load_corpus
from chess_app.rl.mate_positions import load_suite

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = Path("artifacts/mcts/remote-bootstrap-v1")


def test_transferred_assets_have_matching_checksums_and_splits():
    source = ROOT / BUNDLE
    document = json.loads((source / "bundle.json").read_text())
    for name, expected in document["files"].items():
        raw = (source / name).read_bytes()
        assert len(raw) == expected["bytes"]
        assert hashlib.sha256(raw).hexdigest() == expected["sha256"]
    model, checkpoint = load_checkpoint(source / "final.pt")
    assert isinstance(model, EngineKnowledgePolicyValueNet)
    assert model.policy_scale == .5 and model.value_scale == 0
    train, validation, metadata = load_corpus(source / "teacher.npz")
    suite = load_suite(source / "positions.json")
    assert len(train) == document["train_positions"]
    assert len(validation) == document["validation_positions"]
    assert suite_fingerprint(suite) == metadata["suite_sha256"] == checkpoint["metadata"]["suite_sha256"]
    assert checkpoint["metadata"]["teacher_replay"] == (BUNDLE / "teacher.npz").as_posix()
    index = json.loads((source / "teacher-manifest.json").read_text())["positions_index"]
    training_boards = {row["board_group"] for row in index if row["split"] == "train"}
    validation_boards = {row["board_group"] for row in index if row["split"] == "validation"}
    assert not training_boards & validation_boards


def test_resume_in_relocated_checkout_inherits_local_teacher_data(tmp_path, monkeypatch):
    from chess_app.mcts.__main__ import main

    checkout = tmp_path / "checkout"
    shutil.copytree(ROOT / BUNDLE, checkout / BUNDLE)
    monkeypatch.chdir(checkout)
    assert main(["train", "--resume", str(BUNDLE / "final.pt"),
                 "--output", "new-training", "--curriculum", "mates",
                 "--iterations", "1", "--games-per-iteration", "2", "--bootstrap-iterations", "0",
                 "--simulations", "2", "--epochs", "1", "--threads", "1", "--max-plies", "4",
                 "--device", "cpu", "--inference-device", "cpu"]) == 0
    configuration = json.loads(Path("new-training/configuration.json").read_text())
    assert configuration["teacher_replay_samples"] > 2000
    summary = json.loads(Path("new-training/summary.json").read_text())
    assert summary["optimizer_updates"] > 0 and summary["completed_games"] == 2
    _, checkpoint = load_checkpoint(Path("new-training/final.pt"))
    assert Path(checkpoint["metadata"]["teacher_replay"]).resolve() == (checkout / BUNDLE / "teacher.npz").resolve()
