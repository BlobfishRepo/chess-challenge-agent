import json

from dataset_viewer.backend.checkpoints import CheckpointService


def test_checkpoint_discovery_groups_by_top_level_experiment(tmp_path):
    checkpoint = tmp_path / "artifacts" / "nlp" / ".archive" / "constrained-v1" / "best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "nlp_configuration.json").write_text(json.dumps({
        "model_name": "google/flan-t5-small", "checkpoint_role": "best", "checkpoint_epoch": 3
    }), encoding="utf-8")
    rows = CheckpointService(tmp_path).discover()
    assert len(rows) == 1
    assert rows[0].experiment_folder == ".archive"
    assert rows[0].display_name == "constrained-v1 / Best"


def test_current_base_best_is_recommended_when_present(tmp_path):
    checkpoint = tmp_path / "artifacts" / "nlp" / "01_flan_smallandbase" / "flan-base-pilot-2026-e10" / "best"
    checkpoint.mkdir(parents=True)
    (checkpoint / "nlp_configuration.json").write_text(json.dumps({
        "model_name": "google/flan-t5-base", "checkpoint_role": "best", "checkpoint_epoch": 10
    }), encoding="utf-8")
    rows = CheckpointService(tmp_path).discover()
    assert len(rows) == 1
    assert rows[0].recommended is True
    assert rows[0].to_dict()["recommended"] is True
