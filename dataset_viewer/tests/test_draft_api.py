from fastapi.testclient import TestClient

import dataset_viewer.backend.api as viewer_api
from chess_app.registry.storage import load_registry, write_registry
from tests.test_registry import _snapshot


def test_viewer_draft_create_select_preview_publish_and_delete(tmp_path, monkeypatch):
    repository = tmp_path / "repo"; registry = repository / "data/registry"
    snapshot = _snapshot()
    for annotation in snapshot.annotations:
        annotation.update(annotation_state="active", review_status="approved", human_reviewed=True,
                          reviewer="test-reviewer", provenance="human_annotation", assumptions=[], reason="")
    write_registry(registry, snapshot)
    monkeypatch.setattr(viewer_api, "REPOSITORY_ROOT", repository)
    with TestClient(viewer_api.create_app()) as client:
        created = client.post("/api/drafts", json={"name":"Focused", "collection_kind":"training_release",
                              "description":"test", "tags":["plies"], "training_only":True})
        assert created.status_code == 201
        draft_id = created.json()["draft_id"]
        selected = client.post(f"/api/drafts/{draft_id}/members",
                               json={"challenge_ids":["CH000003"], "example_ids":[], "operation":"add"})
        assert selected.status_code == 200
        assert selected.json()["example_count"] == 1
        published = client.post(f"/api/drafts/{draft_id}/publish", json={"seed":1})
        assert published.status_code == 201
        release = published.json()["release"]
        assert release["dataset_id"] == "DS000001" and release["purpose"] == "specialized_training"
        assert {row["split"] for row in release["examples"]} == {"train"}
        assert load_registry(registry).datasets[0]["manifest_hash"] == release["manifest_hash"]
        assert client.delete(f"/api/drafts/{draft_id}").status_code == 204
