from dataset_viewer.backend.inference_service import InferenceService
from dataset_viewer.backend.checkpoints import CheckpointService
from dataset_viewer.backend.schemas import BatchRequest, InferenceRequest
import threading
import time
from types import SimpleNamespace


def test_registry_browsing_works_without_checkpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import dataset_viewer.backend.api as viewer_api
    from chess_app.registry.storage import write_registry
    from tests.test_registry import _snapshot

    repository = tmp_path / "repo"
    write_registry(repository / "data" / "registry", _snapshot())
    monkeypatch.setattr(viewer_api, "REPOSITORY_ROOT", repository)
    with TestClient(viewer_api.create_app()) as client:
        health = client.get("/api/health")
        assert health.status_code == 200 and health.json()["checkpoints"] == 0
        assert client.get("/api/checkpoints").json() == []
        challenges = client.get("/api/challenges")
        assert challenges.status_code == 200 and challenges.json()["count"] > 0
        assert client.get("/api/challenges/CH000003").status_code == 200


def test_inference_comparison_distinguishes_missing_ground_truth():
    diagnostic = {"translation": {"status": "translated", "rules": ["CHALLENGE(FORBID(CAPTURE(T)))"]}}
    assert InferenceService._compare(diagnostic, None) == (True, None, "CHALLENGE(FORBID(CAPTURE(T)))")


def test_inference_comparison_exact_and_invalid():
    grammar = "CHALLENGE(FORBID(CAPTURE(T)))"
    diagnostic = {"translation": {"status": "translated", "rules": [grammar]}}
    assert InferenceService._compare(diagnostic, {"grammar": grammar}) == (True, True, grammar)
    assert InferenceService._compare({"translation": None}, {"grammar": grammar}) == (False, False, None)


def test_viewer_requests_default_to_constrained_decoding():
    assert InferenceRequest(checkpoint_id="model", text="No captures").constrained_decoding is True
    assert BatchRequest(checkpoint_id="model", challenge_ids=["CH000001"]).constrained_decoding is True
    assert InferenceRequest(checkpoint_id="model", text="No captures", constrained_decoding=False).constrained_decoding is False


def test_runtime_capability_defaults_to_available_device(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available(): return True
        @staticmethod
        def get_device_name(index): return "Test GPU"
    class Torch: cuda = Cuda()
    monkeypatch.setattr("chess_app.nlp.model.ml_dependencies", lambda: (Torch(), object, object))
    assert CheckpointService.runtime_capabilities() == {
        "cuda_available": True, "cuda_device_name": "Test GPU", "default_device": "cuda",
        "ml_dependencies_available": True}


def test_runtime_capability_falls_back_to_cpu(monkeypatch):
    class Cuda:
        @staticmethod
        def is_available(): return False
    class Torch: cuda = Cuda()
    monkeypatch.setattr("chess_app.nlp.model.ml_dependencies", lambda: (Torch(), object, object))
    assert CheckpointService.runtime_capabilities()["default_device"] == "cpu"


def test_new_batch_cancels_running_batch_and_stop_cancels_queued(tmp_path):
    entered = threading.Event()
    release = threading.Event()
    stop_entered = threading.Event()
    stop_release = threading.Event()

    class Registry:
        def detail(self, challenge_id):
            return {"challenge": {"challenge_text": challenge_id}, "variants": [{
                "variant_type": "canonical", "text_variant_id": f"TV-{challenge_id}",
                "text": challenge_id, "annotations": []}]}
        def inference_input(self, challenge_id, text_variant_id=None):
            return challenge_id, None

    class Checkpoints:
        calls = 0
        def resolve(self, checkpoint_id): return SimpleNamespace(name=checkpoint_id)
        def inspect(self, checkpoint_id, text, device, *, constrained=True):
            self.calls += 1
            if self.calls == 1:
                entered.set()
                assert release.wait(2)
            if text == "CH000003":
                stop_entered.set()
                assert stop_release.wait(2)
            return {"translation": None, "validation_error": "test"}, SimpleNamespace(name=checkpoint_id)

    service = InferenceService(Registry(), Checkpoints(), tmp_path)
    try:
        first = service.start_batch("model", ["CH000001"], "cpu", "canonical")
        assert entered.wait(2)
        second = service.start_batch("model", ["CH000002"], "cpu", "canonical")
        assert service.get_job(first)["status"] == "cancelling"
        assert service.get_job(second)["status"] == "queued"
        release.set()
        deadline = time.monotonic() + 2
        while service.get_job(second)["status"] not in {"complete", "failed"} and time.monotonic() < deadline:
            time.sleep(.01)
        assert service.get_job(first)["status"] == "cancelled"
        assert service.get_job(second)["status"] == "complete"

        queued = service.start_batch("model", ["CH000003"], "cpu", "canonical")
        assert stop_entered.wait(2)
        service.cancel_batch(queued)
        assert service.get_job(queued)["status"] == "cancelling"
        stop_release.set()
        deadline = time.monotonic() + 2
        while service.get_job(queued)["status"] != "cancelled" and time.monotonic() < deadline:
            time.sleep(.01)
        assert service.get_job(queued)["status"] == "cancelled"
    finally:
        release.set()
        stop_release.set()
        service._executor.shutdown(wait=True, cancel_futures=True)


def test_persisted_result_is_reconciled_against_current_ground_truth(tmp_path):
    old = "CHALLENGE(EACH_BLOCK(10,ACHIEVE(EN_PASSANT(T))))"
    active = "CHALLENGE(EACH_BLOCK(20,ACHIEVE(EN_PASSANT(T))))"
    class Registry:
        def inference_input(self, challenge_id, text_variant_id=None): return "text", {"grammar": active}
    import json
    payload = {"results": [{"challenge_id":"CH000131","text_variant_id":"TV000130",
        "checkpoint_id":"model","constrained_decoding":True,"grammar_valid":True,
        "predicted_grammar":active,"ground_truth":old,"exact_match":False,
        "performance_category":"valid_incorrect","evaluated_at":"2026-01-01T00:00:00Z"}]}
    (tmp_path / "batch-old.json").write_text(json.dumps(payload), encoding="utf-8")
    service = InferenceService(Registry(), object(), tmp_path)
    try:
        result = service.latest_result("CH000131", "TV000130", "model", True)
        assert result["ground_truth"] == active and result["exact_match"] is True
        assert result["performance_category"] == "correct"
    finally:
        service._executor.shutdown(wait=True, cancel_futures=True)


def test_batch_records_oversized_input_and_continues(tmp_path):
    class Registry:
        def detail(self, challenge_id):
            return {"challenge": {"challenge_text": challenge_id}, "variants": [{
                "variant_type": "canonical", "text_variant_id": f"TV-{challenge_id}"}]}
        def inference_input(self, challenge_id, text_variant_id=None):
            return challenge_id, {"grammar": "CHALLENGE()"}

    class Checkpoints:
        def resolve(self, checkpoint_id): return SimpleNamespace(name=checkpoint_id)
        def inspect(self, checkpoint_id, text, device, *, constrained=True):
            if text == "TOO-LONG":
                raise ValueError("Prompt plus configured completion exceeds checkpoint sequence limit")
            return {"translation": {"status": "translated", "rules": ["CHALLENGE()"]}}, SimpleNamespace(name=checkpoint_id)

    service = InferenceService(Registry(), Checkpoints(), tmp_path)
    try:
        job_id = service.start_batch("model", ["OK-1", "TOO-LONG", "OK-2"], "cpu", "canonical")
        deadline = time.monotonic() + 2
        while service.get_job(job_id)["status"] not in {"complete", "failed"} and time.monotonic() < deadline:
            time.sleep(.01)
        job = service.get_job(job_id)
        assert job["status"] == "complete" and job["completed"] == job["total"] == 3
        assert [row["performance_category"] for row in job["results"]] == ["correct", "inference_error", "correct"]
        assert "1 example(s)" in job["error"]
        assert len(list(tmp_path.glob("batch-*.json"))) == 1
    finally:
        service._executor.shutdown(wait=True, cancel_futures=True)
