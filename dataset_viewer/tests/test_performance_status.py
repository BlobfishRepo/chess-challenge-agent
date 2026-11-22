from dataset_viewer.backend.inference_service import InferenceService


def test_performance_statuses_are_model_specific_and_report_mixed_variants():
    service = InferenceService.__new__(InferenceService)
    service.performance = [
        {"checkpoint_id": "model-a", "challenge_id": "CH000001", "performance_category": "correct"},
        {"checkpoint_id": "model-a", "challenge_id": "CH000002", "performance_category": "correct"},
        {"checkpoint_id": "model-a", "challenge_id": "CH000002", "performance_category": "invalid"},
        {"checkpoint_id": "model-b", "challenge_id": "CH000001", "performance_category": "invalid"},
        {"checkpoint_id": "model-a", "challenge_id": "CH000003", "performance_category": "correct",
         "constrained_decoding": True},
    ]
    assert service.performance_statuses("model-a") == {"CH000001": "correct", "CH000002": "mixed", "CH000003": "correct"}
    assert service.performance_statuses("model-b") == {"CH000001": "invalid"}
    assert service.performance_statuses("model-a", True) == {"CH000003": "correct"}
