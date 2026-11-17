import json

from chess_app.registry.storage import load_registry, write_registry
from nlp_data.interactive import inspect_imports, run_interactive
import nlp_data.main as nlp_main
from tests.test_registry import _snapshot


def _answers(*values):
    iterator = iter(values)
    return lambda _prompt="": next(iterator)


def test_menu_routes_challenge_inspection_and_returns_to_menu(tmp_path):
    write_registry(tmp_path, _snapshot())
    output = []
    assert run_interactive(
        registry_root=tmp_path,
        repository_root=tmp_path,
        batch_operation=lambda *_args: ({}, 0),
        input_func=_answers("3", "ch000003", "5"),
        output=output.append,
    ) == 0
    rendered = "\n".join(output)
    assert '"challenge_id": "CH000003"' in rendered
    assert '"annotation_id": "AN000001"' in rendered
    assert rendered.count("NLP Data Registry") == 2


def test_import_is_dry_run_first_and_cancellation_never_applies(tmp_path):
    calls = []

    def batch(command, path, batch_id, apply):
        calls.append((command, path, batch_id, apply))
        return ({"invalid_count": 0, "warnings": [], "mode": "dry_run"}, 0)

    output = []
    run_interactive(
        registry_root=tmp_path,
        repository_root=tmp_path,
        batch_operation=batch,
        input_func=_answers("1", "batch.json", "batch-1", "", "5"),
        output=output.append,
    )
    assert [call[3] for call in calls] == [False]
    assert "nothing was applied" in "\n".join(output)


def test_import_requires_exact_apply_confirmation(tmp_path):
    calls = []

    def batch(command, path, batch_id, apply):
        calls.append(apply)
        return ({"invalid_count": 0, "mode": "applied" if apply else "dry_run"}, 0)

    output = []
    run_interactive(
        registry_root=tmp_path,
        repository_root=tmp_path,
        batch_operation=batch,
        input_func=_answers("1", "batch.json", "batch-1", "APPLY", "5"),
        output=output.append,
    )
    assert calls == [False, True]
    assert "[OK] Import applied." in output


def test_interactive_replacement_import_preserves_history(tmp_path, monkeypatch):
    registry = tmp_path / "registry"
    write_registry(registry, _snapshot())
    batch = tmp_path / "correction.json"
    batch.write_text(json.dumps([{
        "import_id": "correction-1",
        "challenge_id": "CH000003",
        "grammar": "CHALLENGE(ACHIEVE(CAPTURE(T)))",
        "replaces": "AN000001",
    }]), encoding="utf-8")
    monkeypatch.setattr(nlp_main, "REGISTRY_ROOT", registry)
    output = []
    run_interactive(
        registry_root=registry,
        repository_root=tmp_path,
        batch_operation=nlp_main._batch,
        input_func=_answers("1", str(batch), "correction-batch", "APPLY", "5"),
        output=output.append,
    )
    result = load_registry(registry)
    old = next(row for row in result.annotations if row["annotation_id"] == "AN000001")
    new = result.annotations[-1]
    assert old["annotation_state"] == "superseded"
    assert new["supersedes_annotation_id"] == "AN000001"
    assert new["grammar"] == "CHALLENGE(ACHIEVE(CAPTURE(T)))"
    imports = inspect_imports(result)
    assert imports["recent_applied_batches"][0]["batch_id"] == "correction-batch"
    assert imports["recent_applied_batches"][0]["replacement_count"] == 1


def test_validation_menu_displays_existing_pipeline_result(tmp_path):
    write_registry(tmp_path, _snapshot())
    output = []
    run_interactive(
        registry_root=tmp_path,
        repository_root=tmp_path,
        batch_operation=lambda *_args: ({}, 0),
        input_func=_answers("2", "5"),
        output=output.append,
    )
    rendered = "\n".join(output)
    assert '"valid": true' in rendered
    assert "[OK] Registry validation passed." in rendered


def test_invalid_dry_run_cannot_reach_confirmation(tmp_path):
    calls = []

    def batch(_command, _path, _batch_id, apply):
        calls.append(apply)
        return ({"invalid_count": 1, "invalid": [{"row": 1, "error": "bad grammar"}]}, 2)

    output = []
    run_interactive(
        registry_root=tmp_path,
        repository_root=tmp_path,
        batch_operation=batch,
        input_func=_answers("1", "batch.json", "batch-1", "5"),
        output=output.append,
    )
    assert calls == [False]
    assert "Invalid rows must be fixed" in "\n".join(output)
