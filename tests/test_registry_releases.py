from pathlib import Path

from chess_app.nlp.dataset import load_prepared
from chess_app.registry.datasets import create_dataset_release
from chess_app.registry.releases import resolve_dataset_release, write_dataset_reference
from chess_app.registry.storage import RegistryPaths, write_jsonl_atomic, write_registry
from tests.test_registry import _snapshot


def test_registry_release_resolves_rows_without_persisting_copies(tmp_path):
    snapshot = _snapshot()
    release = create_dataset_release(snapshot, seed=2026)
    snapshot.datasets.append(release)
    registry = tmp_path / "data/registry"
    write_registry(registry, snapshot)
    manifest, splits = resolve_dataset_release(snapshot, release["dataset_id"])
    assert manifest["artifact"] == "registry_dataset_reference_v1"
    assert sum(len(rows) for rows in splits.values()) == len(snapshot.examples)
    assert all(row["text"] for rows in splits.values() for row in rows)


def test_manifest_only_reference_loads_through_standard_dataset_loader(tmp_path):
    snapshot = _snapshot(); release = create_dataset_release(snapshot, seed=2026)
    snapshot.datasets.append(release)
    repository = tmp_path / "repository"; (repository / ".git").mkdir(parents=True)
    registry = repository / "data/registry"; write_registry(registry, snapshot)
    output = repository / "artifacts/nlp/registry-ds000001"
    write_dataset_reference(output, registry, release["dataset_id"], repository)
    assert {path.name for path in output.iterdir()} == {"manifest.json"}
    manifest, splits = load_prepared(output)
    assert manifest["dataset_id"] == release["dataset_id"]
    assert sum(len(rows) for rows in splits.values()) == len(snapshot.examples)


def test_reference_detects_changed_registry_membership(tmp_path):
    snapshot = _snapshot(); release = create_dataset_release(snapshot, seed=2026)
    snapshot.datasets.append(release)
    repository = tmp_path / "repository"; (repository / ".git").mkdir(parents=True)
    registry = repository / "data/registry"; write_registry(registry, snapshot)
    output = repository / "reference"
    write_dataset_reference(output, registry, release["dataset_id"], repository)
    snapshot.datasets[0]["manifest_hash"] = "changed"
    write_jsonl_atomic(RegistryPaths(registry).datasets, snapshot.datasets)
    try: load_prepared(output)
    except ValueError as error: assert "membership changed" in str(error)
    else: raise AssertionError("Changed membership must invalidate the reference")


def test_new_release_contains_only_valid_positive_translations():
    snapshot = _snapshot()
    snapshot.annotations[1].update(status="unsupported", grammar=None, reason="Not representable")
    release = create_dataset_release(snapshot, seed=2026)
    ids = {row["example_id"] for row in release["examples"]}
    assert "EX000002" not in ids
    assert ids == {"EX000001", "EX000003", "EX000004"}
