from copy import deepcopy

import pytest

from chess_app.nlp.composition import compose_registry_datasets
from chess_app.registry.datasets import create_dataset_release, create_evaluation_collection
from chess_app.registry.drafts import DatasetDraftStore, eligible_examples
from chess_app.registry.releases import resolve_evaluation_collection, resolve_dataset_release
from chess_app.registry.storage import load_registry, write_registry
from tests.test_registry import _snapshot


def _approved_snapshot():
    snapshot = _snapshot()
    for annotation in snapshot.annotations:
        annotation.update(annotation_state="active", review_status="approved", human_reviewed=True,
                          reviewer="test-reviewer", provenance="human_annotation", assumptions=[], reason="")
    return snapshot


def test_draft_lifecycle_variant_selection_and_training_only_publication(tmp_path):
    registry = tmp_path / "registry"; snapshot = _approved_snapshot(); write_registry(registry, snapshot)
    store = DatasetDraftStore(tmp_path / "drafts")
    draft = store.create(name="Moves vs plies", collection_kind="training_release",
                         description="Focused distinctions", tags=["plies"], training_only=True)
    eligible = eligible_examples(snapshot, "CH000003")
    assert {row["example_id"] for row in eligible if row["eligible"]} == {"EX000001"}
    store.update(draft["draft_id"], {"example_ids": ["EX000001", "EX000002"]})
    preview = store.preview(draft["draft_id"], snapshot)
    assert preview["example_count"] == 2 and preview["challenge_count"] == 2 and preview["valid"]
    release = store.publish(draft["draft_id"], registry)
    assert release["collection_kind"] == "training_release"
    assert release["purpose"] == "specialized_training"
    assert {row["split"] for row in release["examples"]} == {"train"}
    assert load_registry(registry).datasets[-1]["manifest_hash"] == release["manifest_hash"]
    store.delete(draft["draft_id"])
    assert store.list() == []


def test_evaluation_collection_is_immutable_unsplit_and_rejected_by_training_loader(tmp_path):
    snapshot = _approved_snapshot()
    collection = create_evaluation_collection(snapshot, example_ids=["EX000001", "EX000003"],
                                              name="Baseline", evaluation_role="baseline")
    snapshot.datasets.append(collection)
    manifest, rows = resolve_evaluation_collection(snapshot, collection["dataset_id"])
    assert manifest["evaluation_role"] == "baseline" and len(rows) == 2
    assert {member["split"] for member in collection["examples"]} == {"unassigned"}
    with pytest.raises(ValueError, match="evaluation collection"):
        resolve_dataset_release(snapshot, collection["dataset_id"])


def test_composition_deduplicates_training_ids_and_preserves_provenance(tmp_path):
    snapshot = _approved_snapshot()
    first = create_dataset_release(snapshot, seed=1, example_ids=["EX000001", "EX000003", "EX000004"])
    snapshot.datasets.append(first)
    second = create_dataset_release(snapshot, seed=2, example_ids=["EX000001"], training_only=True,
                                    name="Focused", purpose="specialized_training")
    snapshot.datasets.append(second)
    registry = tmp_path / "registry"; write_registry(registry, snapshot)
    metadata, splits = compose_registry_datasets(registry, [first["dataset_id"], second["dataset_id"]],
                                                 [first["dataset_id"]])
    ids = [row["example_id"] for row in splits["train"]]
    assert len(ids) == len(set(ids))
    assert [row["dataset_id"] for row in metadata["training_sources"]] == [first["dataset_id"], second["dataset_id"]]
    assert metadata["combined_train_sha256"]


def test_composition_rejects_cross_release_root_leakage(tmp_path):
    snapshot = _approved_snapshot()
    training = create_dataset_release(snapshot, seed=1, example_ids=["EX000001"], training_only=True)
    snapshot.datasets.append(training)
    validation = create_dataset_release(snapshot, seed=2, example_ids=["EX000002", "EX000003", "EX000004"])
    snapshot.datasets.append(validation)
    registry = tmp_path / "registry"; write_registry(registry, snapshot)
    with pytest.raises(ValueError, match="leakage"):
        compose_registry_datasets(registry, [training["dataset_id"]], [validation["dataset_id"]])


def test_historical_release_without_type_remains_training_release():
    snapshot = _approved_snapshot(); release = create_dataset_release(snapshot, seed=1)
    legacy = deepcopy(release); legacy.pop("collection_kind")
    snapshot.datasets.append(legacy)
    manifest, _ = resolve_dataset_release(snapshot, legacy["dataset_id"])
    assert manifest["collection_kind"] == "training_release"


def test_train_validation_split_is_deterministic_root_grouped_and_has_no_test():
    snapshot = _approved_snapshot()
    first = create_dataset_release(snapshot, seed=19, split_mode="train_validation")
    second = create_dataset_release(snapshot, seed=19, split_mode="train_validation")
    assert first["examples"] == second["examples"]
    assert first["split_mode"] == "train_validation"
    assert {row["split"] for row in first["examples"]} == {"train", "validation"}
    by_root = {}
    for member in first["examples"]: by_root.setdefault(member["root_id"], set()).add(member["split"])
    assert all(len(splits) == 1 for splits in by_root.values())


def test_draft_preview_reports_selected_split_counts(tmp_path):
    snapshot = _approved_snapshot(); store = DatasetDraftStore(tmp_path / "drafts")
    draft = store.create(name="Two-way", collection_kind="training_release", split_mode="train_validation")
    store.update(draft["draft_id"], {"example_ids": [row["example_id"] for row in snapshot.examples]})
    preview = store.preview(draft["draft_id"], snapshot)
    assert preview["split_counts"]["test"] == 0
    assert preview["split_counts"]["train"] + preview["split_counts"]["validation"] == 4
