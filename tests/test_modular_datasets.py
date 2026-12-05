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
    snapshot.annotations[3]["grammar"] = "CHALLENGE(FORBID(CHECK(T)))"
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
    assert metadata["training_duplicates"]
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


def test_core_holdout_guard_rejects_historical_overlap_and_core_training():
    from pathlib import Path
    from chess_app.nlp.composition import compose_registry_datasets

    registry = Path(__file__).resolve().parents[1] / "data" / "registry"
    with pytest.raises(ValueError, match=r"DS000007/EX000594 vs DS000008:validation/EX000594"):
        compose_registry_datasets(registry, ["DS000007"])

    with pytest.raises(ValueError, match=r"DS000008:train"):
        compose_registry_datasets(registry, ["DS000008", "DS000003"])


def test_core_nlp_projection_does_not_change_agent_membership():
    from pathlib import Path
    from chess_app.mcts.datasets import load_datasets
    from chess_app.nlp.composition import resolve_nlp_dataset

    registry = Path(__file__).resolve().parents[1] / "data" / "registry"
    snapshot = load_registry(registry)
    _, original = resolve_dataset_release(snapshot, "DS000008")
    manifest, projected = resolve_nlp_dataset(snapshot, "core-nlp")
    assert projected["train"] == []
    assert projected["validation"] == original["train"] + original["validation"]
    assert projected["test"] == original["test"]
    assert manifest["source_dataset_id"] == "DS000008"
    assert {k: len(v) for k, v in load_datasets(["Core"], registry)["splits"].items()} == {
        "train": 50, "validation": 10, "test": 10}


def test_live_decoder_policy_and_macro_selection():
    from chess_app.nlp.training import _LiveTranslator, selection_score

    assert _LiveTranslator(None, None, None, "cpu", 256, 384).constrained_decoding
    assert not _LiveTranslator(None, None, None, "cpu", 256, 384, False).constrained_decoding
    pooled = {"canonical_match_rate": .9, "status_accuracy": 1.0}
    datasets = {"large": pooled, "small": {"canonical_match_rate": .1, "status_accuracy": .5}}
    assert selection_score(pooled, datasets, .1, "macro-canonical") == (.5, .75, -.1)
    assert selection_score(pooled, datasets, .1, "canonical", "small") == (.1, .5, -.1)


def test_published_nlp_labels_pass_evaluation_without_move_fixtures():
    from pathlib import Path
    from chess_app.nlp.composition import compose_registry_datasets
    from chess_app.nlp.contracts import TranslationResult
    from chess_app.nlp.evaluation import evaluate_examples

    registry = Path(__file__).resolve().parents[1] / "data" / "registry"
    metadata, splits = compose_registry_datasets(registry, ["DS000009"], ["DS000009", "core-nlp"])
    rows = splits["validation"]
    targets = {row["text"]: TranslationResult.from_dict(row["target"]) for row in rows}

    class ReferenceTranslator:
        def translate(self, text):
            return targets[text]

    assert len(rows) == 127 and len(metadata["validation_membership"]["core-nlp"]) == 60
    assert any(row.get("registry_nlp_machine_checked") and not row["fixtures"] for row in rows)
    report = evaluate_examples(rows, ReferenceTranslator())
    assert report["metrics"]["canonical_match_rate"] == 1

    row = next(row for row in rows if row.get("registry_nlp_machine_checked"))
    without_marker = {key: value for key, value in row.items() if key != "registry_nlp_machine_checked"}
    with pytest.raises(ValueError, match="require both violating and allowed fixtures"):
        evaluate_examples([without_marker], ReferenceTranslator())


def test_explicit_collection_protects_variant_root_without_being_selected(tmp_path):
    snapshot = _approved_snapshot()
    snapshot.annotations[1]["grammar"] = "CHALLENGE(FORBID(CHECK(T)))"
    snapshot.annotations[3]["grammar"] = "CHALLENGE(FORBID(CASTLE(T)))"
    training = create_dataset_release(snapshot, seed=1, example_ids=["EX000001", "EX000003", "EX000004"])
    snapshot.datasets.append(training)
    collection = create_evaluation_collection(snapshot, example_ids=["EX000002"],
                                              name="Protected wording", evaluation_role="target")
    snapshot.datasets.append(collection)
    registry = tmp_path / "registry"
    write_registry(registry, snapshot)
    compose_registry_datasets(registry, [training["dataset_id"]])
    with pytest.raises(ValueError, match=r"EX000001 vs DS000002/EX000002"):
        compose_registry_datasets(registry, [training["dataset_id"]],
                                  protected_holdouts=[collection["dataset_id"]])
    collection["status"] = "active"
    write_registry(registry, snapshot)
    with pytest.raises(ValueError, match=r"EX000001 vs DS000002/EX000002"):
        compose_registry_datasets(registry, [training["dataset_id"]])


def test_retired_release_only_protects_when_explicitly_selected(tmp_path):
    from chess_app.nlp.composition import registry_holdout_rows

    snapshot = _approved_snapshot()
    legacy = create_dataset_release(snapshot, seed=1, split_mode="train_validation",
                                    purpose="specialized_training")
    snapshot.datasets.append(legacy)
    assert list(registry_holdout_rows(snapshot)) == []
    assert dict(registry_holdout_rows(snapshot, ["DS000001:validation"]))["DS000001:validation"]
    with pytest.raises(ValueError, match="Missing or empty protected split"):
        list(registry_holdout_rows(snapshot, ["DS000001:test"]))


def test_active_training_release_can_protect_only_its_validation():
    from chess_app.nlp.composition import registry_holdout_rows

    snapshot = _approved_snapshot()
    release = create_dataset_release(snapshot, seed=1, split_mode="train_validation",
                                     purpose="expanded_synthesis_nlp")
    release["generation_config"]["nlp_holdout"] = True
    snapshot.datasets.append(release)
    protected = dict(registry_holdout_rows(snapshot))
    validation_ids = {row["example_id"] for row in release["examples"] if row["split"] == "validation"}
    assert set(protected) == {release["dataset_id"] + ":validation"}
    assert {row["example_id"] for row in next(iter(protected.values()))} == validation_ids
    release["status"] = "retired"
    assert list(registry_holdout_rows(snapshot)) == []


def test_prepared_composition_checks_active_holdouts_before_combining(tmp_path, monkeypatch):
    from chess_app.nlp import composition
    from chess_app.registry.releases import _training_row

    snapshot = _approved_snapshot()
    collection = create_evaluation_collection(snapshot, example_ids=["EX000002"],
                                              name="Active", evaluation_role="target")
    collection["status"] = "active"
    snapshot.datasets.append(collection)
    registry = tmp_path / "registry"
    write_registry(registry, snapshot)
    row = _training_row(snapshot, snapshot.examples[0])
    monkeypatch.setattr(composition, "_source", lambda path: ({}, {"train": [row], "validation": [], "test": []}))
    monkeypatch.setattr(composition, "_combine", lambda *args: pytest.fail("deduplication ran before holdout guard"))
    with pytest.raises(ValueError, match="Protected holdout overlap"):
        composition.compose_training_datasets([tmp_path / "prepared"], registry_root=registry)
