from pathlib import Path

from dataset_viewer.backend.registry_service import RegistryService, active_annotations, coverage_for, normalize_challenge_search


ROOT = Path(__file__).resolve().parents[2]


def test_explicit_active_annotation_replaces_unversioned_legacy_annotation():
    rows = [{"annotation_id":"old","text_variant_id":"TV1"},
            {"annotation_id":"superseded","text_variant_id":"TV1","annotation_state":"superseded"},
            {"annotation_id":"active","text_variant_id":"TV1","annotation_state":"active"}]
    assert [row["annotation_id"] for row in active_annotations(rows)] == ["active"]


def test_numeric_challenge_search_normalization():
    assert normalize_challenge_search("123") == ("CH000123", None)
    assert normalize_challenge_search("CH000123") == ("CH000123", None)
    assert normalize_challenge_search("123-2") == ("CH000123", "0002")
    assert normalize_challenge_search("a challenge") is None


def test_coverage_classification_validates_each_annotation():
    valid = {"status": "translated", "grammar": "CHALLENGE(FORBID(CAPTURE(T)))", "human_reviewed": True,
             "review_status": "approved", "annotation_state": "active"}
    invalid = {"status": "translated", "grammar": "CHALLENGE(NOPE(T))", "human_reviewed": False,
               "annotation_state": "active"}
    assert coverage_for([valid, invalid])["coverage_status"] == "translated"
    assert coverage_for([{"status": "unsupported", "annotation_state": "active"}])["coverage_status"] == "ambiguous_or_unsupported"
    assert coverage_for([])["coverage_status"] == "missing"


def test_registry_indexes_variants_and_dataset_filters():
    service = RegistryService(ROOT / "data" / "registry")
    challenge = next(row for row in service.snapshot.challenges if service.variants[row["challenge_id"]])
    detail = service.detail(challenge["challenge_id"])
    assert all(row["challenge_id"] == challenge["challenge_id"] for row in detail["variants"])
    assert challenge["root_id"] in {service.challenges[cid]["root_id"] for cid in detail["family_ids"]}
    dataset = next(row for row in service.snapshot.datasets if row.get("examples"))
    member = dataset["examples"][0]
    rows = service.list_challenges(dataset_id=dataset["dataset_id"], split=member["split"])
    assert any(row["challenge_id"] == member["challenge_id"] for row in rows)


def test_every_registered_release_filters_to_exact_challenge_membership():
    service = RegistryService(ROOT / "data" / "registry")
    examples = {row["example_id"]: row for row in service.snapshot.examples}
    assert {row["dataset_id"] for row in service.snapshot.datasets} == {
        "DS000001", "DS000002", "DS000003", "DS000004", "DS000005", "DS000006", "DS000007", "DS000008"
    }
    for dataset in service.snapshot.datasets:
        expected = {examples[member["example_id"]]["challenge_id"] for member in dataset["examples"]}
        actual = {row["challenge_id"] for row in service.list_challenges(dataset_id=dataset["dataset_id"])}
        assert actual == expected, dataset["dataset_id"]
        for split in {member["split"] for member in dataset["examples"]}:
            split_expected = {examples[member["example_id"]]["challenge_id"]
                              for member in dataset["examples"] if member["split"] == split}
            split_actual = {row["challenge_id"] for row in service.list_challenges(
                dataset_id=dataset["dataset_id"], split=split)}
            assert split_actual == split_expected, (dataset["dataset_id"], split)


def test_numeric_search_returns_root_family():
    service = RegistryService(ROOT / "data" / "registry")
    root = next(row["root_id"] for row in service.snapshot.challenges)
    rows = service.list_challenges(search=str(int(root[2:])))
    assert rows and all(row["root_id"] == root for row in rows)


def test_performance_status_is_attached_without_changing_filtering():
    service = RegistryService(ROOT / "data" / "registry")
    challenge_id = service.snapshot.challenges[0]["challenge_id"]
    rows = service.list_challenges(performance_statuses={challenge_id: "correct"})
    statuses = {row["challenge_id"]: row["performance_status"] for row in rows}
    assert statuses[challenge_id] == "correct"
    assert all(status is None for cid, status in statuses.items() if cid != challenge_id)


def test_many_variant_challenge_preserves_variant_annotation_relationships():
    service = RegistryService(ROOT / "data" / "registry")
    detail = service.detail("CH000039")
    assert len(detail["variants"]) == 7
    assert all(row["text_variant_id"] and isinstance(row["annotations"], list) for row in detail["variants"])
    assert sum(len(row["annotations"]) for row in detail["variants"]) >= 7
    assert detail["grammar_summary"]["distinct_count"] == 1
    assert detail["grammar_summary"]["disagreement"] is False
    assert len(detail["grammar_summary"]["primary"]["annotations"]) == 8

