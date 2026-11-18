from copy import deepcopy
import json

from chess_app.nlp.deterministic import (export_paraphrases, generate, import_paraphrases,
                                         registry_rows, validate_batch)
from chess_app.registry.approvals import annotation_review_hashes, approve_annotations
from chess_app.registry.datasets import create_dataset_release
from chess_app.registry.releases import resolve_dataset_release
from chess_app.registry.synthetic import ingest_synthetic_rows
from chess_app.registry.validation import validate_registry
from nlp_data.paraphrase_prep import prepare
from tests.test_registry import _snapshot


def test_preparation_is_balanced_reproducible_and_preserves_export_provenance():
    snapshot = _snapshot()
    first, exported, small, small_exported = prepare(snapshot)
    assert first == prepare(snapshot)[0]
    assert 100 <= len(first["examples"]) <= 200
    assert len(first["report"]["families"]) == 21
    assert max(first["report"]["families"].values()) <= 7
    assert len(small["examples"]) == 21 and small_exported["batch_id"] != exported["batch_id"]
    assert len({row["grammar"] for row in first["examples"]}) == len(first["examples"])
    assert all("source" in row and "generation_method" in row for row in exported["examples"])
    assert validate_batch(first)["valid"]


def test_registry_duplicates_are_rejected_and_grammar_is_not_trusted():
    snapshot = _snapshot(); batch = generate(snapshot, count=1)
    exported = export_paraphrases(batch); source = batch["examples"][0]
    response = {"schema": "paraphrase-response-v1", "batch_id": exported["batch_id"], "examples": [{
        "example_id": source["example_id"], "grammar_sha256": source["grammar_sha256"],
        "grammar": "CHALLENGE()", "paraphrases": ["A", "A substantially different wording for review."]}]}
    imported = import_paraphrases(batch, exported, response, snapshot=snapshot)
    assert imported["report"]["accepted"] == 1 and len(imported["report"]["rejected"]) == 1
    assert imported["examples"][0]["grammar"] == source["grammar"]
    assert imported["examples"][0]["parent_example_id"] == source["example_id"]


def test_import_rejects_stale_registry_source_and_accepts_old_export_schema():
    from chess_app.nlp.contracts import text_hash
    from chess_app.nlp.deterministic import canonical, render
    snapshot = _snapshot(); annotation = snapshot.annotations[0]
    variant = snapshot.text_variants[0]
    variant["text"] = "Your queen is forbidden from making any move."
    variant["text_sha256"] = text_hash(variant["text"])
    annotation.update(grammar=canonical(render("move_piece", "SELF", "QUEEN")[0]),
                      status="translated", review_status="approved", annotation_state="active")
    batch = generate(snapshot, count=1, variants=True)
    exported = export_paraphrases(batch); source = batch["examples"][0]
    fields = {"example_id", "text", "grammar", "grammar_sha256", "requested_count", "semantic_notes"}
    old_rows = [{k: v for k, v in row.items() if k in fields} for row in exported["examples"]]
    old = {"schema": "paraphrase-export-v1", "examples": old_rows,
           "batch_id": text_hash(json.dumps(old_rows, sort_keys=True, ensure_ascii=False))}
    response = {"schema": "paraphrase-response-v1", "batch_id": old["batch_id"], "examples": [{
        "example_id": source["example_id"], "grammar_sha256": source["grammar_sha256"],
        "paraphrases": ["A substantially different sentence for human review."]}]}
    assert import_paraphrases(batch, old, response, snapshot=snapshot)["report"]["accepted"] == 1
    variant["text"] += " changed"
    result = import_paraphrases(batch, old, response, snapshot=snapshot)
    assert result["report"]["accepted"] == 0 and "stale" in result["report"]["rejected"][0]["reason"]


def test_strict_grouping_keeps_identical_grammars_across_roots_together():
    snapshot = _snapshot()
    release = create_dataset_release(snapshot, seed=5, split_strategy="grouped_by_root_and_grammar")
    assert len({member["split"] for member in release["examples"]}) == 1
    release["examples"][-1]["split"] = "test"
    snapshot.datasets.append(release)
    assert any("grammar crosses" in error for error in validate_registry(snapshot)["errors"])


def test_approved_proposals_resolve_with_provenance_after_review():
    snapshot = _snapshot(); batch = generate(snapshot, count=1)
    exported = export_paraphrases(batch); source = batch["examples"][0]
    response = {"schema": "paraphrase-response-v1", "batch_id": exported["batch_id"], "examples": [{
        "example_id": source["example_id"], "grammar_sha256": source["grammar_sha256"],
        "paraphrases": ["A distinct wording awaiting actual human semantic review."]}]}
    draft = import_paraphrases(batch, exported, response)
    combined = {"schema": batch["schema"], "examples": batch["examples"] + draft["examples"]}
    result, report = ingest_synthetic_rows(snapshot, registry_rows(combined), run_id="test")
    assert result.examples[-1]["challenge_id"] == result.examples[-2]["challenge_id"]
    approvals = []
    for annotation in result.annotations[-2:]:
        approvals.append({"annotation_id": annotation["annotation_id"],
            "approval_id": "test-" + annotation["annotation_id"], "reviewer": "Reviewer",
            "approved_at": "2026-11-17T12:00:00-05:00", **annotation_review_hashes(result, annotation)})
    reviewed, outcome = approve_annotations(result, approvals, batch_id="review")
    assert outcome["invalid_count"] == 0
    release = create_dataset_release(reviewed, seed=1, example_ids=report["created_example_ids"],
                                     split_strategy="grouped_by_root_and_grammar")
    reviewed.datasets.append(release)
    _, splits = resolve_dataset_release(reviewed, release["dataset_id"])
    rows = [row for group in splits.values() for row in group]
    assert len(rows) == 2 and all(row["provenance"] == "deterministic_proposal" for row in rows)
    assert all(row["review_status"] == "approved" and row["generation"]["recipe_id"] for row in rows)
    assert any(row["parent_example_id"] == source["example_id"] for row in rows)
