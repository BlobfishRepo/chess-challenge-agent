"""Validate reviewed temporal revisions and optionally register their immutable collection."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from chess_app.grammar import challenge_text, compile_reward_machines, parse_challenge, validate_challenge
from chess_app.nlp.compositional import structure
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.nlp.historical_exposure import audit_candidate, build_historical_exposure
from chess_app.nlp.io import write_json
from chess_app.registry.approvals import record_approval
from chess_app.registry.datasets import create_evaluation_collection
from chess_app.registry.storage import RegistryPaths, load_registry, write_registry
from chess_app.registry.synthetic import ingest_synthetic_rows
from chess_app.registry.validation import validate_registry


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/registry"
SOURCE = ROOT / "artifacts/nlp/expanded-test-temporal-v1/temporal-candidate-inventory.json"
REVISIONS = ROOT / "data_collection/inbox/temporal-candidate-revisions-v2.json"
OUTPUT = ROOT / "artifacts/nlp/expanded-test-temporal-v2"
REVIEWER = "project_user"
APPROVED_AT = "2026-12-20T12:00:00-05:00"
QUOTAS = {"WITHIN": 8, "WITHIN_AFTER": 8, "SEQUENCE": 8,
          "BEFORE": 4, "WHEN": 4, "EACH_BLOCK": 4}


def resumable(path: Path, value: object) -> None:
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Refusing to replace differing artifact: {path}")
        return
    write_json(path, value)


def canonical(grammar: str) -> tuple[str, object]:
    ast = validate_challenge(parse_challenge(grammar))
    compile_reward_machines(ast)
    return challenge_text(ast), ast


def target_identity(grammar: str) -> str:
    value = repr(grammar_identity(grammar)).encode()
    return "temporal-target-" + sha256(value).hexdigest()[:16]


def synthetic_row(row: dict) -> dict:
    grammar = row["grammar"]
    text = row["primary_description"]
    return {
        "example_id": row["candidate_id"], "group_id": row["candidate_id"],
        "text": text, "text_sha256": text_hash(text), "provenance": "deterministic_proposal",
        "review_status": "approved", "human_reviewed": True, "reviewer": REVIEWER,
        "fixtures": [], "target": TranslationResult("translated", (grammar,)).to_dict(),
        "meaning_id": text_hash(grammar),
        "generation": {"recipe_id": "held-out-temporal-reviewed-v2", "template_variant": 0,
                       "proposal": {"source": "temporal-candidate-revisions-v2.json",
                                    "source_candidate_id": row["source_candidate_id"]}},
        "validation": {"level": "human_reviewed", "human_reviewed": True},
    }


def prepare(apply: bool) -> dict:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_bytes = SOURCE.read_bytes()
    source = json.loads(source_bytes.decode("utf-8"))
    revisions = json.loads(REVISIONS.read_text(encoding="utf-8"))
    source_rows = {row["candidate_id"]: row for row in source["candidates"]}
    manifest = build_historical_exposure(ROOT)
    training_shapes = {row["key"] for row in manifest["training_structures"]}
    all_shapes = {row["key"] for row in manifest["structures"]}
    source_shapes = {row["abstract_structure"] for row in source["candidates"]}
    failures: list[dict] = []
    accepted: list[dict] = []
    seen_targets: set[str] = set()
    seen_wordings: set[str] = set()
    seen_shapes: set[str] = set()
    modified_ids = {row["source_candidate_id"] for row in revisions["candidates"]
                    if row["action"] == "replace_grammar_reword"}
    for proposal in revisions["candidates"]:
        cid = proposal["source_candidate_id"]
        try:
            original = source_rows[cid]
            source_hash = sha256(original["grammar"].encode()).hexdigest()
            if source_hash != proposal["source_grammar_sha256"]:
                raise ValueError("source grammar hash mismatch")
            grammar, ast = canonical(proposal["grammar"])
            if ast.rules[0].kind != proposal["primary_operator"]:
                raise ValueError("primary temporal operator changed")
            changed = proposal["action"] == "replace_grammar_reword"
            if changed == (grammar == original["grammar"]):
                raise ValueError("revision action does not match grammar identity change")
            text = proposal["primary_description"].strip()
            if not text:
                raise ValueError("empty reviewed description")
            shape = repr(structure(ast))
            target = repr(grammar_identity(grammar))
            wording = normalized_wording(text)
            audit = audit_candidate(manifest, text=text, grammar=grammar)
            if not audit["eligible_exact"]:
                raise ValueError("historical exact target or wording overlap")
            if shape in training_shapes:
                raise ValueError("historical training structure overlap")
            if changed and shape in all_shapes:
                raise ValueError("replacement structure previously exposed")
            if changed and shape in (source_shapes - {original["abstract_structure"]}):
                raise ValueError("replacement structure overlaps another v1 temporal candidate")
            if target in seen_targets or wording in seen_wordings or shape in seen_shapes:
                raise ValueError("duplicate target, wording, or structure within revised inventory")
            candidate_id = cid + "-r1" if changed else cid
            accepted.append({
                "candidate_id": candidate_id, "source_candidate_id": cid,
                "target_identity": target_identity(grammar),
                "supersedes_target_identity": target_identity(original["grammar"]) if changed else None,
                "identity_changed": changed, "action": proposal["action"],
                "primary_operator": proposal["primary_operator"],
                "generation_family": proposal["generation_family"],
                "grammar": grammar, "primary_description": text,
                "abstract_structure": shape, "review_reason": proposal.get("reason"),
                "feasibility_review": ("accepted_black_only" if cid == "temporal-held-out-024"
                                       else "reviewed_no_obvious_conflict"),
                "validation": {"production_parse": True, "static_validation": True,
                               "reward_machine_compilation": True,
                               "description_review": "human_reviewed_against_grammar"},
                "overlap_audit": {**audit, "historical_training_structure_absent": True,
                                  "replacement_structure_previously_unseen": shape not in all_shapes if changed else None},
            })
            seen_targets.add(target); seen_wordings.add(wording); seen_shapes.add(shape)
        except (KeyError, TypeError, ValueError) as error:
            failures.append({"source_candidate_id": cid, "action": proposal.get("action"),
                             "error": str(error), "flagged_for_review": True})

    counts = Counter(row["primary_operator"] for row in accepted)
    if len(revisions["candidates"]) != 36:
        failures.append({"scope": "inventory", "error": "revision bundle must contain 36 candidates",
                         "flagged_for_review": True})
    if dict(counts) != QUOTAS:
        failures.append({"scope": "distribution", "expected": QUOTAS, "actual": dict(counts),
                         "flagged_for_review": True})
    report_path = OUTPUT / "validation-report.json"
    created_at = (json.loads(report_path.read_text(encoding="utf-8"))["created_at_utc"]
                  if report_path.exists() else datetime.now(timezone.utc).isoformat())
    report = {
        "schema": "held-out-temporal-revision-validation-v2",
        "created_at_utc": created_at,
        "source_file_sha256_expected": revisions["source_file_sha256"],
        "source_file_sha256_actual": sha256(source_bytes).hexdigest(),
        "source_file_hash_match": sha256(source_bytes).hexdigest() == revisions["source_file_sha256"],
        "source_row_hashes_match": len(failures) == 0 or not any(
            item.get("error") == "source grammar hash mismatch" for item in failures),
        "source_hash_resolution": "row-level grammar hashes authoritative; bundle mismatch retained as provenance warning",
        "input_count": len(revisions["candidates"]), "accepted_count": len(accepted),
        "modified_grammar_count": len(modified_ids), "modified_source_candidate_ids": sorted(modified_ids),
        "operator_distribution": dict(sorted(counts.items())), "failures": failures,
        "exposure_gaps": manifest.get("gaps", []),
    }
    inventory = {"schema": "held-out-temporal-reviewed-inventory-v2", "published": False,
                 "registered": False, "count": len(accepted), "candidates": accepted}
    resumable(OUTPUT / "temporal-candidate-inventory.json", inventory)
    resumable(OUTPUT / "validation-report.json", report)
    if failures or len(accepted) != 36:
        return report
    if not apply:
        return report

    snapshot = load_registry(REGISTRY)
    if any(row.get("name") == "Expanded Final Synthetic Held-out Temporal Supplement"
           for row in snapshot.datasets):
        raise ValueError("Temporal supplement collection is already registered")
    snapshot, ingest = ingest_synthetic_rows(
        snapshot, [synthetic_row(row) for row in accepted], run_id="expanded-final-temporal-v2")
    for row in accepted:
        annotation = next(item for item in snapshot.annotations
                          if (item.get("source_reference") or {}).get("synthetic_example_id") == row["candidate_id"])
        variant = next(item for item in snapshot.text_variants
                       if item["text_variant_id"] == annotation["text_variant_id"])
        record_approval(snapshot, annotation["annotation_id"],
                        approval_id="expanded-final-temporal-approval-" + row["candidate_id"],
                        reviewer=REVIEWER, approved_at=APPROVED_AT,
                        text_sha256=text_hash(variant["text"]), grammar_sha256=text_hash(annotation["grammar"]),
                        batch_id="expanded-final-temporal-v2")
    example_ids = []
    for row in accepted:
        annotation = next(item for item in snapshot.annotations
                          if (item.get("source_reference") or {}).get("synthetic_example_id") == row["candidate_id"])
        example_ids.append(next(item["example_id"] for item in snapshot.examples
                                if item["annotation_id"] == annotation["annotation_id"]))
    collection = create_evaluation_collection(
        snapshot, example_ids=example_ids, name="Expanded Final Synthetic Held-out Temporal Supplement",
        evaluation_role="target",
        description="Reviewed independent temporal supplement; excluded from training and checkpoint selection.",
        tags=["final-test", "synthetic", "held-out-structure", "temporal-supplement"],
        generation_config={"source": "temporal-candidate-revisions-v2.json",
                           "historical_exposure_checked": True})
    snapshot.datasets.append(collection)
    integrity = validate_registry(snapshot)
    if not integrity["valid"]:
        raise ValueError(integrity["errors"][:5])
    write_registry(REGISTRY, snapshot)
    registration = {"dataset_id": collection["dataset_id"], "name": collection["name"],
                    "count": len(collection["examples"]), "manifest_hash": collection["manifest_hash"],
                    "synthetic_import": ingest, "integrity": integrity}
    resumable(OUTPUT / "registration.json", registration)
    return {**report, "registration": registration}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    result = prepare(args.apply)
    print(json.dumps({key: result[key] for key in
                      ("accepted_count", "modified_grammar_count", "operator_distribution", "failures")}, indent=2))
    return 1 if result["failures"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
