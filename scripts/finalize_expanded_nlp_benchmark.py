"""Validate reviewed inputs and atomically register three final evaluation collections."""

from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from chess_app.grammar import challenge_text, compile_reward_machines, parse_challenge, validate_challenge
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.historical_exposure import audit_candidate
from chess_app.nlp.io import write_json
from chess_app.registry.approvals import record_approval
from chess_app.registry.bulk import import_annotations
from chess_app.registry.datasets import create_evaluation_collection
from chess_app.registry.operations import add_annotation
from chess_app.registry.storage import RegistryPaths, load_registry, write_registry
from chess_app.registry.synthetic import ingest_synthetic_rows
from chess_app.registry.validation import validate_registry
from chess_app.registry.datasets import next_prefixed_id


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/registry"
OUT = ROOT / "artifacts/nlp/expanded-final-benchmark-v1"
REVIEWER = "project_user"
APPROVED_AT = "2026-12-20T12:00:00-05:00"


def write_resumable_json(path: Path, value: object) -> None:
    """Create an artifact, or accept an identical artifact from an earlier run."""
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != value:
            raise ValueError(f"Refusing to replace differing artifact: {path}")
        return
    write_json(path, value)


def canonical(grammar: str) -> str:
    ast = validate_challenge(parse_challenge(grammar)); compile_reward_machines(ast)
    return challenge_text(ast)


def approve(snapshot, annotation, approval_id, batch_id):
    variant = next(row for row in snapshot.text_variants if row["text_variant_id"] == annotation["text_variant_id"])
    record_approval(snapshot, annotation["annotation_id"], approval_id=approval_id, reviewer=REVIEWER,
                    approved_at=APPROVED_AT, text_sha256=text_hash(variant["text"]),
                    grammar_sha256=text_hash(annotation["grammar"]), batch_id=batch_id)


def synthetic_row(row):
    grammar = canonical(row["grammar"]); text = row["wording"]
    return {"example_id": row["candidate_id"], "group_id": row["candidate_id"], "text": text,
            "text_sha256": text_hash(text), "provenance": "deterministic_proposal",
            "review_status": "approved", "human_reviewed": True, "reviewer": REVIEWER,
            "fixtures": [], "target": TranslationResult("translated", (grammar,)).to_dict(),
            "meaning_id": text_hash(grammar), "generation": {"recipe_id": "expanded-test-reviewed-v2",
                "template_variant": 0, "proposal": {"source": "synthetic-test-wordings-v2"}},
            "validation": {"level": "human_reviewed", "human_reviewed": True}}


def prepare(apply: bool) -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    exposure = json.loads((ROOT / "artifacts/nlp/expanded-test-preparation-v1/historical-exposure.json").read_text(encoding="utf-8"))
    natural = json.loads((ROOT / "data_collection/inbox/natural-translation-review-decisions-v2.json").read_text(encoding="utf-8"))["entries"]
    synthetic = json.loads((ROOT / "data_collection/inbox/synthetic-test-wordings-v2.json").read_text(encoding="utf-8"))["candidates"]
    exclusions, natural_ok, synthetic_ok = [], [], []
    for row in natural:
        try:
            grammar = canonical(row["grammar"])
            audit = audit_candidate(exposure, text=row["evaluation_text"], grammar=grammar,
                                    challenge_ids=(row["challenge_id"],))
            if not audit["eligible_exact"]:
                exclusions.append({"population": "natural", "id": row["challenge_id"],
                                   "reason": "historical_overlap", "audit": audit}); continue
            natural_ok.append({**row, "grammar": grammar, "overlap_audit": audit})
        except (TypeError, ValueError) as error:
            exclusions.append({"population": "natural", "id": row.get("challenge_id"),
                               "reason": "grammar_validation", "error": str(error)})
    for row in synthetic:
        if row["recommendation"] == "exclude":
            exclusions.append({"population": row["population"], "id": row["candidate_id"],
                               "reason": "review_exclusion", "flags": row.get("review_flags", []),
                               "note": row.get("review_note")}); continue
        try:
            grammar = canonical(row["grammar"])
            if text_hash(grammar) != row["grammar_sha256"]: raise ValueError("grammar hash mismatch")
            audit = audit_candidate(exposure, text=row["wording"], grammar=grammar)
            if not audit["eligible_exact"]:
                exclusions.append({"population": row["population"], "id": row["candidate_id"],
                                   "reason": "historical_overlap", "audit": audit}); continue
            synthetic_ok.append({**row, "grammar": grammar, "overlap_audit": audit})
        except (TypeError, ValueError) as error:
            exclusions.append({"population": row.get("population"), "id": row.get("candidate_id"),
                               "reason": "grammar_validation", "error": str(error)})
    validation = {"schema": "expanded-final-validation-v1", "natural_input": len(natural),
                  "natural_eligible": len(natural_ok), "synthetic_input": len(synthetic),
                  "synthetic_eligible": len(synthetic_ok), "synthetic_by_population": {
                      name: sum(row["population"] == name for row in synthetic_ok)
                      for name in ("familiar", "held_out")}, "exclusions": exclusions}
    write_resumable_json(OUT / "validation-and-exclusions.json", validation)
    write_resumable_json(OUT / "validated-natural.json", natural_ok)
    write_resumable_json(OUT / "validated-synthetic.json", synthetic_ok)
    if not apply: return validation

    snapshot = load_registry(REGISTRY); paths = RegistryPaths(REGISTRY)
    existing_names = {row.get("name") for row in snapshot.datasets}
    final_names = {"Expanded Final Natural", "Expanded Final Synthetic Familiar", "Expanded Final Synthetic Held-out"}
    if existing_names & final_names:
        raise ValueError("One or more final collections already exist; registry stage is already applied")
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    imports = []
    for row in natural_ok:
        cid = row["challenge_id"]
        variant = next(item for item in snapshot.text_variants
                       if item["challenge_id"] == cid and item.get("variant_type") == "canonical")
        active = next((item for item in snapshot.annotations if item["challenge_id"] == cid
                       and item["text_variant_id"] == variant["text_variant_id"]
                       and item.get("annotation_state") != "superseded"), None)
        imports.append({"import_id": "expanded-final-natural-" + cid, "challenge_id": cid,
            "grammar": row["grammar"], "status": "translated", "replaces": active["annotation_id"] if active else None,
            "review_status": "approved", "human_reviewed": True, "reviewer": REVIEWER,
            "approved_at": APPROVED_AT, "approval_id": "expanded-final-natural-approval-" + cid,
            "text_sha256": text_hash(variant["text"]), "grammar_sha256": text_hash(row["grammar"]),
            "notes": row.get("review_note") or "Reviewed for expanded final NLP evaluation."})
    snapshot, import_report = import_annotations(snapshot, imports, batch_id="expanded-final-natural-v1")
    if import_report["invalid_count"]: raise ValueError(import_report["invalid"][:5])
    natural_examples = {item["import_id"].removeprefix("expanded-final-natural-"): item["example_id"]
                        for item in import_report["created"] + import_report["reused"] if item.get("example_id")}
    # Reused imports do not currently report example IDs; resolve them through the annotation.
    for item in import_report["reused"]:
        cid = item["import_id"].removeprefix("expanded-final-natural-")
        natural_examples[cid] = next(row["example_id"] for row in snapshot.examples
                                     if row["annotation_id"] == item["annotation_id"])
    for row in natural_ok:
        if row["evaluation_text"] == row["original_text"]: continue
        cid = row["challenge_id"]; source_example = natural_examples[cid]
        source = next(item for item in snapshot.examples if item["example_id"] == source_example)
        variant = {"text_variant_id": next_prefixed_id(snapshot.text_variants, "text_variant_id", "TV"),
            "challenge_id": cid, "text": row["evaluation_text"], "text_sha256": text_hash(row["evaluation_text"]),
            "variant_type": "paraphrase", "generation_method": "reviewed_wording_revision",
            "source_variant_id": source["text_variant_id"], "source_reference": {
                "file": "natural-translation-review-decisions-v2.json", "preserves_original": True}}
        snapshot.text_variants.append(variant)
        annotation = add_annotation(snapshot, paths, cid, variant["text_variant_id"], row["grammar"],
            provenance="agent_annotation", annotator="ChatGPT", notes=row.get("review_note") or "Reviewed wording revision",
            source_reference=variant["source_reference"], import_batch="expanded-final-natural-wording-v1",
            persist=False)
        approve(snapshot, annotation, "expanded-final-wording-approval-" + cid, "expanded-final-natural-wording-v1")
        natural_examples[cid] = next(item["example_id"] for item in snapshot.examples
                                     if item["annotation_id"] == annotation["annotation_id"])

    synth_rows = [synthetic_row(row) for row in synthetic_ok]
    snapshot, synth_report = ingest_synthetic_rows(snapshot, synth_rows, run_id="expanded-final-synthetic-v1")
    if synth_report["input_count"] != len(synth_rows): raise ValueError("Synthetic ingestion count mismatch")
    synth_examples = {}
    for row in synthetic_ok:
        annotation = next(item for item in snapshot.annotations
                          if (item.get("source_reference") or {}).get("synthetic_example_id") == row["candidate_id"])
        approve(snapshot, annotation, "expanded-final-synthetic-approval-" + row["candidate_id"],
                "expanded-final-synthetic-v1")
        synth_examples[row["candidate_id"]] = next(item["example_id"] for item in snapshot.examples
                                                    if item["annotation_id"] == annotation["annotation_id"])
    collections = []
    specifications = [
        ("Expanded Final Natural", [natural_examples[row["challenge_id"]] for row in natural_ok], ["final-test", "natural"]),
        ("Expanded Final Synthetic Familiar", [synth_examples[row["candidate_id"]] for row in synthetic_ok if row["population"] == "familiar"], ["final-test", "synthetic", "familiar-structure"]),
        ("Expanded Final Synthetic Held-out", [synth_examples[row["candidate_id"]] for row in synthetic_ok if row["population"] == "held_out"], ["final-test", "synthetic", "held-out-structure"]),
    ]
    for name, ids, tags in specifications:
        collection = create_evaluation_collection(snapshot, example_ids=ids, name=name, evaluation_role="target",
            description="Independent expanded final NLP evaluation; excluded from training and checkpoint selection.",
            tags=tags, generation_config={"source": "expanded-final-benchmark-v1", "historical_exposure_checked": True})
        snapshot.datasets.append(collection); collections.append(collection)
    integrity = validate_registry(snapshot)
    if not integrity["valid"]: raise ValueError(integrity["errors"][:5])
    write_registry(REGISTRY, snapshot)
    registration = {"natural_import": import_report, "synthetic_import": synth_report,
                    "collections": [{"dataset_id": row["dataset_id"], "name": row["name"],
                                     "count": len(row["examples"]), "manifest_hash": row["manifest_hash"]}
                                    for row in collections], "integrity": integrity}
    write_resumable_json(OUT / "registration.json", registration)
    return {**validation, "registration": registration}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(); result = prepare(args.apply)
    print(json.dumps({key: result[key] for key in ("natural_eligible", "synthetic_eligible", "synthetic_by_population")}, indent=2))
    return 0


if __name__ == "__main__": raise SystemExit(main())
