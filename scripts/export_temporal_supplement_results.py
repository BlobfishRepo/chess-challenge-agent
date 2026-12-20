"""Export supplementary temporal predictions and aggregate them with held-out DS000017."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from chess_app.nlp.io import write_json


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/nlp/expanded-test-temporal-v2"
SUPPLEMENT = BASE / "evaluation/DS000018"
EXISTING = ROOT / "artifacts/nlp/expanded-final-benchmark-v1/evaluation/DS000017"


def metrics(details: list[dict]) -> dict:
    total = len(details)
    latency = [row["latency_seconds"] for row in details]
    valid = sum(row["static_valid"] for row in details)
    executable = sum(row["executable"] for row in details)
    exact = sum(row["canonical_match"] for row in details)
    return {
        "examples": total,
        "static_valid": valid, "static_valid_rate": valid / total,
        "executable": executable, "executable_rate": executable / total,
        "canonical_match": exact, "canonical_match_rate": exact / total,
        "latency_seconds": {"total": sum(latency), "mean": sum(latency) / total},
    }


def results(directory: Path) -> dict[str, dict]:
    output = {}
    for path in directory.glob("*.json"):
        if path.name == "manifest.json":
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("status") != "complete":
            raise ValueError(f"Incomplete evaluation: {path}")
        output[payload["checkpoint"]["name"]] = payload
    return output


def main() -> int:
    supplementary = results(SUPPLEMENT)
    existing = results(EXISTING)
    if set(supplementary) != set(existing) or len(supplementary) != 4:
        raise ValueError("Frozen model rosters do not match")
    inventory = json.loads((BASE / "temporal-candidate-inventory.json").read_text(encoding="utf-8"))
    semantic_rows = []
    separate = []
    combined = []
    for model in sorted(supplementary):
        details = supplementary[model]["details"]
        if len(details) != 36:
            raise ValueError(f"Expected 36 supplementary predictions for {model}")
        separate.append({"dataset_id": "DS000018", "population": "synthetic_held_out_temporal_supplement",
                         "model": model, **metrics(details)})
        pooled = existing[model]["details"] + details
        if len(pooled) != 128:
            raise ValueError(f"Expected 128 combined held-out predictions for {model}")
        combined.append({"dataset_ids": ["DS000017", "DS000018"],
                         "population": "synthetic_held_out_combined", "model": model, **metrics(pooled)})
        for detail in details:
            semantic_rows.append({
                "dataset_id": "DS000018", "population": "synthetic_held_out_temporal_supplement",
                "example_id": detail["example_id"], "challenge_id": detail.get("challenge_id"),
                "text_variant_id": detail.get("text_variant_id"),
                "natural_language": detail["text"], "reference": detail["reference"],
                "raw_generation": detail.get("raw_generation"), "predicted": detail.get("predicted"),
                "validation_error": detail.get("validation_error"),
                "static_valid": detail["static_valid"], "executable": detail["executable"],
                "canonical_match": detail["canonical_match"], "latency_seconds": detail["latency_seconds"],
                "checkpoint_name": model, "semantic_category": None,
                "semantic_explanation": None, "semantic_reviewer": None,
            })
    composition = {
        "dataset_id": "DS000018", "targets": len(inventory["candidates"]),
        "primary_operators": dict(sorted(defaultdict(int, {
            operator: sum(row["primary_operator"] == operator for row in inventory["candidates"])
            for operator in {row["primary_operator"] for row in inventory["candidates"]}
        }).items())),
        "identity_changes": sum(row["identity_changed"] for row in inventory["candidates"]),
        "color_specific_reviewed": [row["candidate_id"] for row in inventory["candidates"]
                                    if row["feasibility_review"] == "accepted_black_only"],
    }
    write_json(BASE / "semantic-assessment-export.json", {
        "schema": "expanded-final-semantic-assessment-v1",
        "allowed_categories": ["Exact", "Equivalent", "Minor Error", "Partial Translation", "Major Error"],
        "rows": semantic_rows,
    })
    write_json(BASE / "supplementary-and-combined-results.json", {
        "schema": "temporal-supplement-evaluation-results-v1",
        "dataset_composition": composition,
        "supplementary_results": separate,
        "combined_held_out_results": combined,
    })
    print(json.dumps({"semantic_rows": len(semantic_rows), "composition": composition}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
