"""Aggregate completed expanded-final evaluation results and semantic review rows."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

from chess_app.nlp.io import write_json


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "artifacts/nlp/expanded-final-benchmark-v1"
COLLECTIONS = {
    "DS000015": "natural",
    "DS000016": "synthetic_familiar",
    "DS000017": "synthetic_held_out",
}


def rate(value: int, total: int) -> float:
    return value / total if total else 0.0


def main() -> int:
    registration = json.loads((BASE / "registration.json").read_text(encoding="utf-8"))
    validation = json.loads((BASE / "validation-and-exclusions.json").read_text(encoding="utf-8"))
    semantic_rows = []
    comparison = []
    pooled: dict[str, list[dict]] = defaultdict(list)
    for dataset_id, population in COLLECTIONS.items():
        directory = BASE / "evaluation" / dataset_id
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
        for path in sorted(directory.glob("*.json")):
            if path.name == "manifest.json":
                continue
            result = json.loads(path.read_text(encoding="utf-8"))
            if result.get("status") != "complete":
                raise ValueError(f"Incomplete evaluation output: {path}")
            if len(result["details"]) != manifest["examples"]:
                raise ValueError(f"Example-count mismatch: {path}")
            model = result["checkpoint"]["name"]
            metrics = result["metrics"]
            total = metrics["examples"]
            comparison.append({
                "dataset_id": dataset_id,
                "population": population,
                "model": model,
                **metrics,
                "static_valid_rate": rate(metrics["static_valid"], total),
                "executable_rate": rate(metrics["executable"], total),
                "canonical_match_rate": rate(metrics["canonical_match"], total),
            })
            pooled[model].extend(result["details"])
            for detail in result["details"]:
                semantic_rows.append({
                    "dataset_id": dataset_id,
                    "population": population,
                    "example_id": detail["example_id"],
                    "challenge_id": detail.get("challenge_id"),
                    "text_variant_id": detail.get("text_variant_id"),
                    "natural_language": detail["text"],
                    "reference": detail["reference"],
                    "raw_generation": detail.get("raw_generation"),
                    "predicted": detail.get("predicted"),
                    "validation_error": detail.get("validation_error"),
                    "static_valid": detail["static_valid"],
                    "executable": detail["executable"],
                    "canonical_match": detail["canonical_match"],
                    "latency_seconds": detail["latency_seconds"],
                    "checkpoint_name": model,
                    "semantic_category": None,
                    "semantic_explanation": None,
                    "semantic_reviewer": None,
                })
    for model, details in sorted(pooled.items()):
        total = len(details)
        valid = sum(row["static_valid"] for row in details)
        executable = sum(row["executable"] for row in details)
        exact = sum(row["canonical_match"] for row in details)
        latencies = [row["latency_seconds"] for row in details]
        comparison.append({
            "dataset_id": "ALL",
            "population": "pooled",
            "model": model,
            "examples": total,
            "static_valid": valid,
            "executable": executable,
            "canonical_match": exact,
            "static_valid_rate": rate(valid, total),
            "executable_rate": rate(executable, total),
            "canonical_match_rate": rate(exact, total),
            "latency_seconds": {"total": sum(latencies), "mean": sum(latencies) / total},
        })
    collection_counts = {row["dataset_id"]: row["count"] for row in registration["collections"]}
    statistics = {
        "schema": "expanded-final-benchmark-statistics-v1",
        "collections": [
            {"dataset_id": dataset_id, "population": population, "examples": collection_counts[dataset_id],
             "distinct_targets": collection_counts[dataset_id]}
            for dataset_id, population in COLLECTIONS.items()
        ],
        "totals": {"examples": sum(collection_counts.values()),
                   "distinct_targets": sum(collection_counts.values()),
                   "model_predictions": len(semantic_rows)},
        "input_disposition": validation,
        "comparative_evaluation": comparison,
    }
    write_json(BASE / "final-dataset-and-evaluation-statistics.json", statistics)
    write_json(BASE / "semantic-assessment-export.json", {
        "schema": "expanded-final-semantic-assessment-v1",
        "allowed_categories": ["Exact", "Equivalent", "Minor Error", "Partial Translation", "Major Error"],
        "rows": semantic_rows,
    })
    print(json.dumps(statistics["totals"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
