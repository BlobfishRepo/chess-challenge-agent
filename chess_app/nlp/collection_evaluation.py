"""Independent constrained or baseline evaluation of immutable collections."""

from __future__ import annotations

from pathlib import Path
from statistics import mean, median
import time
from typing import Any

from chess_app.nlp.composition import audit_evaluation_leakage
from chess_app.nlp.constrained_evaluation import _assess
from chess_app.nlp.dataset import load_prepared
from chess_app.nlp.io import read_json
from chess_app.nlp.model import Seq2SeqTranslator
from chess_app.registry.releases import resolve_dataset_release, resolve_evaluation_collection
from chess_app.registry.storage import load_registry


def evaluate_collection(registry_root: Path, collection_id: str, checkpoint: Path, *,
                        device: str = "cpu", constrained: bool = True) -> dict[str, Any]:
    snapshot = load_registry(registry_root)
    collection, rows = resolve_evaluation_collection(snapshot, collection_id)
    configuration = read_json(checkpoint / "nlp_configuration.json")
    composition = configuration.get("dataset_composition")
    leakage = []
    if composition:
        training_rows = []
        for source in composition.get("training_sources", []):
            if source.get("source") == "registry" and source.get("dataset_id"):
                _, splits = resolve_dataset_release(snapshot, source["dataset_id"])
            else:
                path = Path(source["path"])
                if not path.is_absolute(): path = registry_root.parent.parent / path
                _, splits = load_prepared(path)
            training_rows.extend(splits["train"])
        leakage = audit_evaluation_leakage(composition, training_rows, rows)
        if leakage:
            sample = "; ".join(f"{item['key']} ({item['training_example_id']} / {item['validation_example_id']})"
                               for item in leakage[:5])
            raise ValueError(f"Evaluation collection leaks into checkpoint training data: {sample}")
    translator = Seq2SeqTranslator(checkpoint, device=device, constrained_decoding=constrained)
    results = []
    for row in rows:
        expected = row["target"]["rules"][0]
        started = time.perf_counter(); diagnostic = translator.inspect(row["text"], constrained=constrained)
        duration = time.perf_counter() - started; raw = diagnostic.get("raw_generation") or ""
        results.append({"example_id": row["example_id"], "challenge_id": row.get("challenge_id"),
                        "text_variant_id": row.get("text_variant_id"), "text": row["text"], "expected": expected,
                        "raw_generation": raw, **_assess(raw, expected), "latency_seconds": duration,
                        "finished": bool(diagnostic.get("finished")),
                        "failure": diagnostic.get("validation_error"),
                        "constraint_failure": bool(diagnostic.get("constraint_failure"))})
    metrics = {"examples": len(results),
               "syntax_validity_rate": mean(row["syntax_valid"] for row in results),
               "static_validation_rate": mean(row["static_valid"] for row in results),
               "exact_match_accuracy": mean(row["exact_match"] for row in results),
               "mean_generation_latency_seconds": mean(row["latency_seconds"] for row in results),
               "median_generation_latency_seconds": median(row["latency_seconds"] for row in results),
               "failure_count": sum(bool(row["failure"]) for row in results),
               "truncation_count": sum(not row["finished"] for row in results),
               "constraint_failure_count": sum(row["constraint_failure"] for row in results)}
    return {"checkpoint": str(checkpoint), "checkpoint_configuration": configuration,
            "collection": collection, "decoder_mode": "grammar_constrained" if constrained else "unconstrained",
            "benchmark_policy": "Development benchmark: excluded from gradients and automatic checkpoint selection; results may guide future training.",
            "device": device, "leakage_audit": {"performed": composition is not None, "conflicts": leakage},
            "metrics": metrics, "examples": results}
