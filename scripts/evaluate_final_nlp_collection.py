"""Resumably evaluate one immutable collection with the frozen four-model roster."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from hashlib import file_digest, sha256
import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import uuid

import chess

from chess_app.core import ChessGame
from chess_app.grammar import EvaluationError
from chess_app.nlp.causal import CausalTranslator
from chess_app.nlp.contracts import TranslationResult, meaning_key
from chess_app.nlp.io import write_json
from chess_app.nlp.historical_exposure import audit_candidate
from chess_app.nlp.model import Seq2SeqTranslator
from chess_app.registry.releases import resolve_evaluation_collection
from chess_app.registry.storage import load_registry


ROOT = Path(__file__).resolve().parents[1]
ROSTER = ROOT / "artifacts/synthesis/compositional/final-v2/qwen-constrained-evaluation/final-held-out-core/selection.json"


def digest(value) -> str:
    return sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def weights_sha(path: Path) -> str:
    with path.open("rb") as stream: return file_digest(stream, "sha256").hexdigest()


def write_progress(path: Path, value: object) -> None:
    """Atomically replace resumable state without exposing partial JSON."""
    temporary = path.with_name(path.name + ".tmp-" + uuid.uuid4().hex)
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def summarize(details: list[dict]) -> dict:
    times = [row["latency_seconds"] for row in details]
    return {"examples": len(details), "static_valid": sum(row["static_valid"] for row in details),
            "executable": sum(row["executable"] for row in details),
            "canonical_match": sum(row["canonical_match"] for row in details),
            "latency_seconds": {"mean": mean(times) if times else None,
                                "median": median(times) if times else None, "total": sum(times)}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection_id"); parser.add_argument("output", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--models", nargs="*", help="Optional frozen roster names")
    parser.add_argument("--exposure-manifest", type=Path,
                        default=ROOT / "artifacts/nlp/expanded-test-preparation-v1/historical-exposure.json")
    args = parser.parse_args()
    snapshot = load_registry(ROOT / "data/registry")
    collection, rows = resolve_evaluation_collection(snapshot, args.collection_id)
    if collection.get("collection_kind") != "evaluation_collection": raise ValueError("Only immutable evaluation collections are accepted")
    exposure = json.loads(args.exposure_manifest.read_text(encoding="utf-8"))
    conflicts = []
    for row in rows:
        grammar = TranslationResult.from_dict(row["target"]).rules[0]
        audit = audit_candidate(exposure, text=row["text"], grammar=grammar,
                                challenge_ids=(row.get("challenge_id"), row.get("root_id")))
        if not audit["eligible_exact"]:
            conflicts.append({"example_id": row["example_id"], "audit": audit})
    if conflicts:
        raise ValueError(f"Collection overlaps frozen historical exposure ({len(conflicts)} rows); inference blocked")
    roster_payload = json.loads(ROSTER.read_text(encoding="utf-8")); roster = roster_payload["roster"]
    if args.models:
        unknown = set(args.models) - {item["name"] for item in roster}
        if unknown: raise ValueError(f"Unknown frozen models: {sorted(unknown)}")
        roster = [item for item in roster if item["name"] in args.models]
    args.output.mkdir(parents=True, exist_ok=True)
    membership = [{key: row.get(key) for key in ("example_id", "challenge_id", "text_variant_id")} for row in rows]
    run_manifest = {"schema": "frozen-four-model-evaluation-v1", "collection_id": args.collection_id,
                    "collection_manifest_hash": collection.get("manifest_hash"), "membership_sha256": digest(membership),
                    "examples": len(rows), "roster_sha256": digest(roster_payload),
                    "exposure_manifest_sha256": digest(exposure),
                    "decoding": "constrained_greedy", "semantic_assessment_ready": True}
    manifest_path = args.output / "manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != run_manifest:
        raise ValueError("Existing output manifest does not match this collection/roster")
    if not manifest_path.exists(): write_json(manifest_path, run_manifest)
    for item in roster:
        checkpoint = ROOT / item["checkpoint"]; weight = checkpoint / item["weights"]
        if weights_sha(weight) != item["weights_sha256"]: raise ValueError(f'Checkpoint identity changed: {item["name"]}')
        output = args.output / f'{item["name"]}.json'
        state = json.loads(output.read_text(encoding="utf-8")) if output.exists() else {
            "schema": "frozen-model-collection-results-v1", "status": "running", "checkpoint": item,
            "collection": {"dataset_id": args.collection_id, "manifest_hash": collection.get("manifest_hash"),
                           "membership_sha256": run_manifest["membership_sha256"]}, "details": []}
        completed = {row["example_id"] for row in state["details"]}
        translator = (Seq2SeqTranslator(checkpoint, args.device, constrained_decoding=True)
                      if item["decoder"] == "seq2seq" else CausalTranslator(checkpoint, args.device, constrained=True))
        for row in rows:
            if row["example_id"] in completed: continue
            started = perf_counter(); diagnostic = translator.inspect(row["text"]); latency = perf_counter() - started
            expected = TranslationResult.from_dict(row["target"]); predicted = None
            if diagnostic.get("translation") and not diagnostic.get("validation_error"):
                try: predicted = TranslationResult.from_dict(diagnostic["translation"])
                except (TypeError, ValueError): pass
            static_valid = bool(predicted and predicted.status == "translated" and predicted.rules)
            executable = False; execution_error = None
            if static_valid:
                try: ChessGame(predicted.grammar, chess.WHITE); executable = True
                except (ValueError, EvaluationError) as error: execution_error = str(error)
            state["details"].append({"example_id": row["example_id"], "challenge_id": row.get("challenge_id"),
                "text_variant_id": row.get("text_variant_id"), "dataset_id": args.collection_id,
                "text": row["text"], "reference": row["target"], "raw_generation": diagnostic.get("raw_generation"),
                "predicted": diagnostic.get("translation"), "validation_error": diagnostic.get("validation_error"),
                "static_valid": static_valid, "executable": executable, "execution_error": execution_error,
                "canonical_match": bool(predicted and meaning_key(predicted) == meaning_key(expected)),
                "latency_seconds": latency, "checkpoint_name": item["name"],
                "evaluated_at_utc": datetime.now(timezone.utc).isoformat()})
            state["metrics"] = summarize(state["details"]); write_progress(output, state)
        state["status"] = "complete"; state["metrics"] = summarize(state["details"]); write_progress(output, state)
    return 0


if __name__ == "__main__": raise SystemExit(main())
