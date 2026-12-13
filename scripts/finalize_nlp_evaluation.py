"""Freeze the final Core NLP checkpoint roster after full corrective validation."""

import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import file_digest
import json
from pathlib import Path
from statistics import mean, median
from time import monotonic, perf_counter, sleep

import chess

from chess_app.core import ChessGame
from chess_app.nlp.composition import _combine, holdout_key_builder, resolve_nlp_dataset
from chess_app.nlp.contracts import TranslationResult, meaning_key, text_hash
from chess_app.nlp.io import read_json, write_json
from chess_app.registry.storage import load_registry


ROOT = Path("artifacts/synthesis/compositional/final-v2")
CORRECTIVE = ROOT / "qwen-targeted-corrective-v1"
BASELINE = ROOT / "qwen-constrained-evaluation"
PLAN = ROOT / "targeted-refinement-v1/training-plan.json"
OUT = BASELINE / "final-held-out-core"
CONFIGURED = {
    "flan_t5_base_epoch_20": Path("runs/expanded-synthesis-base-native-30ep-v1/best"),
    "original_qwen_epoch_5": Path("runs/qwen2.5-coder-1.5b-pilot/main-v3/checkpoint-005"),
    "compositional_qwen_epoch_5": ROOT / "qwen-training-v1/checkpoint-005",
}
POPULATIONS = {"generic": 67, "expanded": 114, "familiar": 393, "compositional": 384}
SYNTHESIS_RELEASES = {"generic": "DS000009", "expanded": "DS000010",
                      "familiar": "DS000012", "compositional": "DS000013"}


def sha(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def full_validation(epochs=(1, 3), populations=tuple(POPULATIONS)):
    """Resume missing full-population reports using the existing causal decoder."""
    import gc
    import torch
    from chess_app.nlp.causal import CausalTranslator
    from chess_app.nlp.evaluation import evaluate_examples
    from scripts.evaluate_qwen_constraints import recorded_validation

    parent = ROOT / "qwen-training-v1"
    config = read_json(parent / "configuration.json")["dataset_composition"]
    for epoch in epochs:
        jobs = {name: CORRECTIVE / f"full-validation-{name}-{epoch:03}.json"
                for name in populations}
        if all(output.is_file() for output in jobs.values()):
            continue
        model = CausalTranslator(CORRECTIVE / f"checkpoint-{epoch:03}", "cuda", constrained=True)
        for name, output in jobs.items():
            if output.exists():
                continue
            dataset = SYNTHESIS_RELEASES[name]
            rows = recorded_validation(parent, config, {dataset: config["validation_membership"][dataset]}, [5])
            baseline = read_json(BASELINE / name / "constrained-005.json")
            if len(rows) != POPULATIONS[name]:
                raise ValueError(f"Unexpected validation count for {name}")
            model.generations.clear()
            print(f"epoch={epoch} {name} n={len(rows)}", flush=True)
            report = evaluate_examples(rows, model, progress=lambda i, _: (
                print(f"{i}/{len(rows)}", flush=True) if i % 25 == 0 else None))
            raw = list(model.generations.values())
            times = [row["latency_seconds"] for row in raw]
            write_json(output, {"epoch": epoch, "population": name, "decoder": "causal_constrained",
                                "baseline_populations": baseline["populations"], "validation_report": report,
                                "latency_seconds": {"mean": mean(times), "median": median(times)},
                                "truncations": sum(row.get("truncated", False) for row in raw),
                                "raw_generations": model.generations})
            print(output, report["metrics"]["canonical_match_rate"], flush=True)
        del model
        gc.collect()
        torch.cuda.empty_cache()


def freeze_selection(wait_minutes: int):
    path = OUT / "selection.json"
    if path.exists():
        return read_json(path)
    inputs = {(epoch, name): CORRECTIVE / f"full-validation-{name}-{epoch:03}.json"
              for epoch in (1, 3) for name in POPULATIONS}
    deadline = monotonic() + 60 * wait_minutes
    while True:
        try:
            finished = {key: read_json(report) for key, report in inputs.items()}
            break
        except (FileNotFoundError, json.JSONDecodeError):
            if monotonic() >= deadline:
                raise ValueError("Full validation results are required before selecting final checkpoints") from None
            sleep(5)
    semantic = read_json(CORRECTIVE / "corrective-nlp-semantic-comparison.json")["core_aggregates"]
    scores = {}
    for epoch in (1, 3):
        populations = {}
        for name, count in POPULATIONS.items():
            report = finished[epoch, name]
            metrics = report["validation_report"]["metrics"]
            baseline = read_json(BASELINE / name / "constrained-005.json")
            corresponding = {row["example_id"]: (row["text"], row["expected"])
                             for row in baseline["validation_report"]["details"]}
            actual = {row["example_id"]: (row["text"], row["expected"])
                      for row in report["validation_report"]["details"]}
            if report["epoch"] != epoch or metrics["examples"] != count or actual != corresponding:
                raise ValueError(f"Validation membership mismatch for {name}, epoch {epoch}")
            populations[name] = {"n": count, "exact": round(metrics["canonical_match_rate"] * count),
                                 "baseline_exact": round(baseline["populations"]["combined"]["canonical_match_rate"] * count),
                                 "report": inputs[epoch, name].as_posix()}
        scores[epoch] = {"core_ab": semantic[f"corrective_epoch_{epoch}"]["confirmed_semantic_accuracy"]["count"],
                         "synthesis_exact": sum(p["exact"] for p in populations.values()),
                         "held_out_structure_exact": populations["compositional"]["exact"],
                         "synthesis": populations}
    epoch = max(scores, key=lambda e: (scores[e]["core_ab"], scores[e]["synthesis_exact"],
                                       scores[e]["held_out_structure_exact"], -e))
    checkpoints = {**CONFIGURED, f"corrective_qwen_epoch_{epoch}": CORRECTIVE / f"checkpoint-{epoch:03}"}
    roster = []
    for name, checkpoint in checkpoints.items():
        seq2seq = name.startswith("flan")
        weights = "model.safetensors" if seq2seq else "adapter_model.safetensors"
        roster.append({"name": name, "checkpoint": checkpoint.as_posix(), "decoder": "seq2seq" if seq2seq else "causal",
                       "weights": weights, "weights_sha256": sha(checkpoint / weights)})
    result = {"locked_at_utc": datetime.now(timezone.utc).isoformat(),
              "selection_rule": ["Maximize confirmed A+B on saved Core NLP validation (60).",
                                 "Then maximize pooled canonical matches across full synthesis validation (958).",
                                 "Then maximize held-out structure canonical matches; then prefer the earlier epoch."],
              "selected_corrective_epoch": epoch, "validation_evidence": scores, "roster": roster,
              "generation": "Constrained greedy, native checkpoint tokenizer, saved generation limits"}
    write_json(path, result)
    print(f"Locked corrective epoch {epoch} and checkpoint roster before resolving the Core test split", flush=True)
    return result


def audit_overlap(roster):
    snapshot = load_registry(Path("data/registry"))
    _, core = resolve_nlp_dataset(snapshot, "core-nlp")
    test = core["test"]
    if len(test) != 10:
        raise ValueError("Expected ten examples in the protected split")
    keys_for = holdout_key_builder(snapshot)
    test_keys = set().union(*(keys_for(row) for row in test))
    test_digest = text_hash(json.dumps(test, ensure_ascii=False, sort_keys=True))
    core_ids = {row["example_id"] for row in core["validation"] + test}
    older_membership = {row["example_id"] for dataset in snapshot.datasets
                        if dataset["dataset_id"] < "DS000008" for row in dataset["examples"]}
    shared = core_ids & older_membership
    if len(shared) != 21:
        raise ValueError("Historical Core registry intersection differs from the recorded count")
    plan = read_json(PLAN)
    corrective_rows = [item["row"] for item in plan["training"]]
    if plan["status"] != "published_and_holdout_verified" or len({row["example_id"] for row in corrective_rows}) != 1131:
        raise ValueError("Corrective training plan differs from its published population")
    reports = {}
    for item in roster:
        name, checkpoint = item["name"], Path(item["checkpoint"])
        if sha(checkpoint / item["weights"]) != item["weights_sha256"]:
            raise ValueError("Checkpoint hash changed after selection")
        if name.startswith("corrective"):
            rows = corrective_rows
        else:
            config = read_json(checkpoint.parent / "configuration.json")["dataset_composition"]
            if not any(entry["source"] == "DS000008:test" and entry["rows_sha256"] == test_digest
                       for entry in config["resolved_holdouts"]):
                raise ValueError(f"Protected split hash differs from saved holdout evidence for {name}")
            entries = []
            for source in config["training_sources"]:
                dataset = source["dataset_id"]
                manifest, splits = resolve_nlp_dataset(snapshot, dataset)
                if manifest["registry_manifest_hash"] != source["manifest_hash"]:
                    raise ValueError(f"Training release hash mismatch for {dataset}")
                entries.append((Path(dataset), manifest, splits["train"]))
            rows, _ = _combine(entries, "training")
            if text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != config["combined_train_sha256"]:
                raise ValueError(f"Could not reproduce the recorded training population for {name}")
        direct = {row["example_id"] for row in rows}
        overlap = Counter(key.split(":", 1)[0] for row in rows for key in keys_for(row) & test_keys)
        reports[name] = {"distinct_training_rows": len(rows), "test_overlap_keys": dict(overlap),
                         "prior_release_core_ids_in_training": len(direct & shared),
                         "core_ids_in_training": len(direct & core_ids)}
        if name.startswith("corrective"):
            reports[name]["warm_start_overlap"] = reports["compositional_qwen_epoch_5"]["test_overlap_keys"]
    audit = {"test_rows": len(test), "test_rows_sha256": test_digest,
             "core_ids_in_earlier_registry_releases": len(shared),
             "policy": "Exact training population reconstruction where independent; corrective plan and warm-start audit. Match IDs, ancestry, variant linkage, normalized wording and parsed grammar.",
             "checkpoints": reports}
    path = OUT / "overlap-audit.json"
    if not path.exists():
        write_json(path, audit)
    if any(report["test_overlap_keys"] for report in reports.values()):
        raise ValueError("Known protected test overlap; inference blocked. See overlap-audit.json")
    return test


def evaluate(item, rows):
    from chess_app.nlp.causal import CausalTranslator
    from chess_app.nlp.model import Seq2SeqTranslator
    from chess_app.grammar import EvaluationError

    path = Path(item["checkpoint"])
    translator = (Seq2SeqTranslator(path, "cuda", constrained_decoding=True)
                  if item["decoder"] == "seq2seq" else CausalTranslator(path, "cuda", constrained=True))
    details = []
    for row in rows:
        started = perf_counter()
        diagnostic = translator.inspect(row["text"])
        seconds = perf_counter() - started
        expected = TranslationResult.from_dict(row["target"])
        prediction = (TranslationResult.from_dict(diagnostic["translation"])
                      if diagnostic.get("translation") and not diagnostic.get("validation_error") else None)
        static_valid = prediction is not None and prediction.status == "translated"
        runtime_error = None
        executable = False
        if static_valid:
            try:
                ChessGame(prediction.grammar, chess.WHITE)
                executable = True
            except (ValueError, EvaluationError) as error:
                runtime_error = str(error)
        details.append({"example_id": row["example_id"], "challenge_id": row["challenge_id"],
                        "text": row["text"], "expected": expected.to_dict(), "diagnostic": diagnostic,
                        "static_valid": static_valid, "reward_machine_initializes": executable,
                        "runtime_error": runtime_error, "seconds": seconds,
                        "canonical_match": prediction is not None and meaning_key(prediction) == meaning_key(expected)})
    metrics = {field: sum(row[field] for row in details)
               for field in ("static_valid", "reward_machine_initializes", "canonical_match")}
    times = [row["seconds"] for row in details]
    return {"checkpoint": item, "n": len(details), "counts": metrics,
            "latency_seconds": {"mean": mean(times), "median": median(times)},
            "execution_scope": "Reward-machine initialization from ordinary starting position, not a proof over all histories",
            "details": details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wait-minutes", type=int, default=0)
    parser.add_argument("--run-validation", action="store_true", help="Run missing validation before the test gate")
    parser.add_argument("--validation-only", action="store_true", help="Do not proceed to selection or held-out inference")
    parser.add_argument("--validation-epochs", type=int, choices=(1, 3), nargs="+", default=(1, 3))
    parser.add_argument("--validation-populations", choices=tuple(POPULATIONS), nargs="+", default=tuple(POPULATIONS))
    args = parser.parse_args()
    if args.run_validation or args.validation_only:
        full_validation(args.validation_epochs, args.validation_populations)
    if args.validation_only:
        return
    selection = freeze_selection(args.wait_minutes)
    rows = audit_overlap(selection["roster"])
    for item in selection["roster"]:
        output = OUT / f'{item["name"]}.json'
        if not output.exists():
            report = evaluate(item, rows)
            write_json(output, report)
            print(output, report["counts"], flush=True)


if __name__ == "__main__":
    main()
