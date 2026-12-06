"""Run and summarize a validation-only constrained beam comparison."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import importlib
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from chess_app.nlp.beam_evaluation import assess_ranked, ranked_metrics
from chess_app.nlp.composition import resolve_nlp_dataset
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.constrained_decoding import ConstrainedDecodingError
from chess_app.nlp.model import Seq2SeqTranslator
from chess_app.registry.storage import load_registry
from chess_app.grammar import parse_challenge

OUT = Path(__file__).resolve().parent
RUN = Path("runs/expanded-synthesis-base-native-30ep-v1")
COUNTS = {"core-nlp": 60, "DS000009": 67, "DS000010": 114}
WIDTHS = (1, 3, 5)


def read(path):
    return json.loads(path.read_bytes())


def run(output, device, threads, resume=False):
    snapshot = load_registry(Path("data/registry"))
    config = read(RUN / "configuration.json")
    stored = read(RUN / "epoch-020.json")
    inputs = []
    for dataset, size in COUNTS.items():
        _, splits = resolve_nlp_dataset(snapshot, dataset)
        rows = splits["validation"]
        assert len(rows) == size and set(config["validation_membership"][dataset]) == {
            row["example_id"] for row in rows}
        inputs.extend((dataset, row) for row in rows)
    translator = Seq2SeqTranslator(RUN / "best", device=device, torch_threads=threads)
    assert read(RUN / "best/nlp_configuration.json")["checkpoint_epoch"] == 20
    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "predictions.jsonl"
    completed = []
    if resume and predictions.exists():
        with predictions.open(encoding="utf-8") as stream:
            completed = [(row["beam_width"], row["dataset"], row["example_id"])
                         for row in map(json.loads, stream)]
        plan = [(width, dataset, row["example_id"]) for width in WIDTHS for dataset, row in inputs]
        if completed != plan[:len(completed)]:
            raise ValueError("Existing predictions are not an ordered prefix of this diagnostic")
    with predictions.open("a" if completed else "x", encoding="utf-8") as stream:
        for width in WIDTHS:
            remaining = [(index, dataset, row) for index, (dataset, row) in enumerate(inputs, 1)
                         if (width, dataset, row["example_id"]) not in completed]
            if not remaining:
                continue
            translator.inspect_candidates(inputs[0][1]["text"], beam_width=width, candidate_count=width)
            translator._constraint()._cache.clear()
            started = perf_counter()
            for index, dataset, row in remaining:
                began = perf_counter()
                candidates = translator.inspect_candidates(row["text"], beam_width=width, candidate_count=width)
                latency = perf_counter() - began
                reference = TranslationResult.from_dict(row["target"])
                result = {"dataset": dataset, "beam_width": width, "example_id": row["example_id"],
                          "challenge_id": row.get("challenge_id"), "text": row["text"],
                          "reference": reference.grammar, "latency_seconds": latency,
                          "shared_lexical_cache": True,
                          **assess_ranked(candidates, reference)}
                if width == 1:
                    began = perf_counter()
                    try:
                        tokens, _ = translator._generate_greedy(row["text"], True)
                        old = translator._candidate(tokens, None, True)
                    except ConstrainedDecodingError as error:
                        old = translator._candidate([], None, True, error=error)
                    legacy_latency = perf_counter() - began
                    historical = stored["raw_generations"][row["text"]]
                    old_assessment = assess_ranked([old], reference)["candidates"][0]
                    parity_fields = ("token_ids", "raw_generation", "translation", "status", "syntax_valid",
                                     "static_valid", "canonical_match", "finished")
                    result["width_one_parity"] = {key: old_assessment[key] == result["candidates"][0][key]
                                                  for key in parity_fields}
                    result["width_one_parity"].update(legacy_latency_seconds=legacy_latency,
                        matches_stored_raw=historical["raw_generation"] == old["raw_generation"],
                        matches_stored_finished=historical["finished"] == old["finished"])
                    if not all(result["width_one_parity"][key] for key in parity_fields):
                        raise ValueError(f"Width-one token/translation parity failed for {row['example_id']}")
                stream.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                if index % 25 == 0 or index == len(inputs):
                    print(f"width={width} rows={index}/{len(inputs)} elapsed={perf_counter()-started:.1f}s", flush=True)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def repeated_operand(node):
    children = getattr(node, "rules", getattr(node, "args", ()))
    return ((getattr(node, "name", "") in {"AND", "OR"} and len(set(children)) < len(children))
            or any(repeated_operand(child) for child in children))


def timing(rows):
    metrics = ranked_metrics(rows)
    return {key: value for key, value in metrics.items()
            if key == "examples" or "latency" in key or key == "summed_inference_seconds"}


def report(output):
    audit = importlib.import_module("artifacts.nlp.review-evidence.post-expansion-audit.build_audit")
    previous = read(OUT.parent / "post-expansion-audit/confidence-probe.json")
    probe_ids = {row["example_id"] for row in previous}
    groups = defaultdict(list)
    by_example = defaultdict(dict)
    with (output / "predictions.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            groups[row["beam_width"], row["dataset"]].append(row)
            by_example[row["example_id"]][row["beam_width"]] = row
    summary = {"checkpoint": str(RUN / "best"), "checkpoint_epoch": 20,
               "length_penalty": 1.0, "beam_early_stopping": False,
               "tokenizer_sha256": sha256((RUN / "best/tokenizer.json").read_bytes()).hexdigest(),
               "widths": {}, "confidence_recovery": {}, "core_error_recovery": {}}
    comparison, recovery = [], []
    for width in WIDTHS:
        summary["widths"][width] = {}
        for dataset, count in COUNTS.items():
            rows = groups[width, dataset]
            if len(rows) != count:
                raise ValueError(f"Incomplete width {width} dataset {dataset}")
            stats = ranked_metrics(rows)
            stats["lexical_cache_timing_segments"] = {}
            for enabled in (False, True):
                segment = [r for r in rows if bool(r.get("shared_lexical_cache")) == enabled]
                if not segment:
                    continue
                label = "enabled" if enabled else "before_optimization"
                stats["lexical_cache_timing_segments"][label] = {
                    "measured": timing(segment),
                    "same_input_width_one": timing([by_example[r["example_id"]][1] for r in segment]),
                }
                if width == 5:
                    stats["lexical_cache_timing_segments"][label]["same_input_width_three"] = timing(
                        [by_example[r["example_id"]][3] for r in segment])
            transitions = Counter()
            successful_lower = []
            top1_repeated = 0
            distinct_structures = []
            for row in rows:
                base = by_example[row["example_id"]][1]["candidates"][0]
                top = row["candidates"][0]
                transition = ("preserved" if base["canonical_match"] and top["canonical_match"] else
                              "top1_recovery" if top["canonical_match"] else
                              "top1_regression" if base["canonical_match"] else
                              "lower_rank_recovery" if row["first_correct_rank"] else "no_reference")
                transitions[transition] += 1
                base_translation = base["translation"]
                top_translation = top["translation"]
                structural_alternatives = len({audit.grammar_identity(candidate["translation"]["rules"][0])
                                               for candidate in row["candidates"] if candidate["executable"]})
                distinct_structures.append(structural_alternatives)
                if top["executable"]:
                    top1_repeated += repeated_operand(parse_challenge(top_translation["rules"][0]))
                rank = row["first_correct_rank"]
                if rank and rank > 1:
                    answer = row["candidates"][rank - 1]
                    successful_lower.append((len(answer["token_ids"]) - len(top["token_ids"]),
                                             top["sequence_score"] - answer["sequence_score"]))
                item = {"dataset": dataset, "example_id": row["example_id"], "challenge_id": row["challenge_id"],
                        "beam_width": width, "text": row["text"], "reference": row["reference"],
                        "greedy_raw": base["raw_generation"], "beam_top1_raw": top["raw_generation"],
                        "greedy_exact": base["canonical_match"], "beam_top1_exact": top["canonical_match"],
                        "first_correct_rank": row["first_correct_rank"], "transition": transition,
                        "distinct_executable": row["distinct_executable"], "latency_seconds": row["latency_seconds"]}
                comparison.append(item)
                if row["example_id"] in probe_ids:
                    summary["confidence_recovery"].setdefault(row["example_id"], {})[width] = row["first_correct_rank"]
                if dataset == "core-nlp":
                    base_rules = (base_translation or {}).get("rules") or [""]
                    top_rules = (top_translation or {}).get("rules") or [""]
                    flags = audit.diagnostic_errors(row["reference"], base_rules[0], base["status"], base["canonical_match"])
                    if sum(audit.shape(row["reference"])["rules"].values()) > 1:
                        flags.add("reference compound")
                    new_flags = audit.diagnostic_errors(row["reference"], top_rules[0], top["status"], top["canonical_match"])
                    labels = sorted(flags)
                    recovery.append({**item, "greedy_error_flags": "|".join(labels),
                                     "top1_error_flags": "|".join(sorted(new_flags)),
                                     "normalized_structural_alternatives": structural_alternatives,
                                     "beam_candidate_token_lengths": "|".join(str(len(c["token_ids"]) - 1)
                                                                               for c in row["candidates"])})
                    if not base["canonical_match"]:
                        for flag in labels:
                            counts = summary["core_error_recovery"].setdefault(width, {}).setdefault(flag, Counter())
                            counts["baseline_errors"] += 1
                            counts["oracle_recovered"] += row["first_correct_rank"] is not None
                            counts["top1_recovered"] += top["canonical_match"]
            stats["transitions"] = dict(transitions)
            stats["mean_search_steps"] = mean(r["candidates"][0].get("search_steps",
                                                                  len(r["candidates"][0]["token_ids"]) - 1)
                                              for r in rows)
            stats["mean_distinct_normalized_structures"] = mean(distinct_structures)
            stats["top1_repeated_operands"] = top1_repeated
            stats["lower_rank_correct_lengths_vs_top1"] = {
                "count": len(successful_lower),
                "shorter": sum(length < 0 for length, _ in successful_lower),
                "equal": sum(length == 0 for length, _ in successful_lower),
                "longer": sum(length > 0 for length, _ in successful_lower),
                "mean_token_length_delta": mean(length for length, _ in successful_lower) if successful_lower else None,
                "mean_score_gap": mean(gap for _, gap in successful_lower) if successful_lower else None,
            }
            stats["regressions_with_reference_retained"] = sum(
                by_example[r["example_id"]][1]["candidates"][0]["canonical_match"]
                and not r["candidates"][0]["canonical_match"] and r["first_correct_rank"] is not None for r in rows)
            if width == 1:
                parity = [row["width_one_parity"] for row in rows]
                stats["parity"] = {key: sum(row[key] for row in parity) for key in parity[0] if key != "legacy_latency_seconds"}
                stats["legacy_mean_latency_seconds"] = mean(row["legacy_latency_seconds"] for row in parity)
            summary["widths"][width][dataset] = stats
    write_csv(output / "prediction-comparison.csv", comparison)
    write_csv(output / "core-recovery-analysis.csv", recovery)
    (output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue a diagnostic with complete JSONL rows")
    args = parser.parse_args()
    if not args.report_only:
        run(args.output, args.device, args.threads, args.resume)
    report(args.output)


if __name__ == "__main__":
    main()
