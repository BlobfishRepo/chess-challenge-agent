"""Summarize a causal pilot and aligned seq2seq reference predictions."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean

from chess_app.grammar import ParseError, ValidationError, parse_challenge, validate_challenge


FEATURES = {
    "actor_ownership": ("ACTOR", "SELF", "OPP", "MANS"),
    "moving_captured": ("MAN(T)", "CAPTURED_TYPE"),
    "logic_negation": ("NOT", "OR", "FORBID"),
    "temporal": ("WHEN", "BEFORE", "WITHIN", "SEQUENCE", "AT_END"),
    "quantification_binding": ("EXISTS", "FORALL"),
    "history": ("PREVIOUS_TURN", "EVER_OCCURRED", "COUNT_EVENTS"),
    "geometry": ("DISTANCE", "FILE", "RANK", "COLOR"),
    "compound": (",ACHIEVE", ",FORBID", ",WHEN", ",AT_END"),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qwen", type=Path, required=True)
    parser.add_argument("--flan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    qwen = json.loads(args.qwen.read_text())
    flan = json.loads(args.flan.read_text())
    qdetails = {row["example_id"]: row for row in qwen["validation_report"]["details"]}
    fdetails = {row["example_id"]: row for row in flan["validation_report"]["details"]}
    membership = qwen["validation_report"]["per_dataset"]
    qraw = qwen["raw_generations"]
    populations = {}
    # Recover population membership from the stable ordering in per-population
    # metrics by matching IDs against the training configuration's manifest.
    config = json.loads((args.qwen.parent / "configuration.json").read_text())
    ids_by_population = config["dataset_composition"]["validation_membership"]
    for name, ids in ids_by_population.items():
        rows = [qdetails[item] for item in ids]
        diagnostics = [qraw[row["text"]] for row in rows]
        target_scores = defaultdict(list)
        syntax_valid = static_valid = 0
        for row, diagnostic in zip(rows, diagnostics):
            target_scores[tuple(row["expected"]["rules"])].append(row["canonical_match"])
            raw = diagnostic["raw_generation"].strip()
            if raw.startswith("TRANSLATED"):
                grammar = raw[len("TRANSLATED"):].strip()
                try:
                    ast = parse_challenge(grammar)
                    syntax_valid += 1
                    try:
                        validate_challenge(ast); static_valid += 1
                    except ValidationError:
                        pass
                except ParseError:
                    pass
        populations[name] = {
            **membership[name],
            "canonical_matches": sum(row["canonical_match"] for row in rows),
            "syntax_valid_rate": syntax_valid / len(rows),
            "static_valid_rate": static_valid / len(rows),
            "truncations": sum(item["truncated"] for item in diagnostics),
            "truncation_rate": mean(item["truncated"] for item in diagnostics),
            "mean_generated_tokens": mean(item["generated_tokens"] for item in diagnostics),
            "mean_latency_seconds": mean(item["latency_seconds"] for item in diagnostics),
            "target_macro_exact_match": mean(mean(values) for values in target_scores.values()),
            "distinct_targets": len(target_scores),
        }
    core_ids = ids_by_population["core-nlp"]
    corrected = [item for item in core_ids if qdetails[item]["canonical_match"] and not fdetails[item]["canonical_match"]]
    regressed = [item for item in core_ids if not qdetails[item]["canonical_match"] and fdetails[item]["canonical_match"]]
    persistent = [item for item in core_ids if not qdetails[item]["canonical_match"] and not fdetails[item]["canonical_match"]]
    features = {}
    for name, needles in FEATURES.items():
        selected = [item for item in core_ids if any(needle in qdetails[item]["expected"]["rules"][0] for needle in needles)]
        features[name] = {"examples": len(selected),
            "qwen_exact": sum(qdetails[item]["canonical_match"] for item in selected),
            "flan_exact": sum(fdetails[item]["canonical_match"] for item in selected),
            "corrected": sum(item in corrected for item in selected),
            "regressed": sum(item in regressed for item in selected)}
    def examples(ids):
        return [{"example_id": item, "text": qdetails[item]["text"],
                 "expected": qdetails[item]["expected"]["rules"][0],
                 "qwen": qraw[qdetails[item]["text"]]["raw_generation"],
                 "flan": flan["raw_generations"][qdetails[item]["text"]]["raw_generation"]}
                for item in ids]
    report = {"populations": populations,
              "core_transition_counts": {"corrected": len(corrected), "regressed": len(regressed),
                                         "persistent_failures": len(persistent),
                                         "shared_exact": len(core_ids)-len(corrected)-len(regressed)-len(persistent)},
              "feature_comparison": features,
              "corrected_examples": examples(corrected), "regressed_examples": examples(regressed),
              "persistent_failure_examples": examples(persistent[:10])}
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"populations": populations, "core_transition_counts": report["core_transition_counts"],
                      "feature_comparison": features}, indent=2))


if __name__ == "__main__":
    main()
