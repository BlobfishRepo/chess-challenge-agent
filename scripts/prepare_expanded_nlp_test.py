"""Prepare natural and synthetic candidates for an independent NLP test."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from chess_app.grammar import challenge_text, compile_reward_machines, parse_challenge, validate_challenge
from chess_app.nlp.compositional import structure
from chess_app.nlp.compositional_builders import FAMILIES as COMPOSITIONAL_FAMILIES, generate
from chess_app.nlp.compositional_quality import quality_flags, render
from chess_app.nlp.historical_exposure import audit_candidate, build_historical_exposure
from chess_app.nlp.io import write_json
from chess_app.registry.storage import load_registry


ROOT = Path(__file__).resolve().parents[1]
REGISTRY = ROOT / "data/registry"


def natural_export(manifest: dict) -> dict:
    snapshot = load_registry(REGISTRY)
    legacy = {row["challengeId"]: row for row in json.loads((ROOT / "data/challenges.json").read_text(encoding="utf-8"))}
    encountered = {row["key"] for row in manifest["challenge_or_ancestor_ids"]}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    by_challenge: dict[str, list[dict]] = {}
    for annotation in snapshot.annotations:
        by_challenge.setdefault(annotation["challenge_id"], []).append(annotation)
    rows = []
    for challenge in snapshot.challenges:
        cid = challenge["challenge_id"]; old = legacy.get(cid)
        if challenge.get("source") != "chess_simp" or not old or old.get("reviewStatus") != "included": continue
        if cid in encountered or challenge.get("root_id") in encountered: continue
        annotations = []
        for annotation in sorted(by_challenge.get(cid, []), key=lambda row: row["annotation_id"]):
            variant = variants.get(annotation.get("text_variant_id"), {})
            annotations.append({key: annotation.get(key) for key in
                                ("annotation_id", "status", "grammar", "reason", "notes", "review_status",
                                 "human_reviewed", "reviewer", "annotation_state", "supersedes_annotation_id")}
                               | {"annotation_text": variant.get("text")})
        rows.append({"import_id": f"expanded-natural-{cid}", "challenge_id": cid,
                     "challenge_text": challenge["challenge_text"], "source": challenge.get("source"),
                     "source_reference": challenge.get("source_reference"), "root_id": challenge.get("root_id"),
                     "parent_id": challenge.get("parent_id"), "legacy_review": {
                         "review_status": old.get("reviewStatus"), "is_validated": old.get("isValidated"),
                         "rough_text": old.get("roughText"), "source_video_id": old.get("sourceVideoId"),
                         "source_url": old.get("sourceUrl")}, "existing_annotations": annotations,
                     "translation_response_template": {"import_id": f"expanded-natural-{cid}",
                         "challenge_id": cid, "grammar": None, "status": None, "reason": None}})
    return {"schema": "expanded-natural-translation-candidates-v1", "count": len(rows),
            "selection": "unused registry-unexposed legacy-included Chess Simp roots",
            "instructions": "Return one response row per import_id using grammar, or status ambiguous/unsupported with reason. Human approval remains a separate hash-bound step.",
            "candidates": rows}


def synthetic_inventory(manifest: dict, familiar: int, held_out: int, seed: int,
                        max_per_family: int = 12) -> dict:
    target_index = {row["key"] for row in manifest["canonical_targets"]}
    wording_index = {row["key"] for row in manifest["normalized_wordings"]}
    training_shapes = {row["key"] for row in manifest["training_structures"]}
    from chess_app.nlp.deterministic_profiles import normalized_wording
    families = tuple(family for category in COMPOSITIONAL_FAMILIES.values() for family in category)
    rng = random.Random(seed); selected = {"familiar": [], "held_out": []}; rejected = Counter(); seen_shapes = Counter()
    family_counts = Counter()
    attempts = 0; limit = 250000
    while attempts < limit and (len(selected["familiar"]) < familiar or len(selected["held_out"]) < held_out):
        attempts += 1; family = families[attempts % len(families)]
        try:
            ast, _, _ = generate(rng, family); validate_challenge(ast); compile_reward_machines(ast)
            grammar = challenge_text(ast); text = render(ast); shape = repr(structure(ast))
            from chess_app.nlp.deterministic_profiles import grammar_identity
            target = repr(grammar_identity(grammar)); wording = normalized_wording(text)
            if target in target_index: rejected["exact_target_overlap"] += 1; continue
            if wording in wording_index: rejected["wording_overlap"] += 1; continue
            flags = quality_flags(ast)
            if flags: rejected["quality_flags"] += 1; continue
            population = "familiar" if shape in training_shapes else "held_out"
            if len(selected[population]) >= (familiar if population == "familiar" else held_out): continue
            if family_counts[(population, family)] >= max_per_family:
                rejected["family_diversity_cap"] += 1; continue
            # Cap repeated structures to favor diversity while allowing a familiar population to fill.
            cap = 10 if population == "familiar" else 2
            if seen_shapes[(population, shape)] >= cap: rejected["structure_diversity_cap"] += 1; continue
            candidate = {"candidate_id": f"test-{population}-{len(selected[population])+1:03}",
                         "population": population, "family": family, "grammar": grammar,
                         "primary_description": text, "abstract_structure": shape,
                         "contrast_family": None, "quality_flags": flags,
                         "overlap_audit": audit_candidate(manifest, text=text, grammar=grammar)}
            if not candidate["overlap_audit"]["eligible_exact"]: rejected["exposure_audit"] += 1; continue
            selected[population].append(candidate); seen_shapes[(population, shape)] += 1
            family_counts[(population, family)] += 1
            target_index.add(target); wording_index.add(wording)
        except (TypeError, ValueError) as error:
            rejected["generation:" + str(error)[:80]] += 1
    return {"schema": "independent-synthetic-test-candidate-inventory-v1", "dry_run": True,
            "seed": seed, "requested": {"familiar": familiar, "held_out": held_out},
            "available": {key: len(value) for key, value in selected.items()}, "attempts": attempts,
            "selection_policy": {"exact_target_overlap": "forbidden across complete exposure manifest",
                                 "wording_overlap": "forbidden across complete exposure manifest",
                                 "familiar": "structure present in exact historical training populations",
                                 "held_out": "structure absent from exact historical training populations",
                                 "primary_wordings": 1, "max_per_family": max_per_family,
                                 "contrast_integrity": "all members must be assigned together; this dry run generated no contrast groups"},
            "rejections": dict(rejected), "populations": selected,
            "exposure_manifest_sha256": __import__("hashlib").sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()}


def distribution_summary(inventory: dict) -> dict:
    result = {"schema": "synthetic-test-distribution-v1", "populations": {}}
    constructs = ("FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN", "WITHIN",
                  "WITHIN_AFTER", "EACH_BLOCK", "PREVIOUS_TURN", "COUNT_EVENTS", "COUNT_MANS",
                  "EXISTS", "FORALL", "CAPTURE", "CHECK", "CASTLE", "EN_PASSANT")
    for population, rows in inventory["populations"].items():
        families = Counter(row["family"] for row in rows)
        top_level = Counter(rule.kind for row in rows for rule in parse_challenge(row["grammar"]).rules)
        structures = Counter(row["abstract_structure"] for row in rows)
        result["populations"][population] = {
            "targets": len(rows), "distinct_structures": len(structures),
            "maximum_targets_per_structure": max(structures.values(), default=0),
            "generation_families": dict(sorted(families.items())),
            "top_level_operators": dict(sorted(top_level.items())),
            "important_constructs": {name: sum(name + "(" in row["grammar"] for row in rows)
                                     for name in constructs},
            "quality_flags": dict(Counter(flag for row in rows for flag in row.get("quality_flags", []))),
        }
    return result


def dataset_statistics() -> dict:
    snapshot = load_registry(REGISTRY)
    examples = {row["example_id"]: row for row in snapshot.examples}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    stages = {
        "DS000008": "Chess-agent Core 50/10/10 preserved; NLP projection used 50 train + 10 validation as a 60-example semantic/model-comparison population; historical 10 used only for prior final evaluation.",
        "DS000009": "Generic Core training for all original FLAN/Qwen runs and compositional warm start; validation used throughout model comparison and corrective selection.",
        "DS000010": "Expanded Synthesis training for all original FLAN/Qwen runs and compositional warm start; validation used throughout model comparison and corrective selection.",
        "DS000011": "Added for compositional Qwen training; validation split projected exactly into familiar DS000012 and held-out DS000013 and used in corrective selection.",
        "DS000014": "Targeted corrective additions; corrective Qwen warm-started from compositional epoch 5.",
    }
    result = []
    for dataset_id in stages:
        dataset = next(row for row in snapshot.datasets if row["dataset_id"] == dataset_id)
        split_rows: dict[str, list[str]] = {}
        for member in dataset["examples"]:
            example = examples[member["example_id"]]; grammar = annotations[example["annotation_id"]].get("grammar")
            split_rows.setdefault(member["split"], []).append(grammar)
        result.append({"dataset_id": dataset_id, "name": dataset.get("name"),
                       "distinct_grammar_targets": len({g for values in split_rows.values() for g in values if g}),
                       "nl_examples": sum(map(len, split_rows.values())),
                       "splits": {name: {"examples": len(values), "distinct_grammar_targets": len({g for g in values if g})}
                                  for name, values in sorted(split_rows.items())}, "training_and_evaluation_use": stages[dataset_id]})
    plan_path = ROOT / "artifacts/synthesis/compositional/final-v2/targeted-refinement-v1/training-plan.json"
    plan = json.loads(plan_path.read_text(encoding="utf-8")); composition = {}
    for source in sorted({item["source"] for item in plan["training"]}):
        rows = [item["row"] for item in plan["training"] if item["source"] == source]
        composition[source] = {"unique_examples": len({row["example_id"] for row in rows}),
                               "distinct_targets": len({row["target"]["rules"][0] for row in rows}),
                               "plan_rows": len(rows)}
    configuration = json.loads((ROOT / "artifacts/synthesis/compositional/final-v2/qwen-targeted-corrective-v1/configuration.json").read_text(encoding="utf-8"))
    return {"schema": "final-report-nlp-dataset-statistics-v1", "datasets": result,
            "model_comparison_validation": {"core_semantic": 60, "generic": 67, "expanded": 114,
                "compositional_total": 777, "familiar_projection": 393, "held_out_projection": 384,
                "pooled_checkpoint_selection": 958},
            "corrective_replay": {"unique_plan_rows": len({item["row"]["example_id"] for item in plan["training"]}),
                "composition": composition, "weighted_training_draws_per_epoch": configuration.get("training_draws"),
                "epochs": configuration.get("epochs"),
                "optimizer_example_presentations": configuration.get("training_draws", 0) * configuration.get("epochs", 0),
                "note": "The 231 new DS000014 examples comprise 180 expansion and 51 timing rows. Training weights repeat the 180 expansion rows once per epoch, producing 1,311 draws from 1,131 unique plan rows; three epochs produce 3,933 presentations."}}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--familiar", type=int, default=100); parser.add_argument("--held-out", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20261219)
    parser.add_argument("--max-per-family", type=int, default=12)
    args = parser.parse_args()
    if args.output.exists(): parser.error(f"Output already exists: {args.output}")
    args.output.mkdir(parents=True)
    exposure = build_historical_exposure(ROOT)
    write_json(args.output / "historical-exposure.json", exposure)
    natural = natural_export(exposure)
    write_json(args.output / "natural-candidates.json", natural)
    write_json(args.output / "natural-translation-template.json",
               [row["translation_response_template"] for row in natural["candidates"]])
    synthetic = synthetic_inventory(exposure, args.familiar, args.held_out, args.seed, args.max_per_family)
    write_json(args.output / "synthetic-candidate-inventory.json", synthetic)
    write_json(args.output / "synthetic-distribution-summary.json", distribution_summary(synthetic))
    write_json(args.output / "dataset-statistics.json", dataset_statistics())
    write_json(args.output / "manifest.json", {"schema": "expanded-nlp-test-preparation-v1",
              "created_at_utc": datetime.now(timezone.utc).isoformat(), "published": False,
              "inference_run": False, "files": ["historical-exposure.json", "natural-candidates.json",
                                                   "natural-translation-template.json",
                                                   "synthetic-candidate-inventory.json",
                                                   "synthetic-distribution-summary.json", "dataset-statistics.json"]})
    return 0


if __name__ == "__main__": raise SystemExit(main())
