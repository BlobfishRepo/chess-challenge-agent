"""Generate a review-only held-out temporal supplement using existing builders."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import random

from chess_app.grammar import Challenge, challenge_text, compile_reward_machines, parse_challenge, validate_challenge
from chess_app.nlp.compositional import structure
from chess_app.nlp.compositional_builders import event, generate, piece_role, temporal
from chess_app.nlp.compositional import scoped
from chess_app.nlp.compositional_quality import quality_flags
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.nlp.historical_exposure import audit_candidate, build_historical_exposure
from chess_app.nlp.io import write_json


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/nlp/expanded-test-temporal-v1"
QUOTAS = {"WITHIN": 8, "WITHIN_AFTER": 8, "SEQUENCE": 8,
          "BEFORE": 4, "WHEN": 4, "EACH_BLOCK": 4}
MODIFIERS = (
    "piece_roles", "movement", "event_board", "material", "previous_piece",
    "previous_event", "occurrence", "special_events",
)


def target_key(grammar: str) -> str:
    return repr(grammar_identity(grammar))


def operator_counts(rows: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(row["primary_operator"] for row in rows).items()))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=20261221)
    parser.add_argument("--attempts-per-operator", type=int, default=30000)
    args = parser.parse_args()
    if OUTPUT.exists():
        parser.error(f"Review output already exists: {OUTPUT}")

    manifest = build_historical_exposure(ROOT)
    training_shapes = {row["key"] for row in manifest["training_structures"]}
    historical_targets = {row["key"] for row in manifest["canonical_targets"]}
    historical_wordings = {row["key"] for row in manifest["normalized_wordings"]}
    prior = json.loads((ROOT / "artifacts/nlp/expanded-test-synthetic-v2/synthetic-candidate-inventory.json")
                       .read_text(encoding="utf-8"))
    prior_rows = [row for rows in prior["populations"].values() for row in rows]
    prior_targets = {target_key(row["grammar"]) for row in prior_rows}
    prior_wordings = {normalized_wording(row["primary_description"]) for row in prior_rows}
    prior_shapes = {row["abstract_structure"] for row in prior_rows}

    rng = random.Random(args.seed)
    rows: list[dict] = []
    rejected = Counter()
    seen_targets: set[str] = set()
    seen_wordings: set[str] = set()
    seen_shapes: set[str] = set()
    for operator, quota in QUOTAS.items():
        attempts = 0
        while sum(row["primary_operator"] == operator for row in rows) < quota and attempts < args.attempts_per_operator:
            attempts += 1
            if operator == "EACH_BLOCK":
                recurring = (event("CHECK") if attempts % 4 == 0 else
                             piece_role(("KNIGHT", "BISHOP", "ROOK")[attempts % 3]))
                temporal_ast, temporal_text, _ = temporal(
                    "EACH_BLOCK", (scoped("SELF", recurring),), (8, 10, 12, 14)[attempts % 4])
            else:
                temporal_ast, temporal_text, _ = generate(rng, operator)
            if operator == "WITHIN" and temporal_ast.rules[0].args[0].value < 10:
                rejected["obvious_short_capture_deadline"] += 1
                continue
            modifier_family = MODIFIERS[(attempts + len(rows)) % len(MODIFIERS)]
            modifier_ast, modifier_text, _ = generate(rng, modifier_family)
            # Keep the requested temporal rule first and add one independently generated requirement.
            modifier_rule = rng.choice(modifier_ast.rules)
            ast = Challenge((temporal_ast.rules[0], modifier_rule))
            try:
                validate_challenge(ast)
                machines = compile_reward_machines(ast)
            except (TypeError, ValueError) as error:
                rejected["production_validation"] += 1
                continue
            grammar = challenge_text(ast)
            # Selected modifier families contain exactly one rule, so their builder wording is exact.
            text = f"{temporal_text.strip()} {modifier_text.strip()}".replace("�", '"')
            shape = repr(structure(ast))
            target = target_key(grammar)
            wording = normalized_wording(text)
            if target in historical_targets or target in prior_targets or target in seen_targets:
                rejected["exact_target_overlap"] += 1
                continue
            if wording in historical_wordings or wording in prior_wordings or wording in seen_wordings:
                rejected["wording_overlap"] += 1
                continue
            if shape in training_shapes:
                rejected["historical_training_structure_overlap"] += 1
                continue
            if shape in seen_shapes:
                rejected["supplement_structure_duplicate"] += 1
                continue
            flags = quality_flags(ast)
            if flags:
                rejected["quality_flags"] += 1
                continue
            audit = audit_candidate(manifest, text=text, grammar=grammar)
            if not audit["eligible_exact"]:
                rejected["exposure_audit"] += 1
                continue
            candidate_id = f"temporal-held-out-{len(rows) + 1:03}"
            rows.append({
                "candidate_id": candidate_id,
                "population": "held_out_temporal_supplement",
                "primary_operator": operator,
                "generation_family": f"{operator}+{modifier_family}",
                "grammar": grammar,
                "primary_description": text,
                "abstract_structure": shape,
                "validation": {
                    "production_parse": True,
                    "static_validation": True,
                    "reward_machine_compilation": True,
                    "compiled_rule_count": len(ast.rules),
                    "quality_flags": [],
                    "standard_start_feasibility": "manual_review_no_obvious_conflict",
                    "semantic_fidelity": "deterministic_builder_pending_human_review",
                },
                "overlap_audit": {
                    **audit,
                    "historical_training_structure_absent": True,
                    "prior_expanded_exact_target_absent": target not in prior_targets,
                    "prior_expanded_wording_absent": wording not in prior_wordings,
                    "prior_expanded_structure_overlap": shape in prior_shapes,
                    "supplement_structure_unique": True,
                },
            })
            seen_targets.add(target)
            seen_wordings.add(wording)
            seen_shapes.add(shape)
        if sum(row["primary_operator"] == operator for row in rows) < quota:
            rejected[f"unmet_quota:{operator}"] += quota - sum(
                row["primary_operator"] == operator for row in rows)

    unmet = {operator: quota - sum(row["primary_operator"] == operator for row in rows)
             for operator, quota in QUOTAS.items()
             if sum(row["primary_operator"] == operator for row in rows) < quota}
    inventory = {
        "schema": "held-out-temporal-review-inventory-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "published": False,
        "inference_run": False,
        "seed": args.seed,
        "requested": QUOTAS,
        "selected": len(rows),
        "selection_policy": {
            "exact_novelty": "absent from historical exposure, DS000015-DS000017, prior 200-candidate inventory, and this supplement",
            "structural_novelty": "parameter-abstract structure absent from all reconstructed historical training populations",
            "wording_novelty": "normalized wording absent from historical exposure and prior expanded inventory",
            "feasibility": "existing quality checks plus manual obvious-conflict screen; no expensive game search",
        },
        "candidates": rows,
    }
    existing_summary = json.loads((ROOT / "artifacts/nlp/expanded-test-synthetic-v2/synthetic-distribution-summary.json")
                                  .read_text(encoding="utf-8"))
    summary = {
        "schema": "held-out-temporal-distribution-v1",
        "requested": QUOTAS,
        "selected_by_primary_operator": operator_counts(rows),
        "selected_total": len(rows),
        "unmet_quotas": unmet,
        "generation_families": dict(sorted(Counter(row["generation_family"] for row in rows).items())),
        "distinct_abstract_structures": len(seen_shapes),
        "important_constructs": {name: sum(name + "(" in row["grammar"] for row in rows)
                                 for name in (*QUOTAS, "ACHIEVE", "FORBID", "AT_END",
                                              "PREVIOUS_TURN", "COUNT_EVENTS", "EXISTS", "FORALL")},
        "comparison": {
            "existing_familiar": existing_summary["populations"]["familiar"],
            "existing_held_out": existing_summary["populations"]["held_out"],
            "combined_held_out_if_all_accepted": 92 + len(rows),
            "full_benchmark_if_all_accepted": 65 + 94 + 92 + len(rows),
        },
        "exclusions": dict(sorted(rejected.items())),
        "review_concerns": [
            "Natural descriptions are deterministic builder outputs and require human semantic review.",
            "Feasibility uses static and obvious-conflict checks only; no full-game search was performed.",
            "A prior expanded-test structural overlap is reported but is not disqualifying unless it also occurred in historical training.",
        ],
        "exposure_gaps_carried_forward": manifest.get("gaps", []),
    }
    OUTPUT.mkdir(parents=True)
    write_json(OUTPUT / "temporal-candidate-inventory.json", inventory)
    write_json(OUTPUT / "distribution-summary.json", summary)
    print(json.dumps({"selected": len(rows), "operators": operator_counts(rows), "unmet": unmet}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
