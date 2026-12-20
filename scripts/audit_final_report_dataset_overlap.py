"""Read-only canonical-target and wording overlap audit for report Section 3.1."""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path

from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.nlp.io import write_json
from chess_app.registry.storage import load_registry


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/nlp/final-report-dataset-overlap-audit-v1"
DATASETS = tuple(f"DS{i:06}" for i in range(8, 19))
REPORT_DATASETS = ("DS000008", "DS000009", "DS000010", "DS000011", "DS000014",
                   "DS000015", "DS000016", "DS000017", "DS000018")


def main() -> int:
    snapshot = load_registry(ROOT / "data/registry")
    datasets = {row["dataset_id"]: row for row in snapshot.datasets}
    examples = {row["example_id"]: row for row in snapshot.examples}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    memberships: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for dataset_id in DATASETS:
        dataset = datasets[dataset_id]
        for member in dataset.get("examples", []):
            example = examples[member["example_id"]]
            annotation = annotations[example["annotation_id"]]
            variant = variants[example["text_variant_id"]]
            grammar = annotation.get("grammar")
            if not grammar:
                raise ValueError(f"Missing translated grammar for {dataset_id}/{example['example_id']}")
            target = repr(grammar_identity(grammar))
            partition = ("evaluation" if dataset.get("collection_kind") == "evaluation_collection"
                         else member.get("split") or "unassigned")
            memberships[(dataset_id, partition)].append({
                "example_id": example["example_id"], "challenge_id": example.get("challenge_id"),
                "grammar": grammar, "target": target, "text": variant["text"],
                "wording": normalized_wording(variant["text"]),
            })

    partition_statistics = []
    dataset_statistics = []
    for dataset_id in DATASETS:
        dataset_rows = []
        for (candidate_id, partition), rows in sorted(memberships.items()):
            if candidate_id != dataset_id:
                continue
            dataset_rows.extend(rows)
            targets = {row["target"] for row in rows}
            wordings = {row["wording"] for row in rows}
            partition_statistics.append({
                "dataset_id": dataset_id, "name": datasets[dataset_id].get("name"),
                "partition": partition, "nl_examples": len(rows),
                "distinct_canonical_targets": len(targets), "distinct_normalized_wordings": len(wordings),
                "intentional_within_partition_reuse": len(rows) - len(targets),
            })
        dataset_statistics.append({
            "dataset_id": dataset_id, "name": datasets[dataset_id].get("name"),
            "nl_examples": len(dataset_rows),
            "distinct_canonical_targets": len({row["target"] for row in dataset_rows}),
            "distinct_normalized_wordings": len({row["wording"] for row in dataset_rows}),
            "report_addition": dataset_id not in {"DS000012", "DS000013"},
            "subset_note": ("Projection of DS000011 validation; not an independent addition"
                            if dataset_id in {"DS000012", "DS000013"} else None),
        })

    target_sets = {key: {row["target"] for row in rows} for key, rows in memberships.items()}
    wording_sets = {key: {row["wording"] for row in rows} for key, rows in memberships.items()}
    target_overlaps = []
    keys = sorted(target_sets)
    for index, left in enumerate(keys):
        for right in keys[index + 1:]:
            shared = target_sets[left] & target_sets[right]
            if shared:
                target_overlaps.append({"left_dataset_id": left[0], "left_partition": left[1],
                    "right_dataset_id": right[0], "right_partition": right[1],
                    "shared_canonical_targets": len(shared)})

    # NLP report roles: Core train+validation is a 60-item semantic validation population;
    # its registry test ten are retired historical examples.
    role_parts = {
        "training": [("DS000009", "train"), ("DS000010", "train"),
                     ("DS000011", "train"), ("DS000014", "train")],
        "validation": [("DS000008", "train"), ("DS000008", "validation"),
                       ("DS000009", "validation"), ("DS000010", "validation"),
                       ("DS000011", "validation")],
        "final_test": [(dataset_id, "evaluation") for dataset_id in
                       ("DS000015", "DS000016", "DS000017", "DS000018")],
        "retired_historical_test": [("DS000008", "test")],
    }
    role_targets = {role: set().union(*(target_sets[key] for key in parts))
                    for role, parts in role_parts.items()}
    role_wordings = {role: set().union(*(wording_sets[key] for key in parts))
                     for role, parts in role_parts.items()}
    cross_role = []
    roles = list(role_parts)
    for index, left in enumerate(roles):
        for right in roles[index + 1:]:
            cross_role.append({"left_role": left, "right_role": right,
                "shared_canonical_targets": len(role_targets[left] & role_targets[right]),
                "shared_normalized_wordings": len(role_wordings[left] & role_wordings[right])})

    ds14_targets = target_sets[("DS000014", "train")]
    earlier_training = (("DS000009", "train"), ("DS000010", "train"), ("DS000011", "train"))
    reused = ds14_targets & set().union(*(target_sets[key] for key in earlier_training))
    target_representatives = {}
    for rows in memberships.values():
        for row in rows:
            target_representatives.setdefault(row["target"], row["grammar"])
    ds14_reuse = []
    for target in sorted(reused):
        locations = [{"dataset_id": dataset_id, "partition": partition}
                     for dataset_id, partition in earlier_training
                     if target in target_sets[(dataset_id, partition)]]
        ds14_reuse.append({"canonical_target": target,
                           "representative_grammar": target_representatives[target],
                           "earlier_training_locations": locations})

    report_target_sets = {}
    for dataset_id in REPORT_DATASETS:
        if dataset_id == "DS000008":
            report_target_sets[dataset_id] = (target_sets[(dataset_id, "train")] |
                                              target_sets[(dataset_id, "validation")])
        else:
            report_target_sets[dataset_id] = set().union(
                *(values for (candidate_id, _), values in target_sets.items() if candidate_id == dataset_id))
    summed_memberships = sum(map(len, report_target_sets.values()))
    globally_unique = len(set().union(*report_target_sets.values()))
    reported_totals = {
        "grammar_target_memberships": summed_memberships,
        "globally_unique_grammar_targets": globally_unique,
        "duplicate_memberships_due_to_cross_dataset_overlap": summed_memberships - globally_unique,
        "training_examples": sum(len(memberships[key]) for key in role_parts["training"]),
        "validation_examples": sum(len(memberships[key]) for key in role_parts["validation"]),
        "final_test_examples": sum(len(memberships[key]) for key in role_parts["final_test"]),
        "retired_historical_test_examples": sum(len(memberships[key]) for key in role_parts["retired_historical_test"]),
        "claims": {"grammar_target_memberships": 2935, "training_examples": 6324,
                   "validation_examples": 1018, "final_test_examples": 287},
    }
    reported_totals["claims_confirmed"] = {
        key: reported_totals[key] == value for key, value in reported_totals["claims"].items()}
    audit = {
        "schema": "final-report-dataset-overlap-audit-v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": {"datasets": list(DATASETS), "report_datasets": list(REPORT_DATASETS),
                  "canonical_identity": "grammar_identity; parameter-abstract structure is not overlap",
                  "core_policy": "DS000008 train+validation reclassified as 60-example NLP semantic validation; registry test ten retired",
                  "projection_policy": "DS000012 and DS000013 reported as subsets of DS000011 validation"},
        "dataset_statistics": dataset_statistics,
        "partition_statistics": partition_statistics,
        "exact_target_overlaps": target_overlaps,
        "ds000014_reused_targets": {"count": len(ds14_reuse), "targets": ds14_reuse},
        "nlp_role_partitions": {role: [{"dataset_id": key[0], "partition": key[1]} for key in parts]
                                for role, parts in role_parts.items()},
        "cross_role_overlap": cross_role,
        "reported_totals": reported_totals,
    }
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json(OUTPUT / "dataset-overlap-audit.json", audit)
    print(json.dumps({"summed_memberships": summed_memberships, "globally_unique": globally_unique,
                      "ds14_reused": len(ds14_reuse), "totals": reported_totals,
                      "nonzero_cross_role": [row for row in cross_role if row["shared_canonical_targets"] or row["shared_normalized_wordings"]]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
