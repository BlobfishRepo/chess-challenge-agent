"""Export a validated expanded deterministic batch for review."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

from chess_app.nlp.deterministic import validate_batch
from chess_app.nlp.expanded_profiles import VERSION, grammar_identity, grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    raw = args.batch.read_bytes()
    batch = json.loads(raw)
    validate_batch(batch)
    report = batch["report"]
    if report["generator_version"] != VERSION:
        raise ValueError("Expected an expanded deterministic batch")
    rows = batch["examples"]
    roots = [row for row in rows if row["new_semantic_target"]]
    identities = {grammar_identity(row["grammar"]) for row in roots}
    if len(identities) != len(roots) or any(not row["holdout_clear"] for row in rows):
        raise ValueError("Duplicate target or holdout overlap in accepted candidates")
    membership = Counter(row["contrast_family_id"] for row in roots if "contrast_family_id" in row)
    expected = {family["family_id"]: len(family["members"]) for family in batch["contrast_families"]}
    if membership != expected:
        raise ValueError("Contrast membership mismatch")
    gross_capacity = Counter()
    for dimension, _, _, varying in grid():
        size = 1
        for values in varying.values():
            size *= len(values)
        gross_capacity[dimension] += size
    summary = {**report, "batch_sha256": sha256(raw).hexdigest(),
               "unique_targets": len(roots), "targets_by_tier": dict(Counter(
                   row["complexity"]["tier"] for row in roots)),
               "grid_capacity_before_filtering": dict(gross_capacity),
               "contrast_wordings": sum("contrast_family_id" in row for row in rows),
               "largest_family_component_targets": max(membership.values(), default=0),
               "contrast_families": batch["contrast_families"]}
    paths = [args.directory / name for name in
             ("preview-candidates.jsonl", "preview-rejections.jsonl", "summary.json")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Use a directory without existing preview exports")
    args.directory.mkdir(parents=True, exist_ok=True)
    for path, records in zip(paths[:2], (rows, batch["rejected"])):
        with path.open("x", encoding="utf-8", newline="\n") as output:
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    with paths[2].open("x", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
