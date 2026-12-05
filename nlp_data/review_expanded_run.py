"""Validate a completed expanded batch and prepare read-only review artifacts."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

from tokenizers import Tokenizer

from chess_app.grammar import Challenge, FunctionCall, Literal, Rule, Symbol, parse_challenge
from chess_app.nlp.composition import holdout_key_builder, registry_holdout_rows, resolve_nlp_dataset
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.deterministic import export_paraphrases, registry_rows, validate_batch
from chess_app.nlp.deterministic_profiles import grammar_identity, measure, normalized_wording
from chess_app.nlp.expanded_profiles import complexity
from chess_app.nlp.training import add_grammar_tokens
from chess_app.registry.storage import load_registry
from chess_app.registry.synthetic import ingest_synthetic_rows


def write(path, value):
    with path.open("x", encoding="utf-8") as file:
        json.dump(value, file, ensure_ascii=False, indent=2, sort_keys=True)
        file.write("\n")


def nodes(node):
    yield node
    for child in node.rules if isinstance(node, Challenge) else getattr(node, "args", ()):
        yield from nodes(child)


def coverage(rows):
    counters = defaultdict(Counter)
    for row in rows:
        ast = parse_challenge(row["grammar"])
        tree = list(nodes(ast))
        functions = {node.name for node in tree if isinstance(node, FunctionCall)}
        symbols = {node.name for node in tree if isinstance(node, Symbol)}
        counters["scope"]["+".join(sorted(symbols & {"SELF", "OPP"})) or "unscoped"] += 1
        counters["challenge_kind"]["compound" if len(ast.rules) > 1 else "single"] += 1
        counters["functions"].update(functions)
        counters["top_rules"].update(rule.kind for rule in ast.rules)
        counters["constants"].update({str(node.value) for node in tree if isinstance(node, Literal)})
        for label, required in {
            "actor + mover": {"ACTOR", "TYPE", "MAN"},
            "actor + captured": {"ACTOR", "CAPTURED_TYPE"},
            "mover + captured": {"TYPE", "MAN", "CAPTURED_TYPE"},
            "actor + AND/OR": {"ACTOR"},
            "origin + destination": {"FROM", "TO"},
            "quantified attack": {"MANS", "ATTACKED"},
            "count + comparison": {"COUNT_EVENTS"},
        }.items():
            if required <= functions and (label != "actor + AND/OR" or functions & {"AND", "OR"}):
                counters["combinations"][label] += 1
        counters["tier"][str(row.get("complexity", {}).get("tier", "unassigned"))] += 1
    return dict(counters)


def unique(rows):
    return list({grammar_identity(row["grammar"]): row for row in rows}.values())


def review_sample(roots, families):
    by_id = {row["example_id"]: row for row in roots}
    selected = {}
    seen = set()
    for family in families:
        if family["dimension"] not in seen:
            seen.add(family["dimension"])
            selected.update((eid, by_id[eid]) for eid in family["members"])
    for tier, minimum in ((1, 15), (2, 15), (3, 10), (4, 5)):
        options = [row for row in roots if row["complexity"]["tier"] == tier]
        options.sort(key=lambda row: row["family"] in {r["family"] for r in selected.values()})
        for row in options:
            if sum(r["complexity"]["tier"] == tier for r in selected.values()) >= minimum:
                break
            selected[row["example_id"]] = row
    # Include one example of every inherited profile as well.
    for row in roots:
        if row["family"] not in {r["family"] for r in selected.values()}:
            selected[row["example_id"]] = row
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--inventory", required=True, type=Path)
    args = parser.parse_args()
    directory = args.directory
    registry = Path("data/registry")
    before = {path: sha256(path.read_bytes()).digest() for path in registry.glob("*.jsonl")}
    proposal = (directory / "proposal-batch.json").read_bytes()
    replay = (directory / "replay-batch.json").read_bytes()
    if proposal != replay:
        raise ValueError("Independent replay differs")
    batch = json.loads(proposal)
    validate_batch(batch)
    rows, families = batch["examples"], batch["contrast_families"]
    roots = [row for row in rows if row["new_semantic_target"]]
    by_id = {row["example_id"]: row for row in roots}
    member_family = {eid: family["family_id"] for family in families for eid in family["members"]}
    assert len(member_family) == sum(len(family["members"]) for family in families)
    for family in families:
        size = len(family["members"])
        assert len(family["behavior"]) == size * (size - 1) // 2
        assert all(entry["distinguishing_trace"] is not None for entry in family["behavior"])
    assert len(unique(roots)) == len(roots)
    assert len({normalized_wording(row["text"]) for row in rows}) == len(rows)
    snapshot = load_registry(registry)
    key_for = holdout_key_builder(snapshot)
    protected = set().union(*(key_for(row) for _, split in registry_holdout_rows(snapshot) for row in split))
    native = Tokenizer.from_file(str(args.tokenizer))
    aware = Tokenizer.from_file(str(args.tokenizer))
    add_grammar_tokens(aware)
    all_checked = []
    for row in rows:
        eid = row.get("parent_example_id") or row["example_id"]
        assert row["grammar"] == by_id[eid]["grammar"]
        assert row.get("contrast_family_id") == member_family.get(eid)
        target = TranslationResult("translated", (row["grammar"],)).to_dict()
        assert not key_for(dict(row, group_id=eid, target=target)) & protected
        limits = measure(row["grammar"], native, aware)
        assert all(row[key] == value for key, value in limits.items())
        assert max(limits["native_tokens"], limits["grammar_aware_tokens"]) <= 384
        assert row["registry_eligible"] == (limits["serialized_bytes"] <= 512)
        assert row["complexity"] == complexity(parse_challenge(row["grammar"]), row["complexity"]["tier"])
        assert row["run_id"] == batch["report"]["run_id"] and row["seed"] == batch["report"]["seed"]
        all_checked.append(row)
    eligible = [row for row in all_checked if row["registry_eligible"]]
    converted = registry_rows(dict(batch, examples=eligible))
    result, ingestion = ingest_synthetic_rows(snapshot, converted, run_id=batch["report"]["run_id"])
    assert ingestion["integrity"]["valid"] and ingestion["created_count"] == len(eligible)
    assert ingestion["reused_count"] == 0
    created_ids = set(ingestion["created_example_ids"])
    actual = [row["synthetic_generation"]["proposal"] for row in result.examples if row["example_id"] in created_ids]
    assert {row["example_id"]: row for row in actual} == {row["example_id"]: row for row in eligible}
    assert all(getattr(result, field)[:len(getattr(snapshot, field))] == getattr(snapshot, field)
               for field in ("annotations", "examples", "datasets"))
    assert before == {path: sha256(path.read_bytes()).digest() for path in registry.glob("*.jsonl")}

    _, generic = resolve_nlp_dataset(snapshot, "DS000009")
    existing = [dict(row, grammar=row["target"]["rules"][0]) for row in generic["train"]]
    assert len(unique([*existing, *roots])) == len(unique(existing)) + len(roots)
    distributions = {label: {"wordings": len(pop), "unique_targets": len(unique(pop)),
                             "example_coverage": coverage(pop), "target_coverage": coverage(unique(pop))}
                     for label, pop in (("generic_core_training", existing), ("expanded", rows),
                                        ("combined", existing + rows))}
    multiplicity = Counter(grammar_identity(row["grammar"]) for row in rows)
    priority = {"actor", "piece_role", "capture_pair", "polarity", "logic", "comparison", "board", "deadline"}
    targeted = [row for row in roots if multiplicity[grammar_identity(row["grammar"])] == 1
                or ("contrast_family_id" in row and row["family"] in priority)]
    export = export_paraphrases(dict(batch, examples=targeted), 2)
    sample = review_sample(roots, families)
    summary = {**batch["report"], "proposal_sha256": sha256(proposal).hexdigest(),
               "tokenizer_sha256": sha256(args.tokenizer.read_bytes()).hexdigest(),
               "inventory_sha256": sha256(args.inventory.read_bytes()).hexdigest(),
               "registry_inputs": {str(path): digest.hex() for path, digest in before.items()},
               "unique_targets": len(roots), "additional_wordings": len(rows) - len(roots),
               "existing_target_wordings": 0, "paraphrase_export_targets": len(targeted),
               "contrast_dimensions": dict(Counter(family["dimension"] for family in families)),
               "family_size_distribution": dict(Counter(len(family["members"]) for family in families)),
               "wordings_per_target": dict(Counter(multiplicity.values())),
               "review_target_ids": list(sample), "coverage": distributions}
    write(directory / "summary.json", summary)
    write(directory / "contrastive-families.json", families)
    write(directory / "paraphrase-export.json", export)
    write(directory / "ingestion-preview.json", {"mode": "dry_run", "provenance_verified": True, **ingestion})
    for name, records in (("accepted-candidates", rows), ("rejected-candidates", batch["rejected"])):
        with (directory / f"{name}.jsonl").open("x", encoding="utf-8") as file:
            for row in records:
                file.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    for eid, root in sample.items():
        print(eid, root["family"], root["complexity"]["tier"], root["grammar"])
        for row in rows:
            if eid in (row["example_id"], row.get("parent_example_id")):
                print(" ", row["text"])


if __name__ == "__main__":
    main()
