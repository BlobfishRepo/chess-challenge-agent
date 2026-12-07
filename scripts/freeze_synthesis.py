"""Audit the final-v2 population and freeze its realization artifacts in place."""

import argparse
from collections import Counter
from dataclasses import asdict
from pathlib import Path

import chess

from chess_app.grammar import EvaluationContext, compile_reward_machines, evaluate_expression, parse_challenge, validate_challenge
from chess_app.nlp.composition import compose_registry_datasets, holdout_key_builder, registry_holdout_rows
from chess_app.nlp.compositional import patterns, preview_id, structure
from chess_app.nlp.compositional_contrasts import outcome
from chess_app.nlp.compositional_quality import quality_flags, render
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.nlp.io import read_json
from chess_app.nlp.semantic_compatibility import semantic_compatibility
from chess_app.nlp.target_realization import batch_targets
from chess_app.registry.storage import load_registry
from scripts.contrastive_synthesis import VERSION, assign_components, audit
from scripts.refine_compositional import export_targets


REMOVE = {
    "CP-35fd4ff3fd25f1d2": ("FORBID", "SELF", "forbids the only successful SELF victory"),
    "CP-50bd2165d3a48870": ("ACHIEVE", "SELF", "duplicates the SELF victory condition"),
    "CP-2c78080c25f21761": ("FORBID", "OPP", "opponent checkmate already prevents SELF victory"),
}


def trace_from(events, histories=None):
    def event(raw, history=()):
        return EvaluationContext(chess.Board(raw["fen"]), chess.Move.from_uci(raw["move"]),
                                 raw["self"] == "white", turn_index=raw["ply"],
                                 player_turn_index=raw["player_turn"], history=history)

    if histories is None:
        histories = [[] for _ in events]
    return tuple(event(raw, tuple(map(event, history))) for raw, history in zip(events, histories, strict=True))


def check_fixture(ast, fixture):
    trace = trace_from(fixture["events"], fixture.get("history"))
    monitor = compile_reward_machines(ast)
    for event in trace:
        monitor.transition(event)
    if fixture.get("finalized", "expected_failure" not in fixture):
        monitor.finalize(trace[-1].self_color, trace[-1])
    rule = fixture.get("rule")
    if isinstance(rule, int):
        failure = monitor.progress[rule - 1].failed
    else:
        failure = bool(monitor.failed_rules)
    return failure == fixture.get("expected_failure", False)


def freeze(path, apply=False):
    old = read_json(path / "selected-targets.json")
    inventory = read_json(path / "candidate-inventory.json")
    families = read_json(path / "contrast-families.json")
    prior_audit = read_json(path / "audit.json")
    previous_freeze = path / "freeze-audit.json"
    by_id = {row["id"]: row for row in old}
    asts = {}
    potential = {}
    fixture_issues = {}
    descriptions = set()
    normalized = set()
    removed = read_json(previous_freeze)["removed"] if previous_freeze.exists() else []
    for row in old:
        key, grammar = row["id"], row["grammar"]
        ast = validate_challenge(parse_challenge(grammar))
        compile_reward_machines(ast)
        asts[key] = ast
        identity = grammar_identity(grammar)
        description = normalized_wording(row["controlled_description"])
        assert identity not in normalized and description not in descriptions
        normalized.add(identity)
        descriptions.add(description)
        assert preview_id(grammar) == key and repr(structure(ast)) == row["abstract_structure"]
        assert render(ast) == row["controlled_description"]
        assert asdict(ast) == row["semantic_tree"] or json_equivalent(asdict(ast), row["semantic_tree"])
        compatibility = semantic_compatibility(ast)
        flags = quality_flags(ast) + [item["code"] for item in compatibility["findings"]]
        if "CHECKMATE" in grammar and "FORBID(AND(EQ(ACTOR(T),OPP)" in grammar and key not in REMOVE:
            flags.append("qualified_opponent_mate_restriction_already_implied_by_victory")
        if flags:
            potential[key] = flags
        if key in REMOVE:
            kind, side, reason = REMOVE[key]
            assert grammar == f"CHALLENGE({kind}(AND(EQ(ACTOR(T),{side}),CHECKMATE(T))))"
            assert not row.get("contrast_memberships")
            removed.append({"id": key, "grammar": grammar, "reason": reason})
            continue
        failures = []
        for fixture in row["fixtures"]:
            if not check_fixture(ast, fixture):
                failures.append(fixture["case"])
        if failures:
            fixture_issues[key] = failures

    rows = [row for row in old if row["id"] not in REMOVE]
    revised_families = []
    for family in families:
        members = family["members"]
        assert len({by_id[key]["provisional_split"] for key in members}) == 1
        assert len({by_id[key]["contrast_family"] for key in members}) == 1
        assert all(key not in REMOVE and {"id": family["id"], "factor": family["factor"]}
                   in by_id[key]["contrast_memberships"] for key in members)
        evidence = family["evidence"]
        if isinstance(evidence, dict):
            trace = trace_from([evidence])
            results = [outcome(asts[key], trace) for key in members]
            assert len(set(results)) == len(members), family["id"]
            evidence = [{"events": [evidence], "history": [[]], "completed": results,
                         "scope": "locally legal move with constructed SELF-win finalization"}]
        else:
            for witness in evidence:
                trace = trace_from(witness["events"], witness["history"])
                results = [outcome(asts[key], trace) for key in members]
                assert results == witness["completed"] and len(set(results)) == len(members), family["id"]
        revised_families.append({**family, "evidence": evidence})
    components = {key: {} for key in by_id}
    assign_components(components, families)
    assert all(row.get("contrast_family") == components[key].get("contrast_family")
               for key, row in by_id.items())
    count_pair = ["CP-460e0d1e5cdd8800", "CP-b50c3d1267c13043"]
    count_family = next(f for f in revised_families if f["members"] == count_pair)
    counted = asts[count_pair[0]].rules[0].expression.args[0]
    witness = count_family["evidence"][0]
    final_event = trace_from(witness["events"], witness["history"])[-1]
    count_record = {"members": count_pair,
                    "thresholds": [asts[key].rules[0].expression.args[1].value for key in count_pair],
                    "observed_count": evaluate_expression(counted, final_event),
                    "completed": witness["completed"]}

    registry = Path("data/registry")
    snapshot = load_registry(registry)
    manifest, data = compose_registry_datasets(registry, ["DS000009", "DS000010"],
                                             ["DS000009", "DS000010", "core-nlp"], snapshot=snapshot)
    assert manifest["combined_train_sha256"] == prior_audit["training_sha256"]
    training = [parse_challenge(row["target"]["rules"][0]) for row in data["train"]]
    known_shapes = {structure(ast) for ast in training}
    known_patterns = set().union(*(patterns(ast) for ast in training))
    keys_for = holdout_key_builder(snapshot)
    protected = set()
    for _, group in registry_holdout_rows(snapshot, ("DS000009:validation", "DS000010:validation")):
        for item in group:
            protected.update(keys_for(item))
            protected.add("wording:" + normalized_wording(item["text"]))
    split = {label: [] for label in prior_audit["split"]}
    combined = known_shapes | {structure(asts[row["id"]]) for row in rows if row["provisional_split"] == "train"}
    for row in rows:
        key, label = row["id"], row["provisional_split"]
        split[label].append(key)
        if label != "train":
            assert (structure(asts[key]) in combined) == (label == "familiar_validation")
        target = TranslationResult("translated", (row["grammar"],)).to_dict()
        for wording in (row["controlled_description"], row.get("natural_deterministic")):
            if wording:
                assert not (keys_for({"group_id": key, "text": wording, "target": target}) |
                            {"wording:" + normalized_wording(wording)}) & protected
    assert all(set(ids) == set(prior_audit["split"][label]) - REMOVE.keys() for label, ids in split.items())

    exported = export_targets(rows)
    exported["generator_version"] = VERSION
    batches = batch_targets(exported)
    assert all(text_hash(row["grammar"]) == row["grammar_sha256"] and row["training_eligible"] is False
               and row["requested_natural_wordings"] == 3 for row in exported["targets"])
    batch_ids = {row["target_id"]: batch["batch_id"] for batch in batches for row in batch["targets"]}
    assert set(batch_ids) == {row["id"] for row in rows}
    assert all(len({batch_ids[key] for key in family["members"]}) == 1 for family in families)
    review = []
    for row in read_json(path / "review-sample.json"):
        if row["id"] not in REMOVE:
            review.append({**row, "contrast_evidence": {f["id"]: f["evidence"] for f in revised_families
                                                         if row["id"] in f["members"]}})
    remaining_inventory = [row for row in inventory if row["id"] not in REMOVE]
    prior_audit.update(selection=audit(rows, known_shapes, known_patterns),
                       inventory=audit(remaining_inventory, known_shapes, known_patterns),
                       split=split, batch_sizes=[len(batch["targets"]) for batch in batches])
    for key in ("retained", "new"):
        prior_audit[key] = [item for item in prior_audit[key] if item not in REMOVE]
    for item in removed:
        prior_audit["rejections"][item["id"]] = item["reason"]
    report = {"removed": removed, "review_flags": potential, "fixture_outcome_mismatches": fixture_issues,
              "replayed_member_fixtures": sum(len(row["fixtures"]) for row in rows),
              "replayed_contrast_families": len(families), "split_counts": {k: len(v) for k, v in split.items()},
              "protected_key_count": len(protected), "population": len(rows),
              "structures": prior_audit["selection"]["structures"], "counting_comparison": count_record}
    print(report)
    if not apply:
        return report
    if fixture_issues:
        raise ValueError("Review mismatched fixtures before freezing")
    updates = {"selected-targets.json": rows, "candidate-inventory.json": remaining_inventory,
               "contrast-families.json": revised_families, "review-sample.json": review,
               "target-realization-export.json": exported, "audit.json": prior_audit, "freeze-audit.json": report,
               "batch-manifest.json": [{"batch_id": b["batch_id"], "target_count": len(b["targets"])} for b in batches]}
    updates.update({f"batches/batch-{b['batch_index']:03d}.json": b for b in batches})
    assert set((path / "batches").glob("*.json")) == {path / key for key in updates if key.startswith("batches/")}
    for key, value in updates.items():
        replace_json(path / key, value)
    assert batch_targets(read_json(path / "target-realization-export.json")) == [
        read_json(path / key) for key in sorted(updates) if key.startswith("batches/")]
    return report


def json_equivalent(left, right):
    import json
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def replace_json(path, value):
    from chess_app.nlp.io import write_json
    temporary = path.with_suffix(".freeze-tmp")
    write_json(temporary, value)
    temporary.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--path", type=Path, default=Path("artifacts/synthesis/compositional/final-v2"))
    args = parser.parse_args()
    freeze(args.path, args.apply)
