"""Extend a frozen compositional synthesis baseline and export review targets."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
import random

from chess_app.grammar import FunctionCall, Rule, challenge_text, compile_reward_machines, parse_challenge, validate_challenge
from chess_app.nlp.composition import compose_registry_datasets, holdout_key_builder, registry_holdout_rows
from chess_app.nlp.compositional import patterns, preview_id, structure
from chess_app.nlp.compositional_builders import generate
from chess_app.nlp.compositional_contrasts import distinguishing_evidence, specifications
from chess_app.nlp.compositional_quality import quality_flags, render
from chess_app.nlp.contracts import TranslationResult, model_target
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.semantic_compatibility import semantic_compatibility
from chess_app.nlp.synthetic import _depth, _walk
from chess_app.nlp.target_realization import batch_targets
from chess_app.registry.storage import load_registry
from scripts.preview_compositional import split_preview
from scripts.refine_compositional import cases, coverage, export_targets, prompt_text, verify


ROOT = Path("artifacts/synthesis/compositional")
VERSION = "contrastive-synthesis-v2"


def assign_components(rows, families):
    parent = {key: key for key in rows}

    def root(key):
        while parent[key] != key:
            key = parent[key]
        return key

    for family in families:
        keys = sorted(family["members"])
        for key in keys:
            rows[key].setdefault("contrast_memberships", []).append(
                {"id": family["id"], "factor": family["factor"]})
            parent[root(key)] = root(keys[0])
    for key, row in rows.items():
        if row.get("contrast_memberships"):
            row["contrast_family"] = "component-" + root(key)


def audit(rows, known_shapes, known_patterns):
    result = coverage([row["grammar"] for row in rows], known_shapes, known_patterns)
    frequency = result["inventory"]["structures"]
    result.update(top_ten=sum(sorted(frequency.values(), reverse=True)[:10]),
                  maximum=max(frequency.values(), default=0),
                  singletons=sum(count == 1 for count in frequency.values()),
                  families=Counter(row["family"] for row in rows),
                  categories=Counter(row["category"] for row in rows),
                  quality_flags=Counter(flag for row in rows for flag in row.get("semantic_notes", [])),
                  agent_over_512=sum(len(row["grammar"]) > 512 for row in rows))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=ROOT / "final-v1")
    parser.add_argument("--output", type=Path, default=ROOT / "final-v2")
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--target-count", type=int, default=1750)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output directory")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    registry = Path("data/registry")
    snapshot = load_registry(registry)
    manifest, datasets = compose_registry_datasets(registry, ["DS000009", "DS000010"],
                                                  ["DS000009", "DS000010", "core-nlp"], snapshot=snapshot)
    training = [row["target"]["rules"][0] for row in datasets["train"]]
    known = [parse_challenge(grammar) for grammar in set(training)]
    known_shapes = {structure(ast) for ast in known}
    known_patterns = set().union(*(patterns(ast) for ast in known))
    train_ids = {grammar_identity(grammar) for grammar in training}
    keys_for = holdout_key_builder(snapshot)
    protected = set()
    for _, group in registry_holdout_rows(snapshot, ("DS000009:validation", "DS000010:validation")):
        for row in group:
            protected.update(keys_for(row))
            protected.add("wording:" + normalized_wording(row["text"]))

    old_selected = {row["id"]: row for row in read_json(args.baseline / "selected-targets.json")}
    previous = read_json(args.baseline / "candidate-inventory.json")
    rows, rejected, identities, descriptions = {}, {}, {}, {}
    families, counts = [], defaultdict(Counter)

    def prepare(ast, category, family, old=None):
        grammar = challenge_text(ast)
        key = preview_id(grammar)
        validate_challenge(ast)
        compile_reward_machines(ast)
        flags = quality_flags(ast)
        if set(flags) & {"fixed_bound_piece_type", "unused_binder", "duplicate_rule", "duplicate_predicate"}:
            raise ValueError(",".join(flags))
        compat = semantic_compatibility(ast)
        if compat["status"] == "rejected":
            raise ValueError(compat["findings"][0]["code"])
        identity = grammar_identity(grammar)
        if identity in train_ids or identities.get(identity, key) != key:
            raise ValueError("normalized_duplicate")
        controlled = render(ast)
        if descriptions.get(normalized_wording(controlled), key) != key:
            raise ValueError("controlled_description_collision")
        target = TranslationResult("translated", (grammar,))
        natural = old.get("natural_deterministic") if old else None
        wordings = [text for text in (controlled, natural) if text]
        if any((keys_for({"group_id": key, "text": word, "target": target.to_dict()}) |
                {"wording:" + normalized_wording(word)}) & protected for word in wordings):
            raise ValueError("protected_holdout")
        p = max(len(tokenizer.encode(prompt_text(tokenizer, word), add_special_tokens=False)) for word in wordings)
        c = len(tokenizer.encode(model_target(target), add_special_tokens=False)) + 1
        if p + c > 512 or c > 384:
            raise ValueError("token_budget")
        return {"id": key, "grammar": grammar, "category": category, "family": family,
                "controlled_description": controlled, "natural_deterministic": natural,
                "semantic_tree": asdict(ast), "abstract_structure": repr(structure(ast)),
                "operators": sorted({n.kind if isinstance(n, Rule) else n.name
                                     for n in _walk(ast) if isinstance(n, (Rule, FunctionCall))}),
                "complexity": {"depth": _depth(ast), "nodes": sum(1 for _ in _walk(ast)), "rules": len(ast.rules)},
                "agent_bytes": len(grammar), "prompt_tokens": p, "completion_tokens": c,
                "semantic_notes": flags + [f["code"] for f in compat["findings"]],
                "verification_detail": {"complete_reachable_game": False},
                "fixtures": old.get("fixtures", []) if old else [],
                "provenance": {"version": VERSION, "baseline_target": key if old else None}}

    def add(row):
        rows[row["id"]] = row
        identities[grammar_identity(row["grammar"])] = row["id"]
        descriptions[normalized_wording(row["controlled_description"])] = row["id"]

    for source in previous:
        key = source["id"]
        try:
            add(prepare(parse_challenge(source["grammar"]), source["category"], source["family"],
                        old_selected.get(key)))
        except ValueError as error:
            rejected[key] = str(error)
    prior_pairs = defaultdict(list)
    for row in old_selected.values():
        if row.get("contrast_family"):
            prior_pairs[row["contrast_family"]].append(row)
    for key, pair in sorted(prior_pairs.items()):
        if len(pair) == 2 and all(row["id"] in rows for row in pair):
            families.append({"id": key, "factor": pair[0]["contrast_factor"],
                             "members": [row["id"] for row in pair],
                             "evidence": pair[0].get("contrast_witness"),
                             "source": "baseline"})

    for factor, asts in specifications():
        stats = counts[factor]
        stats["attempted"] += 1
        try:
            pair = [prepare(ast, "history" if factor.startswith("historical") or factor.startswith("temporal")
                            else "quantification" if factor in {"quantification", "ownership"} else "predicates",
                            "contrast_" + factor) for ast in asts]
            stats["validated"] += 1
            fixtures = [verify(ast) for ast in asts]
            evidence = distinguishing_evidence(asts, cases)
            if not evidence:
                raise ValueError("no_distinguishing_trace")
        except ValueError as error:
            stats["rejected:" + str(error)] += 1
            continue
        stats["distinguished"] += 1
        for row, proof in zip(pair, fixtures):
            existing = rows.get(row["id"], row)
            existing["fixtures"] = proof
            add(existing)
        keys = [row["id"] for row in pair]
        families.append({"id": f"{factor}-{keys[0]}-{keys[1]}", "factor": factor,
                         "members": keys, "evidence": evidence, "source": VERSION})

    rng = random.Random(20261207)
    recovery = Counter()
    for family in ("quantified_current_piece", "multiple_restrictions", "mixed_actor_restrictions",
                   "quantified_and_history", "quantified_final"):
        for _ in range(25):
            ast, _, _ = generate(rng, family)
            key = preview_id(challenge_text(ast))
            if key in rows:
                continue
            try:
                row = prepare(ast, "compound" if len(ast.rules) > 1 else "quantification", family)
                row["fixtures"] = verify(ast)
                add(row)
                recovery[family] += 1
            except ValueError as error:
                recovery[f"{family}: {error}"] += 1

    assign_components(rows, families)
    selected = [row for row in rows.values() if row["id"] in old_selected or
                row.get("contrast_memberships") or (row["fixtures"] and not row["provenance"]["baseline_target"])]
    shapes = Counter(row["abstract_structure"] for row in selected)
    seen_patterns = known_patterns | set().union(*(patterns(parse_challenge(row["grammar"])) for row in selected))
    pending = [(row, patterns(parse_challenge(row["grammar"]))) for row in rows.values() if row not in selected]
    while pending and len(selected) < args.target_count:
        best = max(pending, key=lambda item: (-shapes[item[0]["abstract_structure"]],
                                              len(item[1] - seen_patterns), item[0]["id"]))
        pending.remove(best)
        row, subtree = best
        try:
            row["fixtures"] = verify(parse_challenge(row["grammar"]))
        except ValueError as error:
            rejected[row["id"]] = "behavior: " + str(error)
            continue
        selected.append(row)
        shapes[row["abstract_structure"]] += 1
        seen_patterns.update(subtree)

    goal = round(len(selected) * .075)
    split = split_preview(selected, existing_shapes={repr(shape) for shape in known_shapes},
                          existing_operators={n.kind if isinstance(n, Rule) else n.name for ast in known
                                              for n in _walk(ast) if isinstance(n, (Rule, FunctionCall))},
                          familiar_goal=goal, compositional_goal=goal)
    assignment = {key: label for label, keys in split.items() for key in keys}
    for row in selected:
        row["provisional_split"] = assignment[row["id"]]
    train_shapes = {repr(shape) for shape in known_shapes} | {
        row["abstract_structure"] for row in selected if row["provisional_split"] == "train"}
    assert len(assignment) == len(selected)
    assert len({grammar_identity(row["grammar"]) for row in selected}) == len(selected)
    for row in selected:
        assert row["fixtures"]
        if row["provisional_split"] != "train":
            assert (row["abstract_structure"] in train_shapes) == (row["provisional_split"] == "familiar_validation")
    for family in families:
        assert len({assignment[key] for key in family["members"]}) == 1

    export = export_targets(selected)
    export["generator_version"] = VERSION
    batches = batch_targets(export)
    review = {}
    for factor in sorted({family["factor"] for family in families}):
        family = next(f for f in families if f["factor"] == factor)
        for key in family["members"]:
            review[key] = "Representative " + factor + " contrast"
    represented = {rows[key]["family"] for key in review}
    for row in selected:
        if row["family"] not in represented:
            review[row["id"]] = "Generation family coverage"
            represented.add(row["family"])
    for row in sorted(selected, key=lambda item: (-item["complexity"]["depth"], item["id"])):
        review.setdefault(row["id"], "Complex predicate or compound review")
        if len(review) >= 90:
            break
    eligible = [row for key, row in rows.items() if key not in rejected]
    metrics = {"version": VERSION, "training_sha256": manifest["combined_train_sha256"],
               "training": coverage(training), "previous_inventory": audit(previous, known_shapes, known_patterns),
               "previous_selection": audit(list(old_selected.values()), known_shapes, known_patterns),
               "inventory": audit(eligible, known_shapes, known_patterns),
               "selection": audit(selected, known_shapes, known_patterns), "contrast_stages": counts,
               "family_counts": Counter(f["factor"] for f in families),
               "contrast_unique_targets": {factor: len({key for f in families if f["factor"] == factor
                                                         for key in f["members"]}) for factor in
                                           sorted({f["factor"] for f in families})},
               "component_sizes": Counter(Counter(row["contrast_family"] for row in selected
                                                   if row.get("contrast_family")).values()),
               "batch_sizes": [len(batch["targets"]) for batch in batches], "recovery": recovery,
               "rejections": rejected, "split": split,
               "retained": sorted(old_selected.keys() & assignment.keys()),
               "removed": sorted(old_selected.keys() - assignment.keys()),
               "new": sorted(assignment.keys() - old_selected.keys())}
    args.output.mkdir(parents=True)
    write_json(args.output / "configuration.json", {"seed": 20261207, "baseline": str(args.baseline),
                                                     "tokenizer": args.tokenizer, "target_count": args.target_count})
    write_json(args.output / "audit.json", metrics)
    write_json(args.output / "candidate-inventory.json", [
        {k: v for k, v in row.items() if k not in {"fixtures", "semantic_tree"}} for row in eligible])
    write_json(args.output / "selected-targets.json", selected)
    write_json(args.output / "contrast-families.json", families)
    write_json(args.output / "review-sample.json", [
        {**rows[key], "review_reason": reason,
         "contrast_evidence": {f["id"]: f["evidence"] for f in families if key in f["members"]}}
        for key, reason in review.items()])
    write_json(args.output / "target-realization-export.json", export)
    write_json(args.output / "batch-manifest.json", [
        {"batch_id": batch["batch_id"], "target_count": len(batch["targets"])} for batch in batches])
    (args.output / "batches").mkdir()
    for batch in batches:
        write_json(args.output / "batches" / f"batch-{batch['batch_index']:03d}.json", batch)
    print(len(eligible), len(selected), metrics["family_counts"], {k: len(v) for k, v in split.items()})


if __name__ == "__main__":
    main()
