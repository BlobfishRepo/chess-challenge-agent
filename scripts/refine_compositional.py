"""Measure refined candidate capacity and export a review-only target preview."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from itertools import permutations
from pathlib import Path

import chess

from chess_app.grammar import (Challenge, FunctionCall, Rule, Symbol, challenge_text,
                               compile_reward_machines, evaluate_expression, parse_challenge, validate_challenge)
from chess_app.nlp.causal import format_prompt
from chess_app.nlp.composition import compose_registry_datasets, holdout_key_builder, registry_holdout_rows
from chess_app.nlp.compositional import inventory, patterns, preview_id, select, structure
from chess_app.nlp.compositional_builders import CAPACITY_GOALS, FAMILIES, VERSION, sample_families
from chess_app.nlp.contracts import TranslationResult, model_target, text_hash
from chess_app.nlp.deterministic import registry_rows
from chess_app.nlp.deterministic_profiles import (behavioral_checks, event_details, event_witness,
    fixture_cases, grammar_identity, legal_events, normalized_wording, with_index)
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.semantic_compatibility import semantic_compatibility
from chess_app.nlp.synthetic import _depth, _walk
from chess_app.nlp.target_realization import batch_targets
from chess_app.registry.storage import load_registry
from chess_app.registry.synthetic import ingest_synthetic_rows
from scripts.preview_compositional import split_preview


def cases(rule):
    historical = [node for node in _walk(rule) if isinstance(node, FunctionCall)
                  and node.name in {"COUNT_EVENTS", "EVER_OCCURRED"}]
    prior_events = [node for node in _walk(rule) if isinstance(node, FunctionCall)
                    and node.name in {"CAPTURE", "CHECK", "CASTLE", "EN_PASSANT"} and
                    isinstance(node.args[0], FunctionCall) and node.args[0].name == "PREVIOUS_TURN"]
    if not historical and not prior_events:
        return fixture_cases(rule)
    expr = rule.expression
    if historical:
        hit = event_witness(historical[0].args[0], True)
        offset = 1 if hit.actor == chess.WHITE else 2
        histories = [tuple(with_index(hit, 2*i + offset) for i in range(count)) for count in range(6)]
    else:
        prior = prior_events[0]
        from chess_app.nlp.synthetic import _call
        histories = [()]
        for color in (chess.WHITE, chess.BLACK):
            try:
                hit = event_witness(_call(prior.name, Symbol("T")), True, color)
            except ValueError:
                continue
            histories.append((with_index(hit, 1 if color == chess.WHITE else 2),))
    probes = {}
    for history in histories:
        for event in legal_events():
            ply = history[-1].turn_index + 1 if history else 1
            if (ply % 2 == 1) != (event.actor == chess.WHITE):
                ply += 1
            event = with_index(event, ply, history)
            truth = bool(evaluate_expression(expr, event, validate=False))
            probes.setdefault(truth, event)
            if len(probes) == 2:
                if rule.kind == "FORBID":
                    return [(f"count predicate {value}", (probe,), False, value) for value, probe in probes.items()]
                return [(f"count predicate {value}", (probe,), True, not value) for value, probe in probes.items()]
    raise ValueError("no count-sensitive local fixture")


def verify(ast):
    if len(ast.rules) <= 2:
        return behavioral_checks(ast, cases)
    evidence = [dict(fixture, rule=index) for index, rule in enumerate(ast.rules, 1)
                for fixture in behavioral_checks(Challenge((rule,)), cases)]
    positive = [next(trace for _, trace, _, failed in cases(rule) if not failed) for rule in ast.rules]
    for ordering in permutations(positive):
        trace = [with_index(event, 2 * index + (1 if event.actor == chess.WHITE else 2), event.history)
                 for index, event in enumerate(event for part in ordering for event in part)]
        monitor = compile_reward_machines(ast)
        for event in trace:
            monitor.transition(event)
        monitor.finalize(chess.WHITE, trace[-1])
        if not monitor.failed_rules:
            return [*evidence, {"case": "joint local completion", "events": [event_details(e) for e in trace]}]
    raise ValueError("no three-rule completion fixture")


CONTRASTS = {"AND": "OR", "OR": "AND", "FROM": "TO", "TO": "FROM", "SELF": "OPP", "OPP": "SELF",
             "EQ": "NEQ", "NEQ": "EQ"}


def alternatives(node, path=()):
    if isinstance(node, Symbol):
        if node.name in {"SELF", "OPP"} and path[-2:] == ("EQ:ACTOR", 1):
            yield "actor", Symbol(CONTRASTS[node.name])
        return
    if isinstance(node, FunctionCall) and node.name in CONTRASTS and node.name not in {"SELF", "OPP"}:
        if node.name not in {"AND", "OR"} or all(isinstance(arg, FunctionCall) and arg.name in {
                "CAPTURE", "CHECK", "EQ"} for arg in node.args):
            factor = {"FROM": "endpoint", "TO": "endpoint", "EQ": "equality", "NEQ": "equality",
                      "AND": "logic", "OR": "logic"}[node.name]
            # Reserved actor tests are contrasted by the actor symbol instead.
            if not (node.name in {"EQ", "NEQ"} and isinstance(node.args[0], FunctionCall)
                    and node.args[0].name == "ACTOR"):
                yield factor, FunctionCall(CONTRASTS[node.name], node.args)
    if not isinstance(node, FunctionCall):
        return
    name = "EQ:ACTOR" if node.name == "EQ" and isinstance(node.args[0], FunctionCall) and node.args[0].name == "ACTOR" else node.name
    for index, child in enumerate(node.args):
        for factor, alternative in alternatives(child, (*path, name, index)):
            yield factor, FunctionCall(node.name, (*node.args[:index], alternative, *node.args[index + 1:]))


def assign_pairs(pools):
    counts = Counter()
    for items in pools.values():
        lookup = {row["grammar"]: row for row in items}
        for row in items:
            ast = parse_challenge(row["grammar"])
            if row.get("contrast_key") or len(ast.rules) != 1 or ast.rules[0].kind not in {"ACHIEVE", "FORBID"}:
                continue
            rule = ast.rules[0]
            for factor, other_expr in alternatives(rule.expression):
                other = lookup.get(challenge_text(Challenge((Rule(rule.kind, (other_expr,)),))))
                if other is None or other is row or other.get("contrast_key") or counts[factor] >= 40:
                    continue
                from chess_app.nlp.synthetic import _call
                mismatch = _call("OR", _call("AND", rule.expression, _call("NOT", other_expr)),
                                 _call("AND", other_expr, _call("NOT", rule.expression)))
                try:
                    witness = event_details(event_witness(mismatch, True))
                except ValueError:
                    continue
                for member in (row, other):
                    member.update(contrast_key=row["id"], contrast_variant=member["id"],
                                  contrast_factor=factor, contrast_witness=witness)
                counts[factor] += 1
                break
    return counts


def wording_metadata(row):
    return {"controlled_description": row["controlled_description"], "wording_role": "controlled_description",
            "training_eligible": False, "natural_deterministic": row.get("natural_deterministic"),
            "natural_wording_role": "natural_deterministic" if row.get("natural_deterministic") else None}


def prompt_text(tokenizer, wording):
    """Use the model's native chat prompt when present, otherwise plain seq2seq input."""
    try:
        return format_prompt(tokenizer, wording)
    except ValueError as error:
        if "chat template" not in str(error):
            raise
        return wording


def export_targets(rows):
    ordered = sorted(rows, key=lambda row: (row.get("contrast_family") or "~" + row["id"], row["id"]))
    return {"schema": "target-realization-export-v1", "generator_version": VERSION, "targets": [
        {"target_id": row["id"], "grammar": row["grammar"], "grammar_sha256": text_hash(row["grammar"]),
         **wording_metadata(row), "semantic_tree": row["semantic_tree"],
         "semantic_annotations": {"category": row.get("category"),
                                  "secondary_categories": row.get("secondary_categories", []),
                                  "operators": row.get("operators", [])},
         "semantic_notes": row.get("semantic_notes", []),
         "verification": row.get("verification_detail", {"scope": row.get("verification")}),
         "generation_family": row.get("family"), "complexity": row.get("complexity", {}),
         "contrast_family": row.get("contrast_family"),
         "contrast_factor": row.get("contrast_factor"),
         "contrast_memberships": row.get("contrast_memberships", []),
         "provenance": row.get("provenance"),
         "provisional_split": row.get("provisional_split"),
         "requested_natural_wordings": 3}
        for row in ordered]}


def coverage(grammars, known_shapes=(), known_patterns=()):
    asts = [parse_challenge(grammar) for grammar in sorted(set(grammars))]
    measured = inventory(asts)
    shapes = {structure(ast) for ast in asts}
    subtrees = set().union(*(patterns(ast) for ast in asts))
    return {"normalized_targets": len({grammar_identity(grammar) for grammar in grammars}),
            "structures": len(shapes), "subtrees": len(subtrees), "edges": len(measured["edges"]),
            "novel_structures": len(shapes - set(known_shapes)), "novel_subtrees": len(subtrees - set(known_patterns)),
            "inventory": measured}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=Path("artifacts/synthesis/compositional/.archive/compositional-preview-v3"))
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--budget", type=int, default=180, help="Attempts per generation family")
    parser.add_argument("--seed", type=int, default=20261207)
    args = parser.parse_args()
    if args.output.exists() or args.budget < 1:
        parser.error("Use a fresh output path and positive budget")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    root = Path("data/registry")
    snapshot = load_registry(root)
    manifest, splits = compose_registry_datasets(root, ["DS000009", "DS000010"],
                                                ["DS000009", "DS000010", "core-nlp"], snapshot=snapshot)
    training = [row["target"]["rules"][0] for row in splits["train"]]
    identities = {grammar_identity(grammar) for grammar in training}
    train_asts = [parse_challenge(grammar) for grammar in sorted(set(training))]
    known_shapes = {structure(ast) for ast in train_asts}
    known_patterns = set().union(*(patterns(ast) for ast in train_asts))
    keys_for = holdout_key_builder(snapshot)
    protected = set()
    for _, rows in registry_holdout_rows(snapshot, ("DS000009:validation", "DS000010:validation")):
        for row in rows:
            protected.update(keys_for(row))
            protected.add("wording:" + normalized_wording(row["text"]))
    original = read_json(args.original / "preview.json")
    historical = read_json(args.original / "metrics.json")
    quotas = {family: quota for families in FAMILIES.values() for family, quota in families.items()}
    pools = defaultdict(list)
    failures = defaultdict(Counter)
    stages = defaultdict(Counter)
    milestones = {}
    candidates = list(sample_families(args.seed, args.budget))
    if candidates != list(sample_families(args.seed, args.budget)):
        raise ValueError("Candidate sampling replay mismatch")
    encountered = set()
    eligible_shapes = set()
    for category, family, attempt, (ast, controlled, natural) in candidates:
        stages[family]["attempted"] += 1
        grammar = challenge_text(ast)
        try:
            if validate_challenge(parse_challenge(grammar)) != ast or _depth(ast) > 14:
                raise ValueError("round trip or depth")
            compile_reward_machines(ast)
        except ValueError:
            failures[family]["typed_or_depth"] += 1
            continue
        stages[family]["typed"] += 1
        compatibility = semantic_compatibility(ast)
        if compatibility["status"] == "rejected":
            for finding in compatibility["findings"]:
                if finding["severity"] == "error":
                    failures[family]["semantic:" + finding["code"]] += 1
            continue
        stages[family]["semantic_compatibility_pass"] += 1
        identity = grammar_identity(grammar)
        if identity in identities or identity in encountered:
            failures[family]["normalized_duplicate"] += 1
            continue
        encountered.add(identity)
        stages[family]["new_normalized"] += 1
        target = TranslationResult("translated", (grammar,))
        identifier = preview_id(grammar)
        keys = keys_for({"group_id": identifier, "text": controlled, "target": target.to_dict()})
        if natural:
            keys |= keys_for({"group_id": identifier, "text": natural, "target": target.to_dict()})
        if (keys | {"wording:" + normalized_wording(text) for text in (controlled, natural) if text}) & protected:
            failures[family]["holdout"] += 1
            continue
        stages[family]["holdout_pass"] += 1
        prompt_len = max(len(tokenizer.encode(prompt_text(tokenizer, text), add_special_tokens=False))
                         for text in (controlled, natural) if text)
        completion_len = len(tokenizer.encode(model_target(target), add_special_tokens=False)) + 1
        if prompt_len + 384 > 512 or completion_len > 384:
            failures[family]["tokens"] += 1
            continue
        try:
            fixtures = verify(ast)
        except ValueError as error:
            failures[family]["local_witness"] += 1
            failures[family].setdefault("first_witness_error", str(error))
            continue
        stages[family]["behavioral_pass"] += 1
        shape, subtrees = structure(ast), patterns(ast)
        operators = Counter(node.name if isinstance(node, FunctionCall) else node.kind
                            for node in _walk(ast) if isinstance(node, (FunctionCall, Rule)))
        secondary = [label for label, tags in (
            ("quantified_board", {"EXISTS", "FORALL"}), ("historical", {"PREVIOUS_TURN", "COUNT_EVENTS", "EVER_OCCURRED"}),
            ("temporal", {"AT_END", "BEFORE", "SEQUENCE", "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}),
            ("piece_roles", {"MAN", "CAPTURED_TYPE"}), ("negation", {"NOT"}),
        ) if tags.intersection(operators)]
        depth = _depth(ast)
        row = {"id": identifier, "grammar": grammar, "controlled_description": controlled,
               "natural_deterministic": natural,
               "category": category, "secondary_categories": secondary, "family": family,
               "operators": sorted(operators),
               "semantic_tree": asdict(ast), "complexity": {"depth": depth,
                   "tier": 4 if len(ast.rules) >= 3 or depth >= 10 else
                           3 if len(ast.rules) > 1 or depth >= 8 else 2 if depth >= 6 else 1,
                   "nodes": sum(1 for _ in _walk(ast)), "rules": len(ast.rules), "operators": dict(operators)},
               "abstract_structure": repr(shape), "shape": shape, "patterns": subtrees,
               "novel_structure": shape not in known_shapes, "novel_subtrees": sorted(map(repr, subtrees - known_patterns)),
               "agent_bytes": len(grammar), "prompt_tokens": prompt_len, "completion_tokens": completion_len,
               "verification": "evaluator_discovered_local_trace", "fixtures": fixtures,
               "verification_detail": {"behavioral": "locally_witnessed",
                   "complete_reachable_game": False, "compatibility": compatibility},
               "semantic_notes": [item["detail"] for item in compatibility["findings"]],
               "provenance": {"version": VERSION, "seed": args.seed, "attempt": attempt}}
        row.update(wording_metadata(row))
        pools[family].append(row)
        eligible_shapes.add(shape)
        milestones[attempt] = {"eligible": sum(map(len, pools.values())), "structures": len(eligible_shapes)}
    pair_counts = assign_pairs(pools)
    eligible_by_family = {family: len(pools[family]) for family in quotas}
    selected = select(pools, known_shapes, known_patterns, quotas)
    for row in selected:
        if not row.get("contrast_family"):
            for key in ("contrast_factor", "contrast_witness"):
                row.pop(key, None)
    # Ingestion compatibility uses a transient controlled-description projection.
    # The projection is never exported as a training input.
    proposals, projected_wordings = [], set()
    for row in selected:
        normalized = normalized_wording(row["controlled_description"])
        if row["agent_bytes"] > 512 or normalized in projected_wordings:
            continue
        projected_wordings.add(normalized)
        proposals.append(
            {"example_id": row["id"], "grammar": row["grammar"], "normalized_grammar": row["grammar"],
             "grammar_sha256": text_hash(row["grammar"]), "text": row["controlled_description"],
             "text_sha256": text_hash(row["controlled_description"]), "scope": "composed",
             "template_id": row["family"], "generator_version": VERSION,
             "generation_method": "synthetic_template"})
    _, dry_run = ingest_synthetic_rows(snapshot, registry_rows({"schema": "deterministic-batch-v1",
                                                                "examples": proposals}), run_id=VERSION)
    split = split_preview(selected, existing_shapes={repr(shape) for shape in known_shapes},
                          familiar_goal=max(15, round(len(selected) * .075)),
                          compositional_goal=max(15, round(len(selected) * .075)))
    assignment = {identifier: name for name, identifiers in split.items() for identifier in identifiers}
    for row in selected:
        row["provisional_split"] = assignment[row["id"]]
    metrics = {
        "seed": args.seed, "budget": args.budget, "training_sha256": manifest["combined_train_sha256"],
        "historical_counts": {"training_structures": len(historical["training_inventory"]["structures"]),
                              "training_subtrees": len(historical["training_inventory"]["subtrees"]),
                              "preview_structures": len(historical["preview_inventory"]["structures"]),
                              "preview_subtrees": len(historical["preview_inventory"]["subtrees"]),
                              "preview_novel_subtrees": historical["novel_subtrees"]},
        "training": coverage(training), "original_preview": coverage([row["grammar"] for row in original],
                                                                    known_shapes, known_patterns),
        "second_preview": coverage([row["grammar"] for row in selected], known_shapes, known_patterns),
        "capacity_goals": CAPACITY_GOALS, "family_quotas": quotas, "family_eligible": eligible_by_family,
        "family_selected": Counter(row["family"] for row in selected),
        "category_eligible": {category: sum(eligible_by_family[family] for family in families)
                              for category, families in FAMILIES.items()},
        "category_selected": Counter(row["category"] for row in selected),
        "stages": stages, "rejections": failures, "capacity_curve": milestones,
        "eligible_contrast_pairs": pair_counts,
        "selected_contrast_pairs": Counter(factor for _, factor in {
            (row["contrast_family"], row["contrast_factor"]) for row in selected if row.get("contrast_family")}),
        "split": split,
        "capacity_split_prototype": split_preview(
            [{**row, "contrast_family": row.get("contrast_key")} for items in pools.values() for row in items],
            existing_shapes={repr(shape) for shape in known_shapes}, familiar_goal=150, compositional_goal=150),
        "dry_run": dry_run, "training_eligible_wordings": 0, "deterministic_candidate_replay": True,
    }
    new_directory(args.output)
    compact_inventory = [{key: value for key, value in row.items()
                          if key in {"id", "grammar", "category", "family", "abstract_structure", "contrast_key",
                                     "contrast_factor", "agent_bytes", "completion_tokens"}}
                         for items in pools.values() for row in items]
    for row in selected:
        for key in ("shape", "patterns", "contrast_key", "contrast_variant"):
            row.pop(key, None)
    target_export = export_targets(selected)
    batches = batch_targets(target_export, 100)
    # Deterministic review sample favors complex, compound, quantified and contrastive targets.
    review_sample = sorted(selected, key=lambda row: (
        row["category"] in {"compound", "quantification"}, bool(row.get("contrast_family")),
        row["complexity"]["tier"], row["novel_structure"], row["id"]), reverse=True)[:50]
    write_json(args.output / "selected-targets.json", selected)
    write_json(args.output / "preview.json", selected)
    write_json(args.output / "candidate-inventory.json", compact_inventory)
    write_json(args.output / "metrics.json", metrics)
    write_json(args.output / "target-realization-export.json", target_export)
    write_json(args.output / "paraphrase-targets.json", target_export)
    write_json(args.output / "review-sample.json", review_sample)
    write_json(args.output / "batch-manifest.json", {
        "schema": "target-realization-batches-v1", "batch_size": 100,
        "batches": [{"batch_index": batch["batch_index"], "batch_id": batch["batch_id"],
                     "target_count": len(batch["targets"])} for batch in batches]})
    (args.output / "batches").mkdir()
    for batch in batches:
        write_json(args.output / "batches" / f"batch-{batch['batch_index']:03d}.json", batch)
    print({key: metrics[key] for key in ("category_selected", "category_eligible", "selected_contrast_pairs")})


if __name__ == "__main__":
    main()
