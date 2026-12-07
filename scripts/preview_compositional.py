"""Audit current training and build a review-only compositional preview."""

import argparse
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import median

from chess_app.grammar import (FunctionCall, challenge_text, compile_reward_machines, parse_challenge,
                               validate_challenge)
from chess_app.nlp.causal import format_prompt
from chess_app.nlp.composition import compose_registry_datasets, holdout_key_builder, registry_holdout_rows
from chess_app.nlp.compositional import QUOTAS, TEMPORAL, VERSION, inventory, patterns, preview_id
from chess_app.nlp.compositional import sample_candidates, select, structure
from chess_app.nlp.contracts import TranslationResult, model_target, text_hash
from chess_app.nlp.deterministic import export_paraphrases, registry_rows
from chess_app.nlp.deterministic_profiles import (behavioral_checks, event_details, event_witness,
                                                  grammar_identity, normalized_wording)
from chess_app.nlp.io import new_directory, write_json
from chess_app.nlp.synthetic import _call, _depth, _walk
from chess_app.registry.storage import load_registry
from chess_app.registry.synthetic import ingest_synthetic_rows


def split_preview(rows, *, existing_shapes=(), existing_operators=(), familiar_goal=15, compositional_goal=15):
    groups = defaultdict(list)
    for row in rows:
        groups[row["abstract_structure"]].append(row)
    families = defaultdict(list)
    for row in rows:
        if row.get("contrast_family"):
            families[row["contrast_family"]].append(row)
    train = list(rows)
    held = []
    for group in sorted(groups.values(), key=lambda items: (len(items), items[0]["id"])):
        if len(held) >= compositional_goal:
            break
        connected = {row["id"]: row for row in group}
        pending = list(group)
        while pending:
            row = pending.pop()
            neighbors = groups[row["abstract_structure"]] + families[row.get("contrast_family")]
            for neighbor in neighbors:
                if neighbor["id"] not in connected:
                    connected[neighbor["id"]] = neighbor
                    pending.append(neighbor)
        group = list(connected.values())
        if any(row not in train for row in group) or len(held) + len(group) > compositional_goal:
            continue
        if any(row["abstract_structure"] in existing_shapes for row in group):
            continue
        remaining = [row for row in train if row not in group]
        known = set(existing_operators) | {op for row in remaining for op in row["operators"]}
        if all(set(row["operators"]) <= known for row in group):
            train = remaining
            held.extend(group)
    familiar = []
    for group in groups.values():
        available = [row for row in group if row in train]
        singleton = next((row for row in reversed(available) if not row.get("contrast_family")), None)
        familiar_structure = len(available) > 1 or (available and available[0]["abstract_structure"] in existing_shapes)
        if familiar_structure and singleton is not None and len(familiar) < familiar_goal:
            known = set(existing_operators) | {op for row in train if row is not singleton
                                               for op in row["operators"]}
            if all(set(row["operators"]) <= known for row in held):
                familiar.append(singleton)
                train.remove(singleton)
    return {name: [row["id"] for row in items] for name, items in
            (("train", train), ("familiar_validation", familiar), ("compositional_validation", held))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261206)
    parser.add_argument("--budget", type=int, default=650, help="Candidate attempts per category")
    args = parser.parse_args()
    if args.output.exists() or args.budget < 1:
        parser.error("Choose a fresh output directory and a positive budget")
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    root = Path("data/registry")
    snapshot = load_registry(root)
    manifest, splits = compose_registry_datasets(root, ["DS000009", "DS000010"],
                                                ["DS000009", "DS000010", "core-nlp"], snapshot=snapshot)
    training = splits["train"]
    grammars = sorted({row["target"]["rules"][0] for row in training})
    asts = [parse_challenge(grammar) for grammar in grammars]
    training_shapes = {structure(ast) for ast in asts}
    training_patterns = set().union(*(patterns(ast) for ast in asts))
    keys_for = holdout_key_builder(snapshot)
    protected = set()
    for _, rows in registry_holdout_rows(snapshot, ("DS000009:validation", "DS000010:validation")):
        for row in rows:
            protected.update(keys_for(row))
            protected.add("wording:" + normalized_wording(row["text"]))
    train_identities = {grammar_identity(grammar) for grammar in grammars}
    train_wording = {normalized_wording(row["text"]) for row in training}

    @lru_cache(maxsize=4096)
    def local_checks(ast):
        try:
            return behavioral_checks(ast)
        except ValueError:
            return None

    def build():
        seen = set(train_identities)
        seen_wording = set(train_wording)
        rejected = Counter()
        pools = defaultdict(list)
        for category, (ast, text, alternate) in sample_candidates(args.seed, args.budget):
            grammar = challenge_text(ast)
            try:
                assert validate_challenge(parse_challenge(grammar)) == ast
                compile_reward_machines(ast)
            except (ValueError, AssertionError):
                rejected["invalid_round_trip"] += 1
                continue
            identity = grammar_identity(grammar)
            if identity in seen:
                rejected["normalized_duplicate"] += 1
                continue
            target = TranslationResult("translated", (grammar,)).to_dict()
            wordings = [item for item in (text, alternate) if item]
            normalized = {normalized_wording(item) for item in wordings}
            if any((keys_for({"text": item, "text_sha256": text_hash(item), "target": target,
                              "group_id": preview_id(grammar)}) |
                    {"wording:" + normalized_wording(item)}) & protected for item in wordings):
                rejected["holdout"] += 1
                continue
            if normalized & seen_wording:
                rejected["wording_duplicate"] += 1
                continue
            fixtures = local_checks(ast)
            if fixtures is None:
                rejected["no_local_witness"] += 1
                continue
            completion = len(tokenizer.encode(model_target(TranslationResult.from_dict(target)),
                                               add_special_tokens=False)) + 1
            prompt = [len(tokenizer.encode(format_prompt(tokenizer, item), add_special_tokens=False))
                      for item in wordings]
            if completion > 384 or max(prompt) + 384 > 512:
                rejected["qwen_token_budget"] += 1
                continue
            seen.add(identity)
            seen_wording.update(normalized)
            shape, subtrees = structure(ast), patterns(ast)
            operators = [node.name for node in _walk(ast) if isinstance(node, FunctionCall)]
            rule_kinds = [rule.kind for rule in ast.rules]
            record = {
                "id": preview_id(grammar), "grammar": grammar, "wordings": wordings,
                "category": category, "operators": sorted(set(operators + rule_kinds)),
                "abstract_structure": repr(shape), "novel_structure": shape not in training_shapes,
                "novel_subtrees": sorted(map(repr, subtrees - training_patterns)),
                "complexity": {"nodes": sum(1 for _ in _walk(ast)), "depth": _depth(ast),
                               "top_level_rules": len(ast.rules),
                               "logical": sum(op in {"AND", "OR", "NOT"} for op in operators),
                               "quantifiers": sum(op in {"EXISTS", "FORALL"} for op in operators),
                               "history": operators.count("PREVIOUS_TURN"),
                               "temporal": sum(kind in TEMPORAL for kind in rule_kinds)},
                "generation": {"seed": args.seed, "version": VERSION},
                "fixtures": fixtures, "agent_bytes": len(grammar.encode("ascii")),
                "qwen_prompt_tokens": prompt, "qwen_completion_tokens": completion,
                "shape": shape, "patterns": subtrees,
            }
            if category == "predicates":
                actor, logical = ast.rules[0].expression.args
                both, either = (_call(op, *logical.args) for op in ("AND", "OR"))
                try:
                    witness = event_witness(_call("AND", actor, either, _call("NOT", both)), True)
                except ValueError:
                    pass
                else:
                    record.update(contrast_key=repr((ast.rules[0].kind, actor, logical.args)),
                                  contrast_variant=logical.name, contrast_witness=event_details(witness))
            pools[category].append(record)
        selected = select(pools, training_shapes, training_patterns, QUOTAS)
        eligible = Counter({key: len(pools[key]) for key in QUOTAS})
        for row in selected:
            del row["shape"], row["patterns"]
            row.pop("contrast_key", None)
            if "contrast_family" not in row:
                row.pop("contrast_variant", None)
                row.pop("contrast_witness", None)
        return selected, rejected, eligible

    rows, rejected, eligible = build()
    if (rows, rejected, eligible) != build():
        raise ValueError("Repeated preview differed")
    proposals = []
    for row in rows:
        if row["agent_bytes"] > 512:
            continue
        for index, text in enumerate(row["wordings"], 1):
            grammar = row["grammar"]
            proposals.append({"example_id": f"{row['id']}-{index}", "grammar": grammar,
                              "normalized_grammar": grammar, "grammar_sha256": text_hash(grammar),
                              "text": text, "text_sha256": text_hash(text), "scope": "composed",
                              "template_id": row["category"], "generator_version": VERSION,
                              "generation_method": "synthetic_template", "seed": args.seed,
                              "parent_example_id": f"{row['id']}-1" if index > 1 else None})
    batch = {"schema": "deterministic-batch-v1", "examples": proposals}
    ingestion = registry_rows(batch)
    _, dry_run = ingest_synthetic_rows(snapshot, ingestion, run_id=VERSION)
    preview_inventory = inventory(parse_challenge(row["grammar"]) for row in rows)
    training_inventory = inventory(asts)
    metrics = {
        "seed": args.seed, "budget_per_category": args.budget, "quotas": QUOTAS,
        "training_sha256": manifest["combined_train_sha256"],
        "training_examples": len(training), "training_canonical": len(grammars),
        "training_normalized": len(train_identities), "training_wordings": len(train_wording),
        "training_inventory": training_inventory, "preview_inventory": preview_inventory,
        "attempted": args.budget * len(QUOTAS), "eligible": eligible, "rejected": rejected,
        "selected": Counter(row["category"] for row in rows), "wordings": sum(len(row["wordings"]) for row in rows),
        "novel_edges": sorted(preview_inventory["edges"].keys() - training_inventory["edges"].keys()),
        "novel_structures": sum(row["novel_structure"] for row in rows),
        "novel_subtrees": len({key for row in rows for key in row["novel_subtrees"]}),
        "fixtures": sum(len(row["fixtures"]) for row in rows),
        "contrast_families": len({row["contrast_family"] for row in rows if "contrast_family" in row}),
        "nlp_only": sum(row["agent_bytes"] > 512 for row in rows),
        "holdout_keys": len(protected),
        "reproduced_in_memory": True, "dry_run": dry_run,
        "split": split_preview(rows),
    }
    for key in ("agent_bytes", "qwen_completion_tokens"):
        lengths = [row[key] for row in rows]
        metrics[key] = {"min": min(lengths), "median": median(lengths), "max": max(lengths)}
    new_directory(args.output)
    write_json(args.output / "preview.json", rows)
    write_json(args.output / "metrics.json", metrics)
    write_json(args.output / "ingestion-input.json", ingestion)
    write_json(args.output / "paraphrase-export.json", export_paraphrases(batch, count=2))
    print({key: metrics[key] for key in ("selected", "wordings", "rejected", "novel_structures",
                                         "novel_subtrees", "fixtures", "nlp_only")})


if __name__ == "__main__":
    main()
