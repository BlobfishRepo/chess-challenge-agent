"""Generate feasibility evidence from frozen registry memberships."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path

from chess_app.grammar.ast import FunctionCall, Rule
from chess_app.grammar.parser import parse_challenge
from chess_app.grammar.registry import FUNCTIONS
from chess_app.grammar.reward_machine import compile_reward_machines
from chess_app.grammar.serializer import expression_text
from chess_app.grammar.validator import validate_challenge
from chess_app.nlp.composition import CORE_ID
from chess_app.nlp.grounding_ir import PATHS, compile_ir, encode, extract, oracle, serialize, walk
from chess_app.nlp.model import input_prompt
from chess_app.nlp.training import add_grammar_tokens
from chess_app.registry.storage import load_registry


def populations(root):
    snapshot = load_registry(root)
    releases = {r["dataset_id"]: r for r in snapshot.datasets}
    examples = {r["example_id"]: r for r in snapshot.examples}
    variants = {r["text_variant_id"]: r for r in snapshot.text_variants}
    annotations = {r["annotation_id"]: r for r in snapshot.annotations}
    blocked = {m["example_id"] for m in releases[CORE_ID]["examples"] if m["split"] == "test"}
    blocked_annotations = {examples[e]["annotation_id"] for e in blocked}
    for release, splits in [("DS000009", ("train", "validation")), ("DS000010", ("train", "validation")),
                            (CORE_ID, ("train", "validation"))]:
        for member in releases[release]["examples"]:
            key = member["example_id"]
            if member["split"] not in splits:
                continue
            row = examples[key]
            if key in blocked or row["annotation_id"] in blocked_annotations:
                raise ValueError("Protected Core test membership overlaps audit input")
            annotation = annotations[row["annotation_id"]]
            yield ("core-nlp/validation" if release == CORE_ID else f"{release}/{member['split']}"), key, variants[row["text_variant_id"]]["text"], annotation


def distribution(values):
    ordered = sorted(values)
    return {name: ordered[round(q * (len(ordered) - 1))] for name, q in
            [("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("p95", .95), ("max", 1)]}


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def table(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(root, checkpoint, out):
    from transformers import AutoTokenizer
    native = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    aware = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    add_grammar_tokens(aware)
    out.mkdir(parents=True, exist_ok=True)
    representations, grounding = [], []
    subtrees = defaultdict(Counter)
    collisions = defaultdict(lambda: defaultdict(set))
    train_lookup = defaultdict(Counter)
    evaluation_keys = []
    verified = {}
    failures = {}
    counts = Counter()
    observed_functions = Counter()
    observed_rules = Counter()
    for population, key, text, annotation in populations(root):
        counts[population] += 1
        if annotation["status"] != "translated":
            continue
        grammar = annotation["grammar"]
        ast = validate_challenge(parse_challenge(grammar))
        observed_functions.update(n.name for _, n in walk(ast) if isinstance(n, FunctionCall))
        observed_rules.update(n.kind for _, n in walk(ast) if isinstance(n, Rule))
        shorthand = encode(grammar)
        grouped = encode(grammar, grouped=True)
        if grammar not in verified and grammar not in failures:
            try:
                for ir in (shorthand, grouped):
                    compiled = validate_challenge(parse_challenge(compile_ir(ir)))
                    if ast != compiled:
                        raise ValueError("AST mismatch")
                    compile_reward_machines(compiled)
                verified[grammar] = True
            except ValueError as exc:
                failures[grammar] = str(exc)
        if population.endswith("/train"):
            subtrees[population].update(expression_text(n) for _, n in walk(ast) if isinstance(n, FunctionCall))
        reference, associated = oracle(grammar), oracle(grammar, associated=True)
        predicted, unresolved = extract(text)
        for mode, signals in [("inventory", reference), ("associated", associated)]:
            for level in (1, 2, 3):
                signature = serialize({n: signals[n] if n <= level else [] for n in (1, 2, 3)})
                group = mode, level
                collisions[population, *group][signature].add(grammar)
                if population.endswith("/train"):
                    train_lookup[group, signature][grammar] += 1
                else:
                    evaluation_keys.append((population, group, signature, grammar))
        if population.endswith("/validation"):
            grounding.append(dict(population=population, example_id=key, text=text, grammar=grammar,
                                  shorthand=shorthand, reference=serialize(reference),
                                  associated=serialize(associated), predicted=serialize(predicted),
                                  unresolved=" ".join(unresolved)))
        row = dict(population=population, example_id=key, grammar=grammar, shorthand=shorthand, grouped=grouped)
        for name, target in [("grammar", grammar), ("shorthand", shorthand), ("grouped", grouped)]:
            nodes = list(walk(parse_challenge(target)))
            row.update({f"{name}_{k}": v for k, v in dict(
                chars=len(target), bytes=len(target.encode()), native=len(native(target).input_ids),
                grammar_aware=len(aware(target).input_ids), nodes=len(nodes),
                depth=max(len(path) for path, _ in nodes)).items()})
        row["shorthand_operators"] = sum(isinstance(n, FunctionCall) and n.name in {*PATHS, "EVENT"}
                                         for _, n in walk(parse_challenge(shorthand)))
        row["fallback_functions"] = sum(isinstance(n, FunctionCall) and n.name not in {*PATHS, "EVENT"}
                                         for _, n in walk(parse_challenge(shorthand)))
        for name, tags in [("predicted", predicted), ("oracle", reference), ("associated", associated)]:
            row[f"{name}_input_tokens"] = len(native(input_prompt(text + "\n" + serialize(tags))).input_ids)
        row["input_tokens"] = len(native(input_prompt(text)).input_ids)
        representations.append(row)
    expected_counts = {"DS000009/train": 599, "DS000010/train": 1030,
                       "DS000009/validation": 67, "DS000010/validation": 114,
                       "core-nlp/validation": 60}
    if counts != expected_counts:
        raise ValueError(f"Unexpected release membership counts: {counts}")
    metrics = {}
    for pop in sorted({r["population"] for r in grounding}):
        rows = [r for r in grounding if r["population"] == pop]
        tags = [(set(r["predicted"].split()[1:]), set(r["reference"].split()[1:])) for r in rows]
        groups = sorted({tag.split("=")[0] for pair in tags for side in pair for tag in side})
        by_category = {}
        for prefix in groups + ["L1", "L2", "L3", "all"]:
            def filter_tags(tag_set):
                return {t for t in tag_set if prefix == "all" or t.startswith(prefix + ":")
                        or t.split("=")[0] == prefix}
            pairs = [(filter_tags(p), filter_tags(g)) for p, g in tags]
            tp = sum(len(p & g) for p, g in pairs)
            predicted_count = sum(len(p) for p, _ in pairs)
            reference_count = sum(len(g) for _, g in pairs)
            by_category[prefix] = dict(tp=tp, predicted=predicted_count, reference=reference_count,
                precision=tp / predicted_count if predicted_count else None,
                recall=tp / reference_count if reference_count else None,
                f1=2 * tp / (predicted_count + reference_count) if predicted_count + reference_count else None,
                covered=sum(bool(p) for p, _ in pairs), exact_sets=sum(p == g for p, g in pairs))
        metrics[pop] = dict(translated_rows=len(rows), categories=by_category)
    lookup_results = defaultdict(Counter)
    for pop, group, signature, grammar in evaluation_keys:
        result = lookup_results[pop, *group]
        result["rows"] += 1
        candidates = train_lookup[group, signature]
        if candidates:
            result["known"] += 1
            result["exact"] += candidates.most_common(1)[0][0] == grammar
    stats = {}
    for pop in counts:
        rows = [r for r in representations if r["population"] == pop]
        depth_bands = {}
        for low, high in ((0, 4), (5, 7), (8, 100)):
            band = [r for r in rows if low <= r["grammar_depth"] <= high]
            if band:
                depth_bands[f"{low}-{high}"] = dict(rows=len(band),
                    shorthand_rows=sum(bool(r["shorthand_operators"]) for r in band),
                    native_token_savings=distribution([r["grammar_native"] - r["shorthand_native"] for r in band]))
        stats[pop] = dict(depth_bands=depth_bands, distributions={key: distribution([r[key] for r in rows])
            for key in rows[0] if isinstance(rows[0][key], int)},
            shorthand_rows=sum(bool(r["shorthand_operators"]) for r in rows),
            fallback_rows=sum(bool(r["fallback_functions"]) for r in rows),
            input_overflow={key: sum(r[key] > 256 for r in rows) for key in
                            ("input_tokens", "predicted_input_tokens", "oracle_input_tokens", "associated_input_tokens")})
    table(out / "grounding-evaluation.csv", grounding)
    table(out / "representation-comparison.csv", representations)
    dump(out / "round-trip-results.json", dict(unique_passed=len(verified), failures=failures,
         observed_functions=observed_functions, observed_rules=observed_rules,
         unobserved_functions=sorted(FUNCTIONS.keys() - observed_functions.keys()),
         scope="translated rows from the three audited populations"))
    dump(out / "summary.json", dict(populations=counts, grounding=metrics, representations=stats,
         repeated_subtrees={k: v.most_common(20) for k, v in subtrees.items()},
         oracle_information={"|".join(map(str, k)): dict(signatures=len(v),
             singleton_signatures=sum(len(s) == 1 for s in v.values()),
             ambiguous_signatures=sum(len(s) > 1 for s in v.values()))
             for k, v in collisions.items()},
         train_lookup={"|".join(map(str, k)): v for k, v in lookup_results.items()}))
    if failures:
        raise ValueError(f"{len(failures)} round-trip failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--checkpoint", type=Path, default=Path("runs/expanded-synthesis-base-native-30ep-v1/best"))
    parser.add_argument("--output", type=Path, default=Path("docs/nlp/grounding-ir-feasibility"))
    parser.add_argument("--text")
    parser.add_argument("--grammar")
    args = parser.parse_args()
    if args.text is not None:
        tags, unresolved = extract(args.text)
        print(serialize(tags), "unresolved:", ", ".join(unresolved))
    elif args.grammar is not None:
        ir = encode(args.grammar)
        print(serialize(oracle(args.grammar)), ir, compile_ir(ir), sep="\n")
    else:
        run(args.registry, args.checkpoint, args.output)
