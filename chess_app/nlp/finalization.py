"""Deterministic NLP split assignment with connected identity groups."""

from collections import Counter, defaultdict
import random

from chess_app.grammar import FunctionCall, parse_challenge


def structural_features(grammar):
    ast = parse_challenge(grammar)

    def functions(node):
        if isinstance(node, FunctionCall):
            yield node.name
        for child in getattr(node, "args", ()):
            yield from functions(child)

    rules = {r.kind for r in ast.rules}
    names = {name for rule in ast.rules for name in functions(rule)}
    return rules, names, len(ast.rules) > 1


def assign_splits(rows, keys_for, *, seed, validation_fraction=.10):
    """Group connected identities, then prefer a diverse validation sample."""
    if not 0 < validation_fraction < 1 or len(rows) < 2:
        raise ValueError("A two-way split requires at least two examples and a fraction between zero and one")
    parent = {r["example_id"]: r["example_id"] for r in rows}
    if len(parent) != len(rows):
        raise ValueError("Duplicate example IDs")

    def find(eid):
        while parent[eid] != eid:
            parent[eid] = parent[parent[eid]]
            eid = parent[eid]
        return eid

    seen = {}
    for row in sorted(rows, key=lambda r: r["example_id"]):
        eid = row["example_id"]
        for key in sorted(keys_for(row)):
            previous = seen.setdefault(key, eid)
            a, b = sorted((find(eid), find(previous)))
            parent[b] = a
    groups = defaultdict(list)
    features = defaultdict(set)
    for row in rows:
        group = find(row["example_id"])
        groups[group].append(row["example_id"])
        rules, functions, compound = structural_features(row["target"]["rules"][0])
        features[group].update({("rule", k) for k in rules} | {("function", k) for k in functions})
        if compound:
            features[group].add(("shape", "compound"))
    remaining = Counter(feature for keys in features.values() for feature in keys)
    ledger = remaining.copy()
    candidates = sorted(groups)
    random.Random(seed).shuffle(candidates)
    order = {group: index for index, group in enumerate(candidates)}
    target = max(1, round(len(rows) * validation_fraction))
    chosen, covered = set(), set()
    count = 0
    while count < target:
        eligible = [g for g in candidates if g not in chosen and count + len(groups[g]) <= target
                    and all(remaining[k] > 1 for k in features[g])]
        if not eligible:
            break
        # Prefer additional structures per row, with top-level families weighted higher.
        def score(group):
            gain = sum((3 if k[0] == "rule" else 1) / ledger[k] ** .5
                       for k in features[group] - covered)
            return gain / len(groups[group]), -abs(target-count-len(groups[group])), -order[group]

        selected = max(eligible, key=score)
        chosen.add(selected)
        covered.update(features[selected])
        remaining.subtract(features[selected])
        count += len(groups[selected])
    if not chosen:
        raise ValueError("Cannot allocate validation without losing required training coverage")
    return {eid: "validation" if find(eid) in chosen else "train" for eid in sorted(parent)}
