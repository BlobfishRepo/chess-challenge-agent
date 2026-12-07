"""Seeded composition of typed predicates with paired controlled wording."""

from collections import Counter, defaultdict
from hashlib import sha256
import random

from chess_app.grammar import Challenge, FunctionCall, Literal, Rule, Symbol
from chess_app.nlp.synthetic import Condition, _actor, _call, _depth, _render_rule, _walk

VERSION = "compositional-preview-v1"
QUOTAS = {"predicates": 45, "quantification": 38, "history": 30, "compound": 22, "fundamental": 15}
PIECES = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING")
TEMPORAL = {"BEFORE", "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK", "SEQUENCE", "AT_END"}


def structure(node, bindings=(), depth=None, *, constants=None, role=None):
    """Abstract values by role and first occurrence while preserving evaluation order."""
    if constants is None:
        constants = defaultdict(dict)
    def descend(arg, scope=bindings, arg_role=None):
        return structure(arg, scope, remaining, constants=constants, role=arg_role)
    def constant(value, kind):
        values = constants[kind]
        return ("constant", kind, values.setdefault(value, len(values)))
    if depth == 0:
        return ("…",)
    remaining = None if depth is None else depth - 1
    if isinstance(node, Literal):
        kind = "square" if isinstance(node.value, str) else role or "number"
        return constant(node.value, kind)
    if isinstance(node, Symbol):
        if node.name in bindings:
            return ("bound", bindings[::-1].index(node.name))
        if node.name in PIECES:
            return constant(node.name, "piece_type")
        if node.name in {"A", "B", "C", "D", "E", "F", "G", "H"}:
            return constant(node.name, "file")
        if node.name in {"LIGHT", "DARK"}:
            return constant(node.name, "square_color")
        if node.name in {"MINOR", "MAJOR", "PIECE", "ALL"}:
            return constant(node.name, "piece_group")
        return ("symbol", node.name)
    if isinstance(node, Challenge):
        return ("CHALLENGE", *(descend(rule) for rule in node.rules))
    if isinstance(node, FunctionCall) and node.name in {"EXISTS", "FORALL"}:
        binder, collection, body = node.args
        return (node.name, ("binder",), descend(collection), descend(body, (*bindings, binder.name)))
    args = node.args
    if isinstance(node, FunctionCall) and node.name in {"AND", "OR"}:
        def operands(items):
            for item in items:
                if isinstance(item, FunctionCall) and item.name == node.name:
                    yield from operands(item.args)
                else:
                    yield item
        args = tuple(dict.fromkeys(operands(args)))
    name = node.kind if isinstance(node, Rule) else node.name
    roles = [None] * len(args)
    if name in {"EQ", "NEQ", "GT", "GTE", "LT", "LTE"} and len(args) == 2:
        for index, other in enumerate(reversed(args)):
            if isinstance(other, FunctionCall) and other.name == "RANK":
                roles[index] = "rank"
    return (name, *(descend(arg, arg_role=kind) for arg, kind in zip(args, roles)))


def patterns(ast):
    """Collect bounded subtrees under their lexical environment."""
    def visit(node, bindings):
        if isinstance(node, (FunctionCall, Rule, Challenge)):
            yield structure(node, bindings, 4)
        if isinstance(node, Challenge):
            for rule in node.rules:
                yield from visit(rule, bindings)
        elif isinstance(node, FunctionCall) and node.name in {"EXISTS", "FORALL"}:
            binder, collection, body = node.args
            yield from visit(collection, bindings)
            yield from visit(body, (*bindings, binder.name))
        elif isinstance(node, (FunctionCall, Rule)):
            for arg in node.args:
                yield from visit(arg, bindings)
    return set(visit(ast, ()))


def combine(operator, *conditions):
    if operator not in {"AND", "OR"} or len(conditions) < 2:
        raise ValueError("Expected a nontrivial Boolean composition")
    if len({condition.expression for condition in conditions}) != len(conditions):
        raise ValueError("Duplicate condition")
    connector = " and " if operator == "AND" else " or "
    return Condition(_call(operator, *(item.expression for item in conditions)),
                     connector.join(f"({item.wording})" for item in conditions), operator)


def scoped(actor, condition):
    subject = "you make" if actor == "SELF" else "your opponent makes"
    return Condition(_call("AND", _actor(actor), condition.expression),
                     f"{subject} a move and ({condition.wording})", f"actor:{actor}")


def geometry(rng, turn):
    endpoint = rng.choice(("FROM", "TO"))
    square = _call(endpoint, turn)
    noun = "starting" if endpoint == "FROM" else "destination"
    axis, value, wording = rng.choice((
        ("RANK", Literal(rng.randint(2, 7)), "rank"),
        ("FILE", Symbol(rng.choice(tuple("ABCDEFGH"))), "file"),
        ("COLOR", Symbol(rng.choice(("LIGHT", "DARK"))), "color"),
    ))
    label = str(value.value) if isinstance(value, Literal) else value.name.lower()
    phrase = f"is {label}" if wording == "color" else f"is on {wording} {label}"
    return Condition(_call("EQ", _call(axis, square), value), f"the move's {noun} square {phrase}",
                     f"{endpoint}:{axis}")


def candidate(rng, category):
    turn = Symbol("T")
    actor = rng.choice(("SELF", "OPP"))
    event = rng.choice(("CAPTURE", "CHECK"))
    event_condition = Condition(_call(event, turn), "the move captures a piece" if event == "CAPTURE"
                                else "the move gives check", event)
    spatial = geometry(rng, turn)
    if category == "predicates":
        operator = rng.choice(("AND", "OR"))
        condition = scoped(actor, combine(operator, event_condition, spatial))
        return requirement(rng.choice(("FORBID", "ACHIEVE")), condition)
    if category == "quantification":
        binder = Symbol("m")
        piece = rng.choice(PIECES)
        owner = rng.choice(("SELF", "OPP"))
        collection = _call("MANS", Symbol(owner), Symbol(piece))
        relation = rng.choice(("ATTACKED", "DEFENDED"))
        predicate = _call(relation, binder)
        description = f"is {relation.lower()}"
        if rng.random() < .65:
            axis = rng.choice(("RANK", "FILE", "COLOR"))
            endpoint = rng.choice(("FROM", "TO"))
            comparison = _call("EQ", _call(axis, _call("SQUARE", binder)), _call(axis, _call(endpoint, turn)))
            predicate = _call("AND", predicate, comparison)
            description += f" and is on the same {axis.lower()} as the move's {'starting' if endpoint == 'FROM' else 'destination'} square"
        possessive = "your" if owner == "SELF" else "your opponent's"
        quantifier = rng.choice(("EXISTS", "FORALL"))
        if quantifier == "EXISTS":
            owner_name = "you" if owner == "SELF" else "your opponent"
            wording = f"at least one {piece.lower()} belonging to {owner_name} {description}"
        else:
            wording = f"every one of {possessive} {piece.lower()}s {description} (also true if there are none)"
        # Universal achievements can succeed solely through an empty collection.
        kind = "FORBID" if quantifier == "FORALL" else rng.choice(("FORBID", "ACHIEVE"))
        condition = Condition(_call(quantifier, binder, collection, predicate),
                              f"after the move, {wording}", quantifier)
        if quantifier == "FORALL" and piece != "KING":
            present = Condition(_call("GT", _call("COUNT_MANS", Symbol(owner), Symbol(piece)), Literal(0)),
                                f"after the move, {possessive} {piece.lower()} count is positive", "nonempty")
            condition = combine("AND", present, condition)
        return requirement(kind, scoped(actor, condition))
    if category == "history":
        previous = _call("PREVIOUS_TURN", turn, Symbol(actor))
        axis = rng.choice(("FILE", "RANK", "COLOR"))
        endpoint = rng.choice(("FROM", "TO"))
        subject = "you have" if actor == "SELF" else "your opponent has"
        match = Condition(_call("AND", _call("DEFINED", previous),
                                _call("EQ", _call(axis, _call(endpoint, turn)),
                                      _call(axis, _call("TO", previous)))),
                          f"{subject} moved before and the current {'starting' if endpoint == 'FROM' else 'destination'} square shares the {axis.lower()} of that player's previous destination",
                          "guarded_previous_destination")
        condition = scoped(actor, combine("AND", match, event_condition))
        if rng.random() < .45:
            rule = Rule("WITHIN", (Literal(rng.choice((12, 16, 20, 24, 28))), condition.expression))
            return Challenge((rule,)), _render_rule(rule, (condition,), 0), None
        return requirement(rng.choice(("FORBID", "ACHIEVE")), condition)
    if category == "compound":
        # The restriction and achievement concern different players' turns.
        restriction = scoped("SELF", combine("AND", event_condition, spatial))
        achievement = scoped("OPP", rng.choice((event_condition, geometry(rng, turn))))
        forbid, text, alternate = requirement("FORBID", restriction)
        achieve, other, other_alternate = requirement("ACHIEVE", achievement)
        return Challenge(forbid.rules + achieve.rules), f"{text} {other}", f"{other_alternate} {alternate}"
    if rng.random() < .7:
        return requirement(rng.choice(("FORBID", "ACHIEVE")), scoped(actor, spatial))
    piece = rng.choice(PIECES)
    moving = rng.choice((True, False))
    if not moving and piece == "KING":
        piece = "PAWN"
    role = _call("TYPE", _call("MAN", turn)) if moving else _call("CAPTURED_TYPE", turn)
    piece_condition = Condition(_call("EQ", role, Symbol(piece)),
                                f"the move {'uses' if moving else 'captures'} a {piece.lower()}",
                                "moving" if moving else "captured")
    if not moving:
        piece_condition = combine("AND", Condition(_call("CAPTURE", turn), "the move is a capture", "capture"),
                                  piece_condition)
    return requirement(rng.choice(("FORBID", "ACHIEVE")), scoped(actor, piece_condition))


def requirement(kind, condition):
    rule = Rule(kind, (condition.expression,))
    text = _render_rule(rule, (condition,), 0)
    alternate = ("No move may satisfy this condition: " if kind == "FORBID" else
                 "At least one move must satisfy this condition: ") + condition.wording + "."
    return Challenge((rule,)), text, alternate


def select(candidates, training_structures, training_patterns, quotas):
    """Coverage-aware deterministic selection with structural diminishing returns.

    ``candidates`` may be keyed by category or generation family.  Quotas are
    applied to the same keys. Contrastive pairs are selected atomically.
    """
    known_shapes, known_patterns = set(training_structures), set(training_patterns)
    shape_counts = Counter()
    family_counts = Counter()
    selected = []
    for category, quota in quotas.items():
        pool = list(candidates[category])
        remaining = quota
        while remaining and pool:
            best = max(pool, key=lambda row: (
                row["shape"] not in known_shapes,
                len(row["patterns"] - known_patterns),
                -shape_counts[row["shape"]],
                -family_counts[row.get("family", category)],
                -row.get("complexity", {}).get("nodes", 0),
                row.get("id", repr(row["shape"])),
            ))
            pool.remove(best)
            group = [best]
            pair_key = best.get("contrast_key")
            if pair_key is not None and remaining >= 2:
                other = next((row for row in pool if row.get("contrast_key") == pair_key and
                              row["contrast_variant"] != best["contrast_variant"]), None)
                if other is not None:
                    pool.remove(other)
                    group.append(other)
            if len(group) == 2:
                family_id = "contrast-" + best["id"]
                for row in group:
                    row["contrast_family"] = family_id
            for row in group:
                selected.append(row)
                known_shapes.add(row["shape"])
                known_patterns.update(row["patterns"])
                shape_counts[row["shape"]] += 1
                family_counts[row.get("family", category)] += 1
            remaining -= len(group)
    return selected


def inventory(asts):
    functions, edges, subtrees, shapes, depths, nodes, rule_counts = (Counter() for _ in range(7))
    for ast in asts:
        shapes[repr(structure(ast))] += 1
        depths[_depth(ast)] += 1
        nodes[sum(1 for _ in _walk(ast))] += 1
        rule_counts[len(ast.rules)] += 1
        subtrees.update(map(repr, patterns(ast)))
        for node in _walk(ast):
            if not isinstance(node, (FunctionCall, Rule)):
                continue
            name = node.kind if isinstance(node, Rule) else node.name
            functions[name] += 1
            edges.update(f"{name}[{i}] → {child.kind if isinstance(child, Rule) else child.name}"
                         for i, child in enumerate(node.args) if isinstance(child, (Rule, FunctionCall)))
    return {"operators": functions, "edges": edges, "subtrees": subtrees, "structures": shapes,
            "depths": depths, "nodes": nodes, "rule_counts": rule_counts}


def preview_id(grammar):
    return "CP-" + sha256(grammar.encode("ascii")).hexdigest()[:16]


def sample_candidates(seed, budget, quotas=QUOTAS):
    rng = random.Random(seed)
    for category in quotas:
        for _ in range(budget):
            yield category, candidate(rng, category)
