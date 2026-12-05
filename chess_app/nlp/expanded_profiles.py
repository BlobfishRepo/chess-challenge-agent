"""Expanded deterministic profile selection and contrast metadata."""
from collections import Counter, defaultdict
from dataclasses import replace
from itertools import product
import json
import random
import re

from chess_app.grammar import Challenge, FunctionCall, Literal, Rule, Symbol, challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.composition import holdout_key_builder, registry_holdout_rows
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.deterministic_profiles import (
    T, Predicate, behavioral_checks, board, call, event, fixture_cases, grammar_identity,
    measure, normalized_wording, profiles, recipe, event_witness, with_index,
)
from chess_app.grammar import compile_reward_machines
from chess_app.grammar.evaluator import EvaluationContext, evaluate_expression
import chess

VERSION = "expanded-profiles-v1"
PIECES = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING")
SCOPES = ("SELF", "OPP", "BOTH")


def scoped(actor, expr, action):
    if actor != "BOTH":
        expr = call("AND", call("EQ", call("ACTOR", T), Symbol(actor)), expr)
    subject = {"SELF": "you", "OPP": "your opponent", "BOTH": "either player"}[actor]
    verb, rest = action.split(" ", 1)
    return Predicate(expr, f"{subject} {verb if actor == 'SELF' else verb + 's'} {rest}")


def render(dimension, slots):
    actor = slots.get("actor", "SELF")
    piece = slots.get("piece", "KNIGHT")
    kind = slots.get("rule", "FORBID")
    mover = call("TYPE", call("MAN", T))
    n = slots.get("n")
    response = None
    if dimension in {"actor", "polarity"}:
        action = slots["event"]
        if action == "CHECKMATE":
            predicate = scoped(actor, call(action, T), "deliver checkmate")
        elif action == "PROMOTE":
            rank = call("RANK", call("TO", T))
            predicate = scoped(actor, call("AND", call("EQ", mover, Symbol("PAWN")),
                                          call("OR", call("EQ", rank, Literal(1)), call("EQ", rank, Literal(8)))),
                               "promote a pawn")
        else:
            predicate = event(actor, action, piece)
    elif dimension in {"piece_role", "capture_pair"}:
        atoms = [call("CAPTURE", T)]
        if dimension == "capture_pair":
            captured = slots["captured"]
            atoms.extend((call("EQ", mover, Symbol(piece)), call("EQ", call("CAPTURED_TYPE", T), Symbol(captured))))
            wording = f"capture a {captured.lower()} with a {piece.lower()}"
        else:
            moving = slots["role"] == "mover"
            atoms.append(call("EQ", mover if moving else call("CAPTURED_TYPE", T), Symbol(piece)))
            wording = f"capture {'with ' if moving else ''}a {piece.lower()}"
        predicate = scoped(actor, call("AND", *atoms), wording)
    elif dimension in {"endpoint", "displacement"}:
        projection, value = slots["location"]
        endpoint = slots.get("endpoint", "TO")
        square = call(endpoint, T)
        if dimension == "displacement":
            expr = call("EQ", call("ABS", call(projection, T)), Literal(value))
            unit = "file" if projection == "DELTA_FILE" else "rank"
            wording = f"move so the {unit} changes by exactly {value} {'step' if value == 1 else 'steps'} in either direction"
        else:
            term = square if projection == "square" else call(projection, square)
            literal = Symbol(value) if projection in {"FILE", "COLOR"} else Literal(value)
            expr = call("EQ", term, literal)
            label = f"{projection.lower()} {value}" if projection in {"FILE", "RANK"} else (
                f"a {value.lower()} square" if projection == "COLOR" else value)
            wording = f"move {'from' if endpoint == 'FROM' else 'to'} {label}"
        predicate = scoped(actor, expr, wording)
    elif dimension == "logic":
        operator = slots["operator"]
        join = "or" if operator == "OR" else "and"
        predicate = scoped(actor, call(operator, call("CHECK", T), call("EQ", mover, Symbol(piece))),
                           f"make a move that gives check {join} uses a {piece.lower()}")
    elif dimension == "comparison":
        condition = event(actor, slots["event"], piece)
        operator = slots["operator"]
        label = {"EQ": "exactly", "GTE": "at least", "LTE": "at most"}[operator]
        predicate = Predicate(call(operator, call("COUNT_EVENTS", condition.expr), Literal(n)),
                              f"there have been {label} {n} plies on which {condition.text}")
    elif dimension == "board":
        predicate = board(actor, piece, slots["quantifier"], slots["state"])
    elif dimension == "deadline":
        predicate = event(actor, "MOVE", piece)
        if kind == "WITHIN_AFTER":
            predicate, response = event("OPP", "CAPTURE"), predicate
    elif dimension == "prior_actor":
        previous_actor = slots["previous_actor"]
        prior = call("PREVIOUS_TURN", T, Symbol(previous_actor))
        projection = slots["projection"]
        expression = call("AND", call("DEFINED", prior), call("EQ",
                          call(projection, call("TO", T)), call(projection, call("TO", prior))))
        owner = "your" if previous_actor == "SELF" else "your opponent's"
        predicate = scoped("SELF", expression,
                           f"land on the same {projection.lower()} as the destination of {owner} previous move")
    elif dimension == "move_group":
        group = slots["group"]
        label = {"MINOR": "minor piece", "MAJOR": "major piece", "PIECE": "non-pawn piece"}[group]
        predicate = scoped(actor, call("IN", mover, Symbol(group)), f"move a {label}")
    elif dimension == "motion":
        mode = slots["mode"]
        if mode == "distance":
            term = call("DISTANCE", call("FROM", T), call("TO", T))
            expr = call("EQ", term, Literal(n))
            wording = f"move a distance of {n}, measured by the larger change in file or rank"
        else:
            operator = "GT" if mode in {"higher-file", "higher-rank"} else "LT"
            axis = "FILE" if mode.endswith("file") else "RANK"
            expr = call(operator, call("DELTA_" + axis, T), Literal(0))
            white, black = ("higher", "lower") if operator == "GT" else ("lower", "higher")
            wording = f"move to a {white} {axis.lower()} when playing White or a {black} one when playing Black"
        predicate = scoped(actor, expr, wording)
    elif dimension == "occupancy":
        man = Symbol("m")
        label = "your" if actor == "SELF" else "your opponent's"
        square = slots["square"]
        expr = call("EXISTS", man, call("MANS", Symbol(actor), Symbol("ALL")),
                    call("EQ", call("SQUARE", man), Literal(square)))
        predicate = Predicate(expr, f"one of {label} units occupies {square}")
    elif dimension == "both_achievement":
        first, second = (recipe(dimension, dimension, "ACHIEVE", event(side, "MOVE", piece))
                         for side in ("SELF", "OPP"))
        from chess_app.nlp.deterministic_profiles import paired
        return paired(first, second, dimension)
    else:
        raise ValueError(f"Unknown dimension: {dimension}")
    # The response is an obligation after the opponent's capture.
    return recipe(dimension, dimension, kind, predicate, response, n)


def grid():
    """Each grid entry varies only the named slots, including explicit factorials."""
    for action, piece in [*(("MOVE", p) for p in PIECES), *(("TAKE", p) for p in PIECES[:-1]),
                          *((e, "KNIGHT") for e in ("CAPTURE", "CHECK", "CASTLE", "EN_PASSANT", "PROMOTE"))]:
        for rule in ("FORBID", "ACHIEVE"):
            yield "actor", 1, {"event": action, "piece": piece, "rule": rule}, {"actor": SCOPES}
    for actor, piece in product(SCOPES, PIECES[:-1]):
        yield "piece_role", 2, {"actor": actor, "piece": piece}, {"role": ("mover", "captured")}
    for actor, piece in product(SCOPES, PIECES):
        yield "capture_pair", 2, {"actor": actor, "piece": piece}, {"captured": PIECES[:2]}
    for actor, action in product(SCOPES, ("CAPTURE", "CHECK", "CASTLE", "EN_PASSANT", "PROMOTE", "CHECKMATE")):
        if action != "CHECKMATE":
            yield "polarity", 1, {"actor": actor, "event": action}, {"rule": ("ACHIEVE", "FORBID")}
        elif actor == "SELF":
            yield "polarity", 1, {"actor": actor, "event": action, "rule": "AT_END"}, {}
    locations = [*(("FILE", x) for x in "ABCDEFGH"), *(("RANK", x) for x in range(1, 9)),
                 ("COLOR", "LIGHT"), ("COLOR", "DARK"), *(("square", x) for x in ("c3", "d4", "e5", "f6"))]
    for actor, location in product(SCOPES, locations):
        yield "endpoint", 1, {"actor": actor, "location": location}, {"endpoint": ("FROM", "TO")}
    for actor, axis in product(SCOPES, ("DELTA_FILE", "DELTA_RANK")):
        for values in ((1, 2), (3, 4)):
            yield "displacement", 1, {"actor": actor}, {"location": tuple((axis, v) for v in values)}
    for actor, piece in product(SCOPES, PIECES):
        yield "logic", 2, {"actor": actor, "piece": piece}, {"operator": ("AND", "OR")}
    for actor, action, n in product(SCOPES, ("CAPTURE", "CHECK", "MOVE"), (2, 3, 5)):
        yield "comparison", 3, {"actor": actor, "event": action, "n": n, "rule": "AT_END"}, {
            "operator": ("EQ", "GTE", "LTE")}
    for actor, piece in product(("SELF", "OPP"), ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "MINOR", "MAJOR", "PIECE")):
        yield "board", 3, {"actor": actor, "piece": piece, "rule": "AT_END"}, {
            "quantifier": ("EXISTS", "FORALL"), "state": ("attacked", "defended")}
    for actor, piece, n in product(SCOPES, PIECES, (5, 8, 12)):
        yield "deadline", 3, {"actor": actor, "piece": piece, "n": n}, {"rule": ("WITHIN", "WITHIN_AFTER")}
    for projection in ("FILE", "RANK"):
        yield "prior_actor", 3, {"projection": projection}, {"previous_actor": ("SELF", "OPP")}
    for actor, rule in product(SCOPES, ("FORBID", "ACHIEVE")):
        yield "move_group", 1, {"actor": actor, "rule": rule}, {"group": ("MINOR", "MAJOR")}
    for piece in PIECES:
        yield "both_achievement", 4, {"piece": piece}, {}
    for actor in SCOPES:
        for axis in ("file", "rank"):
            yield "motion", 1, {"actor": actor}, {"mode": (f"higher-{axis}", f"lower-{axis}")}
        for n in (1, 2, 3):
            yield "motion", 1, {"actor": actor, "mode": "distance", "n": n}, {}
    for actor in ("SELF", "OPP"):
        for squares in (("d4", "e5"), ("c3", "f6")):
            yield "occupancy", 3, {"actor": actor, "rule": "AT_END"}, {"square": squares}


def digest(value):
    return text_hash(json.dumps(value, sort_keys=True, ensure_ascii=False))


def polish_recipe(item):
    """Correct inherited wording locally, preserving the historical renderer."""
    def polish(text):
        text = re.sub(r"there have been ((?:at least|exactly) 1) plies",
                      r"there has been \1 ply", text)
        text = re.sub(r"on every (3th|4th) personal turn of you\b",
                      lambda match: f"on every {'third' if match[1] == '3th' else 'fourth'} turn of yours", text)
        text = text.replace("every 3th personal turn", "every third personal turn")
        text = re.sub(r"the players' (\w+) counts", r"the players' counts of \1", text)
        return text

    parameters = {key: polish(value) if isinstance(value, str) else value
                  for key, value in item.parameters.items()}
    return replace(item, wording=tuple(map(polish, item.wording)), parameters=parameters)


def complexity(ast, tier):
    def walk(node, depth=0):
        yield node, depth
        children = node.rules if isinstance(node, Challenge) else getattr(node, "args", ())
        for child in children:
            yield from walk(child, depth + 1)
    nodes = list(walk(ast))
    names = Counter(node.name if isinstance(node, FunctionCall) else node.kind
                    for node, _ in nodes if isinstance(node, (FunctionCall, Rule)))
    return {"tier": tier, "nodes": len(nodes), "depth": max(depth for _, depth in nodes),
            "rules": len(ast.rules), "quantifiers": sum(names[x] for x in ("EXISTS", "FORALL")),
            "history": sum(names[x] for x in ("PREVIOUS_TURN", "EVER_OCCURRED", "COUNT_EVENTS")),
            "temporal": sum(names[x] for x in ("WITHIN", "WITHIN_AFTER", "WHEN", "EACH_BLOCK", "BEFORE", "SEQUENCE"))}


def outcomes(ast, traces):
    results = []
    for trace, finish in traces:
        machine = compile_reward_machines(ast)
        for move in trace:
            machine.transition(move)
        if finish:
            machine.finalize(chess.WHITE, trace[-1])
        results.append(bool(machine.failed_rules))
    return results


def expanded_cases(rule):
    if rule.kind in {"FORBID", "ACHIEVE"} and "Literal(value=8)" in repr(rule) and "PAWN" in repr(rule):
        predicate = rule.args[0]
        board = chess.Board("4k3/P7/8/8/8/8/8/4K3 w - - 0 1")
        for position in (board, board.mirror()):
            for move in sorted(position.legal_moves, key=lambda move: move.uci()):
                if move.promotion:
                    hit = EvaluationContext(position, move, chess.WHITE)
                    if evaluate_expression(predicate, hit, validate=False):
                        miss = event_witness(predicate, False)
                        forbid = rule.kind == "FORBID"
                        return [("promotion transition", (hit,), not forbid, forbid),
                                ("nonmatching transition", (miss,), not forbid, not forbid)]
    if rule.kind == "AT_END":
        predicate = rule.args[0]
        if isinstance(predicate, FunctionCall) and predicate.name in {"EQ", "GTE", "LTE"}:
            left, right = predicate.args
            if isinstance(left, FunctionCall) and left.name == "COUNT_EVENTS":
                atom, = left.args
                hit = event_witness(atom, True)
                miss = event_witness(atom, False, chess.WHITE)
                threshold = right.value
                expected = {"EQ": lambda n: n == threshold, "GTE": lambda n: n >= threshold,
                            "LTE": lambda n: n <= threshold}[predicate.name]
                return [(f"count {n}", (with_index(miss, 2*n+1, tuple(
                    with_index(hit, 2*i+(1 if hit.actor == chess.WHITE else 2)) for i in range(n))),),
                         True, not expected(n)) for n in range(threshold-1, threshold+2)]
    return fixture_cases(rule)


def verify_contrast(dimension, shared, variants, asts):
    """Rebuild each member from shared slots and compare common fixture outcomes."""
    if not 2 <= len(asts) <= 4 or len(variants) != len(asts):
        raise ValueError("contrast must contain two to four targets")
    if (any(set(delta) != set(variants[0]) or set(shared) & set(delta) for delta in variants)
            or len({digest(delta) for delta in variants}) != len(variants)):
        raise ValueError("contrast slots are inconsistent")
    if any(ast != Challenge(render(dimension, shared | delta).rules) for ast, delta in zip(asts, variants)):
        raise ValueError("contrast target differs from typed profile")
    if len({grammar_identity(challenge_text(ast)) for ast in asts}) != len(asts):
        raise ValueError("duplicate contrast targets")
    traces = [(trace, finish) for ast in asts for _, trace, finish, _ in expanded_cases(ast.rules[0])]
    signatures = [outcomes(ast, traces) for ast in asts]
    return [{"members": [i, j], "distinguishing_trace": next((k for k, pair in enumerate(
        zip(signatures[i], signatures[j])) if pair[0] != pair[1]), None)}
            for i in range(len(asts)) for j in range(i+1, len(asts))]


def generate_expanded(snapshot, inventory, native, aware, *, seed, run_id, config):
    allowed = {"tiers", "target_quotas", "contrast_quotas", "wordings", "priority_profiles", "polish_inherited_wording"}
    if set(config) - allowed:
        raise ValueError("Unknown expanded configuration option")
    tiers = set(config.get("tiers", [1, 2, 3, 4]))
    quotas = config.get("target_quotas", {})
    contrasts = config.get("contrast_quotas", {})
    wording_count = config.get("wordings", 2)
    priority = config.get("priority_profiles", [])
    if not tiers or not tiers <= {1, 2, 3, 4} or wording_count not in (1, 2):
        raise ValueError("Choose tiers 1–4 and one or two wordings")
    if not run_id or any(type(n) is not int or n < 0 for n in (*quotas.values(), *contrasts.values())):
        raise ValueError("Run ID and nonnegative integer quotas required")
    key_for = holdout_key_builder(snapshot)
    holdouts = set()
    holdout_sizes = {}
    for name, rows in registry_holdout_rows(snapshot):
        holdout_sizes[name] = len(rows)
        for row in rows:
            holdouts.update(key_for(row))
    occupied = set()
    words = {normalized_wording(row["text"]) for row in snapshot.text_variants}
    for row in (*snapshot.annotations, *inventory):
        grammar = row.get("canonical_grammar") or row.get("grammar")
        if grammar:
            try:
                occupied.add(grammar_identity(grammar))
            except ValueError:
                pass
        if row.get("text"):
            words.add(normalized_wording(row["text"]))
    initial_occupied = occupied.copy()
    rng = random.Random(seed)
    pools = defaultdict(list)
    for dimension, tier, shared, varied in grid():
        deltas = [dict(zip(varied, values)) for values in product(*varied.values())]
        items = [render(dimension, shared | delta) for delta in deltas]
        if tier in tiers:
            pools[dimension].append((tier, shared, deltas, items))
    for item in profiles():
        tier = 4 if len(item.rules) > 1 else 3
        if tier in tiers:
            if config.get("polish_inherited_wording"):
                item = polish_recipe(item)
            pools[item.family].append((tier, item.parameters, [{}], [item]))
    if (set(quotas) | set(contrasts) | set(priority)) - pools.keys():
        raise ValueError("Unknown profile or profile excluded by tier selection")
    accepted, rejected, families = [], [], []
    counts = Counter()
    gross = Counter()

    def candidate(item, tier, text):
        ast = Challenge(item.rules)
        grammar = challenge_text(ast)
        eid = "det:" + digest([VERSION, grammar, text])[:24]
        target = TranslationResult("translated", (grammar,)).to_dict()
        overlap = key_for({"example_id": eid, "group_id": eid, "text": text, "target": target}) & holdouts
        identity = grammar_identity(grammar)
        eligibility = measure(grammar, native, aware)
        row = {"example_id": eid, "grammar": grammar, "normalized_grammar": grammar,
               "grammar_sha256": text_hash(grammar), "text": text, "text_sha256": text_hash(text),
               "family": item.family, "profile_id": item.profile, "template_id": item.profile,
               "template_version": VERSION, "generator_version": VERSION, "seed": seed, "run_id": run_id,
               "generation_method": "synthetic_template", "source": None, "parent_example_id": None,
               "human_reviewed": False, "review_status": "machine_checked", "scope": "PROFILE",
               "parameters": item.parameters, "complexity": complexity(ast, tier), **eligibility,
               "holdout_clear": not overlap, "new_semantic_target": identity not in occupied,
               "registry_eligible": eligibility["serialized_bytes"] <= 512}
        reason = None
        if overlap:
            reason = "active evaluation overlap"
        elif normalized_wording(text) in words:
            reason = "duplicate normalized wording"
        elif identity in occupied:
            reason = "existing normalized grammar" if identity in initial_occupied else "generated normalized grammar"
        elif max(row["native_tokens"], row["grammar_aware_tokens"]) > 384:
            reason = "NLP token budget"
        else:
            try:
                row["behavioral_fixtures"] = behavioral_checks(validate_challenge(parse_challenge(grammar)), expanded_cases)
            except ValueError as error:
                reason = f"validation: {error}"
        return identity, row, reason

    def commit(identity, row, item):
        occupied.add(identity)
        words.add(normalized_wording(row["text"]))
        accepted.append(row)
        counts[item.family] += 1
        if wording_count == 2 and len(item.rules) == 1 and item.rules[0].kind in {"FORBID", "ACHIEVE", "AT_END"}:
            frame = {"FORBID": "The challenge fails on any move where ",
                     "ACHIEVE": "There must be at least one move after which ",
                     "AT_END": "Your final winning move must leave this true: "}[item.rules[0].kind]
            if config.get("polish_inherited_wording") and item.rules[0].kind == "ACHIEVE":
                frame = "At least one completed move must satisfy this condition: "
            text = frame + item.parameters["predicate"] + "."
            if normalized_wording(text) not in words and not key_for({
                "text": text, "group_id": row["example_id"],
                "target": TranslationResult("translated", (row["grammar"],)).to_dict(),
                "parent_example_id": row["example_id"],
            }) & holdouts:
                words.add(normalized_wording(text))
                accepted.append(dict(row, text=text, text_sha256=text_hash(text),
                                     example_id="det:" + digest([VERSION, row["grammar"], text])[:24],
                                     parent_example_id=row["example_id"], new_semantic_target=False))

    order = dict.fromkeys([*priority, *sorted(pools)])
    for dimension in order:
        groups = pools[dimension]
        rng.shuffle(groups)
        goal = quotas.get(dimension, 0)
        family_goal = contrasts.get(dimension, 0)
        deferred = []
        for tier, shared, deltas, items in groups:
            if counts[dimension] >= goal:
                break
            checked = [candidate(item, tier, " ".join(item.wording)) for item in items]
            gross[dimension] += len(checked)
            for _, row, reason in checked:
                if reason:
                    rejected.append(dict(row, reason=reason))
            if (family_goal and len(items) > 1 and counts[dimension] + len(items) <= goal
                    and all(reason is None for _, _, reason in checked)):
                family_id = "contrast:" + digest([VERSION, dimension, shared, sorted(map(digest, deltas))])[:24]
                try:
                    evidence = verify_contrast(dimension, shared, deltas, [Challenge(item.rules) for item in items])
                except ValueError as error:
                    rejected.extend(dict(row, reason=f"contrast: {error}") for _, row, _ in checked)
                    continue
                if all(pair["distinguishing_trace"] is not None for pair in evidence):
                    family_goal -= 1
                    members = [row["example_id"] for _, row, _ in checked]
                    families.append({"family_id": family_id, "dimension": dimension, "shared": shared,
                                     "members": members, "variants": deltas, "behavior": evidence})
                    for (identity, row, _), delta, item in zip(checked, deltas, items):
                        commit(identity, dict(row, contrast_family_id=family_id, varied_parameters=delta), item)
                    continue
                rejected.extend(dict(row, reason="contrast lacks a distinguishing local trace")
                                for _, row, _ in checked)
            if family_goal:
                deferred.extend(zip(checked, items))
                continue
            for (identity, row, reason), item in zip(checked, items):
                if (reason is None and identity not in occupied
                        and normalized_wording(row["text"]) not in words and counts[dimension] < goal):
                    commit(identity, row, item)
        for (identity, row, reason), item in deferred:
            if (reason is None and identity not in occupied
                    and normalized_wording(row["text"]) not in words and counts[dimension] < goal):
                commit(identity, row, item)
    return {"schema": "deterministic-batch-v1", "examples": accepted, "rejected": rejected,
            "contrast_families": families, "report": {"seed": seed, "run_id": run_id, "config": config,
            "generator_version": VERSION, "holdouts": holdout_sizes, "gross_attempts": dict(gross),
            "net_targets": dict(counts), "wordings": len(accepted), "families": len(families),
            "nlp_only_wordings": sum(not row["registry_eligible"] for row in accepted),
            "rejections": dict(Counter(row["reason"] for row in rejected))}}
