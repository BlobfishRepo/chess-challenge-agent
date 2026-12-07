"""Additional families for the compositional capacity investigation."""

import random

from chess_app.grammar import Challenge, Literal, Rule, Symbol
from chess_app.nlp.compositional import combine, geometry, requirement as paired_requirement, scoped
from chess_app.nlp.synthetic import Condition, _call, _render_rule

VERSION = "compositional-synthesis-final-v1"
PIECES = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN")
T = Symbol("T")

# Preview limits are independent of the number of candidates investigated.
FAMILIES = {
    "predicates": {"piece_roles": 100, "movement": 100, "event_board": 100, "material": 100,
                   "negation": 100, "three_way": 100},
    "quantification": {"nested_relationship": 56, "nested_mixed_quantifiers": 56,
                       "independent_quantifiers": 56, "quantified_event": 56,
                       "quantified_deadline": 56, "quantified_geometry": 55,
                       "quantified_current_piece": 55, "quantified_history": 55,
                       "quantified_final": 55},
    "history": {"previous_piece": 40, "previous_event": 40, "occurrence": 40, "event_count": 40,
                "BEFORE": 40, "SEQUENCE": 40, "WHEN": 40, "WITHIN": 40,
                "WITHIN_AFTER": 40, "EACH_BLOCK": 40},
    "compound": {"final_and_achievement": 24, "deadline_and_restriction": 24,
                 "multiple_restrictions": 23, "multiple_achievements": 23,
                 "mixed_actor_restrictions": 23, "history_and_event": 23,
                 "quantified_and_event": 23, "quantified_and_history": 23,
                 "final_and_restriction": 23, "final_and_temporal": 23,
                 "multiple_temporal": 23, "three_rules": 23,
                 "four_rules": 23},
    "fundamental": {"special_events": 200},
}
CAPACITY_GOALS = dict(zip(FAMILIES, (600, 500, 400, 300, 200)))


def requirement(kind, item):
    ast, description, _ = paired_requirement(kind, item)
    return ast, description, None


def condition(name, args, text):
    return Condition(_call(name, *args), text, name)


def event(name, turn=T, subject="the move"):
    wording = {"CAPTURE": "captures", "CHECK": "gives check", "CASTLE": "is castling",
               "EN_PASSANT": "captures en passant", "CHECKMATE": "delivers checkmate"}
    return condition(name, (turn,), f"{subject} {wording[name]}")


def negate(item):
    return condition("NOT", (item.expression,), f"it is false that ({item.wording})")


def piece_role(piece, *, captured=False, turn=T, subject="the move"):
    role = _call("CAPTURED_TYPE", turn) if captured else _call("TYPE", _call("MAN", turn))
    verb = "captures a" if captured else "moves a"
    return condition("EQ", (role, Symbol(piece)), f"{subject} {verb} {piece.lower()}")


def capture(piece):
    return combine("AND", event("CAPTURE"), piece_role(piece, captured=True))


def material(piece, comparison):
    own = _call("COUNT_MANS", Symbol("SELF"), Symbol(piece))
    opp = _call("COUNT_MANS", Symbol("OPP"), Symbol(piece))
    return condition(comparison, (own, opp), f"after the move, you have "
                     f"{'more' if comparison == 'GT' else 'fewer'} surviving {piece.lower()}s than your opponent")


def collection(owner, piece):
    return _call("MANS", Symbol(owner), Symbol(piece))


def quantifier(kind, var, owner, piece, body):
    owner_name = "you" if owner == "SELF" else "your opponent"
    if kind == "EXISTS":
        prefix = f"there is at least one surviving {piece.lower()} ({var.name}) belonging to {owner_name} such that"
        return condition(kind, (var, collection(owner, piece), body.expression), f"{prefix} {body.wording}")
    expression = _call(kind, var, collection(owner, piece), body.expression)
    present = _call("GT", _call("COUNT_MANS", Symbol(owner), Symbol(piece)), Literal(0))
    text = (f"{owner_name} {'have' if owner == 'SELF' else 'has'} at least one surviving {piece.lower()}, "
            f"and for each such {piece.lower()} ({var.name}), {body.wording}")
    return condition("AND", (present, expression), text)


def related(rng):
    outer, inner = Symbol("m"), Symbol("n")
    first, second = rng.sample(PIECES, 2)
    owner = rng.choice(("SELF", "OPP"))
    limit = rng.randint(1, 3)
    distance = _call("DISTANCE", _call("SQUARE", outer), _call("SQUARE", inner))
    near = condition("LTE", (distance, Literal(limit)),
                     f"m and n are at most {limit} king steps apart")
    nested = quantifier("EXISTS", inner, owner, second, near)
    return quantifier(rng.choice(("EXISTS", "FORALL")), outer, "SELF", first, nested)


def quantified_relation(rng, *, mixed=False, geometry=False, current=False):
    """Build nested relationships in which every introduced variable is used."""
    outer, inner = Symbol("m"), Symbol("n")
    first, second = rng.sample(PIECES, 2)
    outer_kind = rng.choice(("EXISTS", "FORALL"))
    inner_kind = rng.choice(("EXISTS", "FORALL")) if mixed else outer_kind
    if geometry:
        axis = rng.choice(("FILE", "RANK", "COLOR"))
        relation = condition("EQ", (_call(axis, _call("SQUARE", outer)),
                                    _call(axis, _call("SQUARE", inner))),
                             f"m and n occupy the same {axis.lower()}")
    else:
        comparison, limit = rng.choice(("LTE", "GT")), rng.randint(1, 3)
        relation = condition(comparison,
            (_call("DISTANCE", _call("SQUARE", outer), _call("SQUARE", inner)), Literal(limit)),
            f"m and n are {'at most' if comparison == 'LTE' else 'more than'} {limit} king steps apart")
    if current:
        relation = combine("AND", relation, condition(
            "EQ", (_call("FILE", _call("TO", T)), _call("FILE", _call("SQUARE", outer))),
            "the current destination shares a file with m"))
    inner_q = quantifier(inner_kind, inner, "OPP", second, relation)
    return quantifier(outer_kind, outer, "SELF", first, inner_q)


def compound(*results):
    return (Challenge(tuple(rule for result in results for rule in result[0].rules)),
            " ".join(result[1] for result in results), None)


def guarded_history(rng, *, compare_piece):
    owner = rng.choice(("SELF", "OPP"))
    subject = "your previous move" if owner == "SELF" else "your opponent's previous move"
    prior = _call("PREVIOUS_TURN", T, Symbol(owner))
    defined = condition("DEFINED", (prior,), f"{subject} exists")
    if compare_piece:
        historical = _call("TYPE", _call("MAN", prior))
        current = _call("TYPE", _call("MAN", T))
        test = condition(rng.choice(("EQ", "NEQ")), (current, historical), "")
        relation = "same" if test.recipe == "EQ" else "different"
        test = Condition(test.expression, f"the current move uses a {relation} piece type compared with {subject}",
                         test.recipe)
    else:
        test = event(rng.choice(("CAPTURE", "CHECK", "CASTLE", "EN_PASSANT")), prior, subject)
    return combine("AND", defined, test)


def temporal(kind, conditions, n=0):
    args = tuple(item.expression for item in conditions)
    if kind in {"WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}:
        args = (Literal(n), *args)
    if kind == "EACH_BLOCK":
        args = (args[0], Rule("ACHIEVE", args[1:]))
    rule = Rule(kind, args)
    wording = _render_rule(rule, conditions, 0)
    if kind == "AT_END":
        wording = f"You must win, and the final board position must satisfy this condition: {conditions[0].wording}."
    if kind == "SEQUENCE":
        wording = ("All of these milestones are required, on separate plies and in this order. "
                   "Unrelated moves are allowed. A later milestone must not occur before its turn in the sequence. "
                   + " Then ".join(f"({item.wording})" for item in conditions) + ".")
    return Challenge((rule,)), wording, None


def generate(rng, family):
    piece, other = rng.sample(PIECES, 2)
    actor = rng.choice(("SELF", "OPP"))
    kind = rng.choice(("FORBID", "ACHIEVE"))
    moving = piece_role(piece)
    captured = capture(other)
    check = event("CHECK")
    spatial = geometry(rng, T)
    if family == "piece_roles":
        item = combine("AND", moving, captured)
    elif family == "movement":
        distance = rng.randint(1, 4)
        step = condition("GT", (_call("DISTANCE", _call("FROM", T), _call("TO", T)), Literal(distance)),
                         f"the move covers more than {distance} king steps")
        item = combine("AND", moving, rng.choice((spatial, step)))
    elif family == "event_board":
        item = combine("AND", rng.choice((captured, check)), material(piece, "GT"))
    elif family == "material":
        item = material(piece, rng.choice(("LT", "GT")))
    elif family == "negation":
        item = combine("AND", moving, negate(rng.choice((event("CAPTURE"), combine("OR", check, captured)))))
    elif family == "three_way":
        item = combine("AND", moving, rng.choice((check, event("CAPTURE"))), spatial)
    elif family in {"nested_relationship", "nested_mixed_quantifiers", "independent_quantifiers",
                    "quantified_event", "quantified_deadline", "quantified_geometry",
                    "quantified_current_piece", "quantified_history", "quantified_final"}:
        if family == "nested_relationship":
            return requirement(kind, scoped(actor, related(rng)))
        if family in {"nested_mixed_quantifiers", "quantified_geometry", "quantified_current_piece"}:
            item = quantified_relation(rng, mixed=family == "nested_mixed_quantifiers",
                                       geometry=family == "quantified_geometry",
                                       current=family == "quantified_current_piece")
            return requirement(kind, scoped(actor, item))
        q1 = quantifier("EXISTS", Symbol("m"), "SELF", piece,
                        condition("DEFENDED", (Symbol("m"),), "m is defended after the move"))
        if family == "independent_quantifiers":
            q2 = quantifier(rng.choice(("EXISTS", "FORALL")), Symbol("n"), "OPP", other,
                            condition("ATTACKED", (Symbol("n"),), "n is attacked after the move"))
            item = combine(rng.choice(("AND", "OR")), q1, q2)
        else:
            item = combine("AND", rng.choice((check, captured)), q1)
        if family == "quantified_deadline":
            return temporal("WITHIN", (scoped("SELF", item),), rng.randrange(10, 41, 2))
        if family == "quantified_history":
            item = combine("AND", q1, guarded_history(rng, compare_piece=False))
        if family == "quantified_final":
            return temporal("AT_END", (q1,))
    elif family in {"previous_piece", "previous_event"}:
        item = combine("AND", guarded_history(rng, compare_piece=family == "previous_piece"),
                       rng.choice((captured, check, moving)))
    elif family in {"occurrence", "event_count"}:
        counted = scoped(rng.choice(("SELF", "OPP")), capture(piece))
        if family == "occurrence":
            recorded = condition("EVER_OCCURRED", (counted.expression,),
                                 f"this event has occurred by the current ply, including it: ({counted.wording})")
        else:
            count = rng.randint(2, 5)
            recorded = condition("GTE", (_call("COUNT_EVENTS", counted.expression), Literal(count)),
                                 f"at least {count} plies through and including the current one satisfy ({counted.wording})")
        item = combine("AND", moving, rng.choice((recorded, negate(recorded))))
    elif family in {"BEFORE", "SEQUENCE", "WHEN", "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}:
        first = scoped("OPP" if family in {"WHEN", "WITHIN_AFTER"} else "SELF",
                       rng.choice((capture(piece), combine("AND", moving, check))))
        second = scoped("SELF", capture(other))
        if family in {"BEFORE", "SEQUENCE"}:
            # Distinct captured pieces make the milestones mutually exclusive on one ply.
            first = scoped("SELF", capture(piece))
        n = rng.randrange(4, 31, 2)
        return temporal(family, (second,) if family in {"WITHIN", "EACH_BLOCK"} else (first, second), n)
    elif family in {"final_and_achievement", "deadline_and_restriction", "multiple_restrictions",
                    "multiple_achievements", "mixed_actor_restrictions", "history_and_event",
                    "quantified_and_event", "quantified_and_history", "final_and_restriction",
                    "final_and_temporal", "multiple_temporal", "three_rules", "four_rules"}:
        safe = scoped("SELF", rng.choice((event("CASTLE"), combine("AND", moving, check), combine("AND", moving, captured))))
        achievement = scoped("SELF", capture(other))
        if family == "final_and_achievement":
            left = temporal("AT_END", (material(piece, "GT"),))
            right = requirement("ACHIEVE", achievement)
            results = (left, right)
        elif family == "deadline_and_restriction":
            results = (requirement("FORBID", safe), temporal("WITHIN", (achievement,), rng.randrange(8, 41, 2)))
        elif family == "multiple_restrictions":
            results = (requirement("FORBID", scoped("SELF", combine("AND", moving, event("CHECK")))),
                       requirement("FORBID", scoped("SELF", capture(other))))
        elif family == "multiple_achievements":
            results = (requirement("ACHIEVE", scoped("SELF", capture(piece))),
                       requirement("ACHIEVE", scoped("SELF", combine("AND", piece_role(other), event("CHECK")))))
        elif family == "mixed_actor_restrictions":
            results = (requirement("FORBID", scoped("SELF", combine("AND", moving, event("CHECK")))),
                       requirement("FORBID", scoped("OPP", capture(other))))
        elif family == "history_and_event":
            results = (requirement("ACHIEVE", scoped("SELF", guarded_history(rng, compare_piece=True))),
                       requirement("ACHIEVE", scoped("SELF", capture(other))))
        elif family in {"quantified_and_event", "quantified_and_history"}:
            q = scoped("SELF", quantified_relation(rng, mixed=True, geometry=True))
            other_condition = (scoped("SELF", capture(other)) if family == "quantified_and_event" else
                               scoped("SELF", guarded_history(rng, compare_piece=False)))
            results = (requirement("ACHIEVE", q), requirement("ACHIEVE", other_condition))
        elif family == "final_and_restriction":
            results = (temporal("AT_END", (material(piece, "GT"),)),
                       requirement("FORBID", scoped("SELF", combine("AND", moving, event("CHECK")))))
        elif family == "final_and_temporal":
            results = (temporal("AT_END", (material(piece, "GT"),)),
                       temporal("WITHIN", (achievement,), rng.randrange(10, 31, 2)))
        elif family == "multiple_temporal":
            results = (temporal("WITHIN", (scoped("SELF", capture(piece)),), rng.randrange(8, 17, 2)),
                       temporal("SEQUENCE", (scoped("SELF", capture(other)),
                                             scoped("SELF", combine("AND", piece_role(piece), event("CHECK"))))))
        elif family == "three_rules":
            return (Challenge((Rule("FORBID", (scoped("SELF", event("CASTLE")).expression,)),
                               Rule("ACHIEVE", (achievement.expression,)),
                               Rule("AT_END", (material(piece, "GT").expression,)))),
                    f"Never castle. Capture at least one {other.lower()}. Win with more surviving "
                    f"{piece.lower()}s than your opponent.", None)
        else:
            results = (requirement("FORBID", scoped("SELF", event("CASTLE"))),
                       requirement("ACHIEVE", scoped("SELF", capture(piece))),
                       temporal("WITHIN", (scoped("SELF", capture(other)),), rng.randrange(10, 25, 2)),
                       temporal("AT_END", (material(piece, "GT"),)))
        return compound(*results)
    else:
        special = rng.choice(("CASTLE", "EN_PASSANT", "CHECKMATE"))
        item = event(special)
        if rng.random() < .8:
            item = combine("AND", item, spatial)
        elif actor == "SELF":
            ast, controlled, _ = requirement(kind, scoped(actor, item))
            action = {"CASTLE": "castle", "EN_PASSANT": "capture en passant",
                      "CHECKMATE": "deliver checkmate"}[special]
            natural = f"Never {action}." if kind == "FORBID" else f"You must {action} at least once."
            return ast, controlled, natural
    return requirement(kind, scoped(actor, item))


def sample_families(seed, budget):
    rng = random.Random(seed)
    for attempt in range(1, budget + 1):
        for category, families in FAMILIES.items():
            for family in families:
                yield category, family, attempt, generate(rng, family)
