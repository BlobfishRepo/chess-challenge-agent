"""Controlled rendering and conservative quality observations for synthesis ASTs."""

from chess_app.grammar import FunctionCall, Literal, Rule, Symbol


FORMATS = {
    "EQ": "{} equals {}", "NEQ": "{} differs from {}", "GT": "{} exceeds {}",
    "GTE": "{} is at least {}", "LT": "{} is below {}", "LTE": "{} is at most {}",
    "NOT": "not {}", "ACTOR": "actor of {}", "CAPTURE": "{} captures",
    "CAPTURED_TYPE": "captured piece type of {}", "MAN": "moving piece of {}",
    "TYPE": "type of {}", "CASTLE": "{} castles", "CHECK": "{} gives check",
    "CHECKMATE": "{} delivers checkmate", "EN_PASSANT": "{} captures en passant",
    "FROM": "origin of {}", "TO": "destination of {}", "COLOR": "square color of {}",
    "FILE": "file of {}", "RANK": "rank of {}", "SQUARE": "square of {}",
    "PREVIOUS_TURN": "last move by {} before {}", "DEFINED": "{} exists",
    "COUNT_EVENTS": "number of plies through this one satisfying {}",
    "EVER_OCCURRED": "some ply through this one satisfies {}",
    "DISTANCE": "distance in king steps between {} and {}",
    "DEFENDED": "{} is defended", "ATTACKED": "{} is attacked",
    "COUNT_MANS": "surviving piece count for {}, type {}",
    "MANS": "surviving pieces of {}, type {}",
    "TURN_NUMBER": "global ply number of {}", "PLAYER_TURN_NUMBER": "actor's personal move number of {}",
}
RULES = {
    "ACHIEVE": "Require at least one ply satisfying {}",
    "FORBID": "Forbid every ply satisfying {}",
    "AT_END": "On the final winning move require {}",
    "BEFORE": "Whenever {} occurs, {}",
    "WHEN": "After each trigger {}, require {} on your next move",
    "WITHIN": "By global ply {} inclusive require {} at least once",
    "WITHIN_AFTER": "Within {} plies after each trigger {}, require {} on a later ply",
    "EACH_BLOCK": "In each complete non-overlapping block of {} global plies: {}",
}


def expression(node):
    if isinstance(node, Symbol):
        return {"T": "this move", "SELF": "you", "OPP": "your opponent",
                "LIGHT": "light", "DARK": "dark"}.get(node.name, node.name)
    if isinstance(node, Literal):
        return str(node.value)
    if not isinstance(node, FunctionCall):
        raise ValueError(f"Unsupported controlled expression: {node!r}")
    name = node.name
    args = [expression(arg) for arg in node.args]
    if name in {"AND", "OR"}:
        text = f" {name.lower()} ".join(args)
    elif name in {"EXISTS", "FORALL"}:
        binder, collection, body = args
        text = (f"some {binder} among {collection} satisfies {body}" if name == "EXISTS" else
                f"every {binder} among {collection} satisfies {body}, including when the collection is empty")
    elif name == "PREVIOUS_TURN":
        text = FORMATS[name].format(*reversed(args))
    elif name in FORMATS:
        text = FORMATS[name].format(*args)
    else:
        raise ValueError(f"Unsupported controlled expression: {name}")
    return f"({text})"


def render_rule(rule):
    args = [render_rule(arg) if isinstance(arg, Rule) else expression(arg) for arg in rule.args]
    if rule.kind == "SEQUENCE":
        return "Require these milestones on distinct plies in order, with no later milestone early: " + " then ".join(args)
    if rule.kind == "BEFORE":
        return f"If {args[1]} occurs, {args[0]} must have occurred on a strictly earlier ply"
    if rule.kind not in RULES:
        raise ValueError(f"Unsupported controlled rule: {rule.kind}")
    return RULES[rule.kind].format(*args)


def render(ast):
    return "Win. Evaluate board predicates after the referenced move. " + ". ".join(map(render_rule, ast.rules)) + "."


def quality_flags(ast):
    flags = set()

    def visit(node, fixed):
        if not isinstance(node, FunctionCall):
            return
        if node.name in {"EXISTS", "FORALL"}:
            binder, collection, body = node.args
            spec = collection.args[1] if isinstance(collection, FunctionCall) and collection.name == "MANS" else None
            fixed = fixed | {binder: getattr(spec, "name", None) in
                             {"PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "KING"}}
            if not mentions(body, binder):
                flags.add("unused_binder")
            visit(body, fixed)
            return
        if node.name == "TYPE" and fixed.get(node.args[0]):
            flags.add("fixed_bound_piece_type")
        if node.name in {"EQ", "NEQ", "LT", "LTE", "GT", "GTE"} and node.args[0] == node.args[1]:
            flags.add("self_comparison_review_for_undefined")
        if node.name in {"AND", "OR"} and len(set(node.args)) < len(node.args):
            flags.add("duplicate_predicate")
        for arg in node.args:
            visit(arg, fixed)

    def mentions(node, binder):
        if node == binder:
            return True
        if isinstance(node, FunctionCall) and node.name in {"EXISTS", "FORALL"} and node.args[0] == binder:
            return mentions(node.args[1], binder)
        return any(mentions(arg, binder) for arg in getattr(node, "args", ()))

    if len(set(ast.rules)) < len(ast.rules):
        flags.add("duplicate_rule")
    for rule in ast.rules:
        for arg in rule.args:
            for expr in arg.args if isinstance(arg, Rule) else (arg,):
                visit(expr, {})
    return sorted(flags)
