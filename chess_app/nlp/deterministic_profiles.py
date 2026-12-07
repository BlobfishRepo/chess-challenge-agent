"""Quota-driven Generic Core profiles. This path is independent of legacy sampling."""
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from functools import lru_cache
import random
import re
import unicodedata

import chess

from chess_app.grammar import (
    Challenge, FunctionCall, Literal, Rule, Symbol, challenge_text,
    compile_reward_machines, parse_challenge, validate_challenge,
)
from chess_app.grammar.evaluator import EvaluationContext, evaluate_expression
from chess_app.nlp.contracts import text_hash


VERSION = "generic-core-profiles-v1"
QUOTAS = {
    "quantified_board": (18, 4), "triggered_deadline": (15, 4),
    "recurring_block": (13, 3), "ordered_milestone": (12, 3),
    "cumulative_count": (15, 4), "prerequisite": (10, 3),
    "conditional_response": (12, 3), "opening_objective": (10, 2),
    "terminal_comparison": (10, 2), "history_periodic": (10, 2),
}


def call(name, *args):
    return FunctionCall(name, tuple(args))


T = Symbol("T")
SELF = Symbol("SELF")
OPP = Symbol("OPP")


@dataclass(frozen=True)
class Predicate:
    expr: object
    text: str


@dataclass(frozen=True)
class Recipe:
    family: str
    profile: str
    rules: tuple
    wording: tuple
    parameters: dict
    seed_refs: tuple = ()


def event(actor, kind, piece=None):
    subject = {"SELF": "you", "OPP": "your opponent", "BOTH": "either player"}[actor]
    actions = {"CAPTURE": "makes a capture", "CHECK": "gives check",
               "CASTLE": "castles", "EN_PASSANT": "captures en passant"}
    if kind == "MOVE":
        atom = call("EQ", call("TYPE", call("MAN", T)), Symbol(piece))
        action = f"moves a {piece.lower()}"
    elif kind == "TAKE":
        atom = call("AND", call("CAPTURE", T),
                    call("EQ", call("CAPTURED_TYPE", T), Symbol(piece)))
        action = f"captures a {piece.lower()}"
    else:
        atom, action = call(kind, T), actions[kind]
    if actor != "BOTH":
        atom = call("AND", call("EQ", call("ACTOR", T), Symbol(actor)), atom)
    if actor == "SELF":
        verb, rest = action.split(" ", 1) if " " in action else (action, "")
        action = f"{verb.removesuffix('s')} {rest}".strip()
    return Predicate(atom, f"{subject} {action}")


def board(owner, piece, quantifier, state):
    man = Symbol("m")
    square = call("SQUARE", man)
    conditions = {
        "attacked": call("ATTACKED", man),
        "defended": call("DEFENDED", man),
        "undefended": call("NOT", call("DEFENDED", man)),
        "on a light square": call("EQ", call("COLOR", square), Symbol("LIGHT")),
        "on a dark square": call("EQ", call("COLOR", square), Symbol("DARK")),
        "attacked and defended": call("AND", call("ATTACKED", man), call("DEFENDED", man)),
    }
    types = {"ALL": "units", "PIECE": "non-pawn pieces", "MINOR": "minor pieces",
             "MAJOR": "major pieces"}
    units = types.get(piece, piece.lower() + "s")
    side = "your" if owner == "SELF" else "your opponent's"
    if quantifier == "EXISTS":
        wording = f"at least one of {side} {units} is {state}"
    else:
        wording = f"all of {side} {units} are {state} (also true if there are none)"
    return Predicate(call(quantifier, man, call("MANS", Symbol(owner), Symbol(piece)),
                          conditions[state]), wording)


def count(predicate, n, operator="GTE"):
    phrase = "at least" if operator == "GTE" else "exactly"
    return Predicate(call(operator, call("COUNT_EVENTS", predicate.expr), Literal(n)),
                     f"there have been {phrase} {n} plies on which {predicate.text}")


def recipe(family, profile, kind, a, b=None, n=None, *, seeds=()):
    if kind in {"ACHIEVE", "AT_END"}:
        rule = Rule(kind, (a.expr,))
        wording = (f"At least once, a move must end with this condition: {a.text}."
                   if kind == "ACHIEVE" else f"When you win, this must be true: {a.text}.")
    elif kind == "WITHIN":
        rule = Rule(kind, (Literal(n), a.expr))
        wording = f"Within the first {n} plies, this must happen: {a.text}."
    elif kind == "EACH_BLOCK":
        rule = Rule(kind, (Literal(n), Rule("ACHIEVE", (a.expr,))))
        wording = (f"In each complete non-overlapping block of {n} plies, this must be true "
                   f"at least once: {a.text}. Ignore an incomplete final block.")
    elif kind == "WHEN":
        rule = Rule(kind, (a.expr, b.expr))
        wording = (f"Whenever {a.text}, on your next turn this must be true: {b.text}. "
                   "The triggering move cannot count, and ending with a response still due fails.")
    elif kind == "WITHIN_AFTER":
        rule = Rule(kind, (Literal(n), a.expr, b.expr))
        wording = (f"Whenever {a.text}, within the next {n} plies this must be true: "
                   f"{b.text}. The trigger ply does not count, and ending with a response still due fails.")
    elif kind == "BEFORE":
        rule = Rule(kind, (a.expr, b.expr))
        wording = f"If {b.text}, it must be on a strictly later ply than one on which {a.text}."
    elif kind == "SEQUENCE":
        rule = Rule(kind, tuple(x.expr for x in (a, *b)))
        labels = "; then ".join(x.text for x in (a, *b))
        wording = (f"Complete these milestones in order on distinct plies: {labels}. "
                   "A later outstanding milestone cannot occur ahead of schedule.")
    elif kind == "FORBID":
        rule = Rule(kind, (a.expr,))
        wording = f"You lose if this occurs: {a.text}."
    else:
        raise ValueError(kind)
    return Recipe(family, profile, (rule,), (wording,),
                  {"rule": kind, "predicate": a.text, "response": (
                      [x.text for x in b] if isinstance(b, tuple) else b.text if b else None),
                   "plies": n}, seeds)


def paired(left, right, label):
    return Recipe(left.family, label, left.rules + right.rules, left.wording + right.wording,
                  {"components": [left.parameters, right.parameters]},
                  tuple(dict.fromkeys(left.seed_refs + right.seed_refs)))


def profiles():
    """Enumerate explicitly compatible recipes and small structural parameter grids."""
    E, B = event, board
    scopes = ("SELF", "OPP")
    own_check, other_check = E("SELF", "CHECK"), E("OPP", "CHECK")
    own_castle, other_castle = E("SELF", "CASTLE"), E("OPP", "CASTLE")
    own_capture, other_capture = E("SELF", "CAPTURE"), E("OPP", "CAPTURE")
    special = [own_castle, other_castle, E("SELF", "EN_PASSANT"), E("OPP", "EN_PASSANT")]
    moves = [E("SELF", "MOVE", p) for p in ("KING", "KNIGHT", "BISHOP", "ROOK", "QUEEN", "PAWN")]
    states = [
        B("SELF", "MINOR", "FORALL", "defended"), B("OPP", "MAJOR", "FORALL", "undefended"),
        B("SELF", "PIECE", "EXISTS", "attacked and defended"), B("OPP", "QUEEN", "EXISTS", "defended"),
        B("SELF", "ALL", "FORALL", "on a dark square"), B("OPP", "KING", "EXISTS", "on a light square"),
        B("OPP", "MINOR", "EXISTS", "attacked"), B("SELF", "ROOK", "FORALL", "on a light square"),
    ]
    for i, a in enumerate(states):
        for kind in ("ACHIEVE", "AT_END", "WITHIN"):
            if i == 4 and kind == "WITHIN":
                continue  # Avoid requiring every surviving unit on one color in the opening.
            yield recipe("quantified_board", f"quantified-{kind.lower()}", kind, a, n=18, seeds=("B7", "B8"))
        if i not in (4,):
            left = recipe("quantified_board", "board-achieve", "ACHIEVE", a, seeds=("B7", "B8"))
            right = recipe("quantified_board", "board-castle", "ACHIEVE", special[i % 2])
            yield paired(left, right, "board-milestone-and-castling")
    contexts = [other_capture, other_check, other_castle, E("OPP", "MOVE", "KING"),
                E("OPP", "TAKE", "PAWN"), E("SELF", "TAKE", "BISHOP")]
    for i, a in enumerate(contexts):
        for j, b in enumerate((moves[i % 6], own_capture, states[(i + 2) % len(states)])):
            left = recipe("triggered_deadline", "deadline-board" if j == 2 else "deadline-event",
                          "WITHIN_AFTER", a, b, (4, 6, 8)[j], seeds=("B6", "B12", "B13"))
            yield left
            if j != 1:
                yield paired(left, recipe(left.family, "castling-goal", "ACHIEVE", own_castle),
                             "deadline-plus-castling")
    def either(left, right):
        return Predicate(call("OR", left.expr, right.expr), f"{left.text} or {right.text}")

    pawn = call("EQ", call("TYPE", call("MAN", T)), Symbol("PAWN"))
    promotion = Predicate(call("AND", pawn, call("OR", *(
        call("EQ", call("RANK", call("TO", T)), Literal(rank)) for rank in (1, 8)))),
        "either player promotes a pawn")
    mixed_specials = [either(a, promotion) for a in special]
    block_preds = [*states[:4], *mixed_specials, *moves[:4], E("BOTH", "CHECK"), E("BOTH", "CAPTURE")]
    for i, a in enumerate(block_preds):
        for n in (8 + 2*(i%4), 18):
            left = recipe("recurring_block", "block-board" if i < 4 else "block-special" if i < 8
                          else "block-move", "EACH_BLOCK", a, n=n, seeds=("A3", "C2", "C7"))
            yield left
        if i not in (4, 5):
            yield paired(left, recipe(left.family, "require-castle", "ACHIEVE", own_castle),
                         "recurring-condition-plus-castling")
    for i, a in enumerate(special):
        for j in range(4):
            b = moves[j]
            c = E("OPP", "MOVE", ("PAWN", "KNIGHT", "KING", "ROOK")[(i+j)%4])
            left = recipe("ordered_milestone", "special-then-typed-milestones", "SEQUENCE", a,
                          (b, c), seeds=("B3", "B15"))
            yield left
            if j < 2:
                yield paired(left, recipe(left.family, "terminal-board", "AT_END", states[(i+j)%4]),
                             "ordered-milestones-and-terminal-board")
    counted = [*states[:4], *special[2:], own_check, other_capture, E("BOTH", "CAPTURE"),
               E("SELF", "TAKE", "PAWN"), E("OPP", "TAKE", "KNIGHT"), moves[5]]
    for i, a in enumerate(counted):
        n = 1 if a in special else 2 + i % 3
        for kind in ("AT_END", "ACHIEVE"):
            left = recipe("cumulative_count", "count-board-states" if i < 4 else "count-typed-events",
                          kind, count(a, n, "EQ" if kind == "AT_END" else "GTE"), seeds=("A4", "A9", "A15"))
            yield left
        yield paired(left, recipe(left.family, "require-castle", "ACHIEVE", own_castle),
                     "historical-count-and-castling")
    for i, a in enumerate((own_castle, other_castle, own_capture, E("OPP", "TAKE", "PAWN"), moves[1])):
        for j, b in enumerate((other_check, moves[2], E("SELF", "TAKE", "ROOK"))):
            left = recipe("prerequisite", "typed-prerequisite", "BEFORE", a, b, seeds=("B11", "C3", "C4"))
            yield left
            if j < 2:
                yield paired(left, recipe(left.family, "require-guarded-event", "ACHIEVE", b),
                             "strict-prerequisite-plus-completion")
    safe = Predicate(call("NOT", call("ATTACKED", call("MAN", T))),
                     "the unit you moved is not attacked after the move")
    for actor_check, subject in ((own_check, "you give"), (other_check, "your opponent gives")):
        nonmating = Predicate(call("AND", actor_check.expr, call("NOT", call("CHECKMATE", T))),
                              f"{subject} a check that is not checkmate")
        yield recipe("conditional_response", "nonmating-check-response", "WHEN", nonmating,
                     moves[0], seeds=("B1",))
    for i, a in enumerate(contexts + [Predicate(
            call("AND", call("EQ", call("ACTOR", T), OPP), states[2].expr),
            f"your opponent moves and {states[2].text}")]):
        for j, b in enumerate((moves[(i+1)%6], safe, states[7-i])):
            left = recipe("conditional_response", ("next-typed-move", "next-safe-destination",
                          "next-quantified-board")[j], "WHEN", a, b, seeds=("B1", "B2", "B5", "B14"))
            yield left
            if j == 2:
                yield paired(left, recipe(left.family, "require-castle", "ACHIEVE", own_castle),
                             "conditional-board-response-and-castling")
    for i, a in enumerate([*special, *states[:4], *moves]):
        left = recipe("opening_objective", "opening-event" if i < 4 or i >= 8 else "opening-board",
                      "WITHIN", a, n=12+2*(i%4), seeds=("A10", "B4", "C5", "C6"))
        yield left
        if i < 4:
            yield paired(left, recipe(left.family, "opening-board", "WITHIN", states[(2+i)%4], n=24),
                         "opening-event-and-board-deadlines")
    for i, a in enumerate((moves[1], moves[3], own_castle, own_capture)):
        personal_turn = (3, 8, 9, 6)[i]
        predicate = Predicate(call("AND", a.expr,
                                   call("EQ", call("PLAYER_TURN_NUMBER", T), Literal(personal_turn))),
                              f"on your personal turn {personal_turn}, {a.text}")
        yield recipe("opening_objective", "exact-personal-turn", "ACHIEVE", predicate, seeds=("A10",))
    own_king = moves[0]
    def relative_rank(rank):
        parity = call("MOD", call("TURN_NUMBER", T), Literal(2))
        destination = call("RANK", call("TO", T))
        branches = (call("AND", call("EQ", parity, Literal(white)),
                         call("EQ", destination, Literal(r)))
                    for white, r in ((1, rank), (0, 9-rank)))
        return Predicate(call("AND", own_king.expr, call("OR", *branches)),
                         f"you move your king to the {rank}th rank from your side")
    for rank, limit in ((3, 10), (4, 16)):
        yield recipe("opening_objective", "color-relative-opening", "WITHIN",
                     relative_rank(rank), n=limit, seeds=("C6",))
    terminal_groups = ("PAWN", "MINOR", "MAJOR", "ROOK", "QUEEN", "ALL")
    for n, piece in enumerate(terminal_groups):
        a, b = (call("COUNT_MANS", s, Symbol(piece)) for s in (SELF, OPP))
        name = {"MINOR": "minor pieces", "MAJOR": "major pieces", "ALL": "units"}.get(piece, piece.lower()+"s")
        for comparison, word in (("GT", "more"), ("LT", "fewer"), ("EQ", "the same number of")):
            predicate = Predicate(call(comparison, a, b), f"you have {word} {name} than your opponent"
                                  if comparison != "EQ" else f"both players have the same number of {name}")
            left = recipe("terminal_comparison", "terminal-side-comparison", "AT_END", predicate)
            yield left
            if n < 4 and comparison != "EQ":
                yield paired(left, recipe(left.family, "terminal-attack", "AT_END", states[2]),
                             "terminal-material-and-attack")
        delta = call("SUB", a, b)
        for predicate, wording in (
            (call("LTE", call("ABS", delta), Literal(1)),
             f"the difference in the players' {name} counts is at most one"),
            (call("GT", delta, Literal(1)),
             f"you have at least two more {name} than your opponent"),
            (call("EQ", call("MOD", call("ADD", a, b), Literal(2)), Literal(0)),
             f"the total number of {name} on the board is even"),
        ):
            left = recipe("terminal_comparison", "terminal-arithmetic", "AT_END",
                          Predicate(predicate, wording))
            yield left
            if n < 3:
                yield paired(left, recipe(left.family, "terminal-attack", "AT_END", states[2]),
                             "terminal-arithmetic-and-attack")
    for actor in scopes:
        side = Symbol(actor)
        prior = call("PREVIOUS_TURN", T, side)
        subject = "you" if actor == "SELF" else "your opponent"
        for projection in ("FILE", "RANK"):
            for endpoint in ("TO", "FROM"):
                expression = call("AND", call("EQ", call("ACTOR", T), side), call("DEFINED", prior),
                                  call("EQ", call(projection, call(endpoint, T)),
                                       call(projection, call(endpoint, prior))))
                label = {"TO": "destination square", "FROM": "origin square"}[endpoint]
                yield recipe("history_periodic", "prior-origin-or-destination", "FORBID",
                             Predicate(expression, f"{subject} {'use' if actor == 'SELF' else 'uses'} a "
                                       f"{label} on the same {projection.lower()} as the {label} on "
                                       "that player's previous turn"), seeds=("A5", "A6", "C1"))
        for i, pred in enumerate(states[:4]):
            interval = 3 + i % 2
            guard = call("AND", call("EQ", call("ACTOR", T), side),
                         call("EQ", call("MOD", call("PLAYER_TURN_NUMBER", T), Literal(interval)),
                              Literal(0)), call("NOT", pred.expr))
            left = recipe("history_periodic", "periodic-personal-board", "FORBID",
                          Predicate(guard, f"on every {interval}th personal turn of {subject}, "
                                    f"it is false that {pred.text}"), seeds=("A2", "A12"))
            yield left
            yield paired(left, recipe(left.family, "require-castle", "ACHIEVE", own_castle),
                         "periodic-board-and-castling")


@lru_cache(maxsize=8192)
def grammar_identity(grammar):
    """Structural identity with commutative operands and scoped alpha-renaming."""
    def key(node, bindings):
        if isinstance(node, Symbol):
            return "s:" + bindings.get(node.name, node.name)
        if isinstance(node, Literal):
            return "l:" + repr(node.value)
        kind = node.kind if isinstance(node, Rule) else node.name
        if kind in {"EXISTS", "FORALL"}:
            name, collection, body = node.args
            return kind + "(" + key(collection, bindings) + "," + key(
                body, bindings | {name.name: f"bound:{len(bindings)}"}) + ")"
        parts = [key(child, bindings) for child in node.args]
        if kind in {"AND", "OR", "EQ", "NEQ", "ADD"}:
            parts.sort()
        return kind + "(" + ",".join(parts) + ")"
    return tuple(sorted({key(rule, {}) for rule in parse_challenge(grammar).rules}))


def normalized_wording(text):
    return " ".join(re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold()))


@lru_cache(maxsize=1)
def legal_events():
    """Local legal-transition fixtures, including sparse boards and special moves."""
    fens = (
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/4K3/8 w - - 0 1",
        "4k3/8/8/8/8/4K3/8/8 w - - 0 1",
        "4k3/ppp5/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/PPP5/4K3 w - - 0 1",
        "4k3/8/8/8/8/pnrbqp2/PPPPPP2/RNBQKBNR w K - 0 1",
        "4k3/8/8/1p1n1r2/8/1P1N1R2/8/4K3 w - - 0 1",
        "4k3/1bb5/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/1rr5/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/1qq5/8/8/8/8/8/4K3 w - - 0 1",
        "4k3/8/8/3q4/3R4/8/8/3QK3 w - - 0 1",
        "4k3/8/8/8/8/8/3Q4/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/3NN3/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/3RR3/4K3 w - - 0 1",
        "4k3/8/8/8/8/8/3QQ3/4K3 w - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 w - - 0 1",
    )
    positions = [chess.Board(fen) for fen in fens]
    positions.extend(board.mirror() for board in tuple(positions))
    for board in tuple(positions):
        if not board.is_valid():
            continue
        for move in sorted(board.legal_moves, key=lambda m: m.uci())[:12]:
            after = board.copy(stack=False)
            after.push(move)
            positions.append(after)
    return tuple(EvaluationContext(board, move, chess.WHITE)
                 for board in positions if board.is_valid()
                 for move in sorted(board.legal_moves, key=lambda m: m.uci()))


def event_details(event):
    return {"fen": event.board.fen(), "move": event.move.uci(), "ply": event.turn_index,
            "player_turn": event.player_turn_index, "self": chess.COLOR_NAMES[event.self_color]}


def with_index(event, ply, history=(), turn=None):
    return replace(event, turn_index=ply, player_turn_index=turn or (ply + 1)//2,
                   history=tuple(history))


@lru_cache(maxsize=2048)
def event_witness(expr, wanted, color=None, excluded=()):
    """Find a legal transition with the requested truth signature."""
    for event in legal_events():
        if color is not None and event.actor != color:
            continue
        if bool(evaluate_expression(expr, event, validate=False)) == wanted and not any(
                evaluate_expression(x, event, validate=False) for x in excluded):
            return event
    raise ValueError("no legal transition fixture for requested predicate/actor")


def contextual_witness(expr, wanted):
    """Use explicit history for count and previous-turn expressions."""
    if isinstance(expr, FunctionCall) and expr.name in {"EQ", "GTE"}:
        left, right = expr.args
        if isinstance(left, FunctionCall) and left.name == "COUNT_EVENTS":
            atom, = left.args
            hit = event_witness(atom, True)
            miss = event_witness(atom, False)
            n = right.value if wanted else right.value - 1
            history = tuple(with_index(hit, i+1) for i in range(n))
            return with_index(miss, n+1, history)
    if "PREVIOUS_TURN" in repr(expr):
        first = [event_witness(call("EQ", call("ACTOR", T), s), True) for s in (SELF, OPP)]
        for prior in first:
            for event in legal_events():
                probe = with_index(event, 3, (prior,))
                if bool(evaluate_expression(expr, probe, validate=False)) == wanted:
                    return probe
        raise ValueError("no prior-turn fixture")
    if "PLAYER_TURN_NUMBER" in repr(expr) or "TURN_NUMBER" in repr(expr):
        def numbers(node):
            if isinstance(node, Literal) and isinstance(node.value, int) and node.value > 0:
                yield node.value
            for child in getattr(node, "args", ()):
                yield from numbers(child)
        for event in legal_events():
            for turn in sorted({1, 3, 4, *numbers(expr)}):
                probe = with_index(event, 2*turn if event.actor == chess.BLACK else 2*turn-1,
                                   turn=turn)
                if bool(evaluate_expression(expr, probe, validate=False)) == wanted:
                    return probe
        raise ValueError("no player-turn fixture")
    return event_witness(expr, wanted)


def fixture_cases(rule):
    """Return positive and negative local traces with independent expected outcomes."""
    kind = rule.kind
    if kind in {"ACHIEVE", "AT_END", "FORBID", "WITHIN", "EACH_BLOCK"}:
        if kind in {"WITHIN", "EACH_BLOCK"}:
            n = rule.args[0].value
            predicate = rule.args[1].args[0] if kind == "EACH_BLOCK" else rule.args[1]
        else:
            n, predicate = 1, rule.args[0]
        hit, miss = (contextual_witness(predicate, truth) for truth in (True, False))
        if kind == "FORBID":
            return [("forbidden event", (hit,), False, True), ("allowed event", (miss,), False, False)]
        if kind in {"ACHIEVE", "AT_END"}:
            return [("condition met at finalization", (hit,), True, False),
                    ("condition missing at finalization", (miss,), True, True)]
        if "TURN_NUMBER" in repr(predicate):
            good = with_index(hit, n if hit.actor == chess.BLACK else n-1)
            bad = with_index(miss, n)
            if not evaluate_expression(predicate, good, validate=False):
                raise ValueError("no color-consistent fixture at opening boundary")
        else:
            good, bad = with_index(hit, n), with_index(miss, n)
        return [("inclusive last ply", (good,), True, False),
                ("condition missing at boundary", (bad,), False, True),
                ("early termination", (with_index(miss, n-1),), True, kind == "WITHIN")]
    if kind == "SEQUENCE":
        ordered = tuple(with_index(event_witness(arg, True, excluded=rule.args[i+1:]), 2*i+1)
                        for i, arg in enumerate(rule.args))
        return [("ordered distinct milestones", ordered, True, False),
                ("last milestone out of order", (ordered[-1],), False, True),
                ("early termination", ordered[:-1], True, True)]
    if kind == "BEFORE":
        a, b = rule.args
        first = with_index(event_witness(a, True, excluded=(b,)), 1)
        second = with_index(event_witness(b, True), 3)
        cases = [("strict order", (first, second), False, False),
                 ("guarded event without prerequisite", (second,), False, True),
                 ("optional guarded event", (first,), True, False)]
        try:
            both = event_witness(call("AND", a, b), True)
        except ValueError:
            pass
        else:
            cases.append(("same-ply prerequisite fails", (both,), False, True))
        return cases
    if kind in {"WHEN", "WITHIN_AFTER"}:
        n = rule.args[0].value if kind == "WITHIN_AFTER" else 2
        a, b = rule.args[-2:]
        trigger = event_witness(a, True)
        actor = chess.WHITE if kind == "WHEN" else None
        hit = event_witness(b, True, actor, (a,))
        miss = event_witness(b, False, actor)
        start = with_index(trigger, 1)
        next_ply = n + 1
        cases = [("response meets boundary", (start, with_index(hit, next_ply)), True, False),
                 ("response missed", (start, with_index(miss, next_ply)), True, True),
                 ("early termination with pending response", (start,), True, True)]
        if kind == "WITHIN_AFTER" or trigger.actor == chess.BLACK:
            cases.append(("repeated triggers and shared response", (
                start, with_index(trigger, 2), with_index(hit, next_ply)), True, False))
        if kind == "WHEN":
            try:
                other = event_witness(b, True, chess.BLACK, (a,))
            except ValueError:
                pass
            else:
                cases.append(("opponent cannot consume next-SELF obligation", (
                    start, with_index(other, 2), with_index(miss, 3)), True, True))
        return cases
    raise ValueError(f"unsupported fixture: {kind}")


def behavioral_checks(ast, cases=fixture_cases):
    evidence = []
    for index, rule in enumerate(ast.rules):
        for label, trace, finish, expected in cases(rule):
            single = compile_reward_machines(Challenge((rule,)))
            joint = compile_reward_machines(ast)
            for event in trace:
                single.transition(event)
                joint.transition(event)
            if finish:
                single.finalize(chess.WHITE, trace[-1])
                joint.finalize(chess.WHITE, trace[-1])
            if bool(single.failed_rules) != expected or joint.progress[index].failed != expected:
                raise ValueError(f"{rule.kind}: fixture failed: {label}")
            evidence.append({"rule": index + 1, "case": label, "expected_failure": expected,
                             "finalized": finish, "events": [event_details(e) for e in trace],
                             "history": [[event_details(h) for h in e.history] for e in trace],
                             "compound_checked": len(ast.rules) > 1})
    if len(ast.rules) > 1:
        trace = compound_witness(ast, cases)
        evidence.append({"rule": "all", "case": "joint local completion",
                         "expected_failure": False, "finalized": True,
                         "events": [event_details(e) for e in trace],
                         "history": [[event_details(h) for h in e.history] for e in trace],
                         "compound_checked": True})
    return evidence


def compound_witness(ast, cases=fixture_cases):
    """Find a trace that completes all rules using locally legal transition fixtures."""
    def passes(trace):
        monitor = compile_reward_machines(ast)
        for event in trace:
            monitor.transition(event)
        monitor.finalize(chess.WHITE, trace[-1])
        return not monitor.failed_rules

    left, right = ast.rules
    if left.kind == right.kind == "FORBID":
        trace = (event_witness(call("NOT", call("OR", left.expression, right.expression)), True),)
        if passes(trace):
            return trace
    if left.kind == right.kind == "AT_END":
        combined = call("AND", left.args[0], right.args[0])
        trace = (event_witness(combined, True, chess.WHITE),)
        if passes(trace):
            return trace
    first, second = (next(trace for _, trace, _, failure in cases(rule) if not failure)
                     for rule in (left, right))
    options = [first, second, first + second, second + first]
    for events in options:
        for reschedule in (False, True):
            trace = tuple(with_index(e, 2*i + (1 if e.actor == chess.WHITE else 2), e.history)
                          if reschedule else e for i, e in enumerate(events))
            if all(a.turn_index < b.turn_index for a, b in zip(trace, trace[1:])) and passes(trace):
                return trace
    raise ValueError("no joint compound completion fixture")


def measure(grammar, native, aware):
    target = "TRANSLATED\n" + grammar
    return {"native_tokens": len(native.encode(target).ids),
            "grammar_aware_tokens": len(aware.encode(target).ids),
            "serialized_bytes": len(grammar.encode("utf-8"))}


def active_evaluation_keys(snapshot):
    examples = {row["example_id"]: row for row in snapshot.examples}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    words, grammars, roots = set(), set(), set()
    for dataset in snapshot.datasets:
        active = (dataset.get("collection_kind") == "evaluation_collection"
                  and dataset.get("status") not in {"retired", "superseded", "archived"})
        for member in dataset["examples"]:
            if not (active or dataset["dataset_id"] == "DS000008"
                    and member["split"] in {"validation", "test"}):
                continue
            example = examples[member["example_id"]]
            roots.add(example["root_id"])
            text = variants[example["text_variant_id"]]["text"]
            words.add(normalized_wording(text))
            grammar = annotations[example["annotation_id"]]["grammar"]
            if grammar:
                grammars.add(grammar_identity(grammar))
    return words, grammars, roots


def generate_profiles(snapshot, inventory, native, aware, *, seed, run_id, quotas=None):
    """Generate the Generic Core allocation without changing legacy generation."""
    quotas = QUOTAS if quotas is None else quotas
    protected_words, protected_grammars, protected_roots = active_evaluation_keys(snapshot)
    occupied = set()
    for row in (*snapshot.annotations, *inventory):
        grammar = row.get("canonical_grammar") or row.get("grammar")
        if grammar:
            try:
                occupied.add(grammar_identity(grammar))
            except ValueError:
                pass  # Invalid historical targets cannot match a parsed target.
    rng = random.Random(seed)
    pools = defaultdict(lambda: defaultdict(list))
    for item in profiles():
        pools[item.family, len(item.rules) > 1][item.profile].append(item)
    accepted, rejected = [], []
    coverage = {}
    refs = {}
    for row in inventory:
        if row.get("local_id") and row.get("annotation_id") and row.get("authored_kind") != "supplied paraphrase":
            refs.setdefault(row["local_id"], {k: row[k] for k in
                            ("local_id", "root_id", "challenge_id", "annotation_id", "example_id")})
    for family, (total, compound) in quotas.items():
        coverage[family] = {"target": total, "compound_target": compound, "accepted": 0,
                            "compound": 0, "profiles": Counter()}
        for complex_, goal in ((False, total-compound), (True, compound)):
            buckets = pools[family, complex_]
            for values in buckets.values():
                rng.shuffle(values)
            names = sorted(buckets)
            rng.shuffle(names)
            selected = 0
            while selected < goal and any(buckets.values()):
                for name in names:
                    if not buckets[name] or selected == goal:
                        continue
                    item = buckets[name].pop()
                    ast = Challenge(item.rules)
                    grammar = challenge_text(ast)
                    text = " ".join(item.wording)
                    identity = grammar_identity(grammar)
                    seed_sources = [refs[k] for k in item.seed_refs if k in refs]
                    row = {"example_id": "det:" + text_hash(VERSION + "|" + grammar + "|" + text)[:24],
                           "text": text, "text_sha256": text_hash(text), "grammar": grammar,
                           "normalized_grammar": grammar, "grammar_sha256": text_hash(grammar),
                           "generation_method": "synthetic_template", "template_id": name,
                           "template_version": VERSION, "profile_id": name, "family": family,
                           "parameters": item.parameters, "scope": "PROFILE", "source": None,
                           "parent_example_id": None, "seed": seed, "run_id": run_id,
                           "generator_version": VERSION, "authored_seed_local_ids": item.seed_refs,
                           "authored_seed_provenance": seed_sources, "human_reviewed": False,
                           "review_status": "machine_checked", "compound": complex_}
                    row.update(measure(grammar, native, aware))
                    reason = None
                    if (normalized_wording(text) in protected_words or identity in protected_grammars
                            or any(r["root_id"] in protected_roots for r in seed_sources)):
                        reason = "active evaluation overlap"
                    elif identity in occupied:
                        reason = "duplicate normalized grammar"
                    elif max(row["native_tokens"], row["grammar_aware_tokens"]) > 384:
                        reason = "NLP token budget"
                    else:
                        try:
                            checked = validate_challenge(parse_challenge(grammar))
                            compile_reward_machines(checked)
                            row["behavioral_fixtures"] = behavioral_checks(checked)
                        except ValueError as error:
                            reason = str(error)
                    if reason:
                        rejected.append(dict(row, reason=reason))
                        continue
                    row["agent_over_512"] = row["serialized_bytes"] > 512
                    row["registry_eligible"] = not row["agent_over_512"]
                    occupied.add(identity)
                    accepted.append(row)
                    selected += 1
                    stats = coverage[family]
                    stats["accepted"] += 1
                    stats["compound"] += int(complex_)
                    stats["profiles"][name] += 1
    return {"schema": "deterministic-batch-v1", "examples": accepted,
            "report": {"seed": seed, "run_id": run_id, "generator_version": VERSION,
                       "generated": len(accepted), "coverage": coverage,
                       "rejections": dict(Counter(r["reason"] for r in rejected))}}, rejected
