"""Construct paired semantic targets before searching for evaluator evidence."""

from itertools import permutations, product

import chess

from chess_app.grammar import compile_reward_machines, parse_challenge
from chess_app.nlp.deterministic_profiles import event_details, event_witness, with_index


def specifications():
    pieces = ("PAWN", "KNIGHT", "BISHOP", "ROOK", "QUEEN")
    self_move = "EQ(ACTOR(T),SELF)"

    def scoped(predicate):
        return f"AND({self_move},{predicate})"

    def role(piece, captured=False):
        return f"EQ({'CAPTURED_TYPE(T)' if captured else 'TYPE(MAN(T))'},{piece})"

    def take(piece):
        return scoped(f"AND(CAPTURE(T),{role(piece, True)})")

    def pair(factor, left, right):
        return factor, tuple(parse_challenge(f"CHALLENGE({item})") for item in (left, right))

    for piece, kind in product(pieces, ("ACHIEVE", "FORBID")):
        yield pair("moving_vs_captured", *(f"{kind}({scoped(f'AND(CAPTURE(T),{role(piece, captured)},EQ(COLOR(TO(T)),LIGHT))')})"
                                         for captured in (False, True)))
    for left, right in permutations(pieces, 2):
        if pieces.index(left) < pieces.index(right):
            for kind in ("ACHIEVE", "FORBID"):
                yield pair("piece_role_reversal", *(f"{kind}({scoped(f'AND({role(a)},{role(b, True)})')})"
                                                   for a, b in ((left, right), (right, left))))
            a, b = take(left), take(right)
            yield pair("temporal_order", f"SEQUENCE({a},{b})", f"SEQUENCE({b},{a})")
            yield pair("temporal_obligation", f"BEFORE({a},{b})", f"SEQUENCE({a},{b})")
    for piece, event in product(pieces, ("CAPTURE", "CHECK")):
        predicate = scoped(f"AND({role(piece)},{event}(T))")
        qualified = scoped(f"AND({role(piece)},{event}(T),EQ(COLOR(TO(T)),DARK))")
        yield pair("polarity", f"ACHIEVE({qualified})", f"FORBID({qualified})")
        yield pair("connective", *(f"ACHIEVE({scoped(f'{op}({role(piece)},{event}(T))')})"
                                   for op in ("AND", "OR")))
    for piece, property_name in product(pieces, ("ATTACKED", "DEFENDED")):
        def quantified(kind, side):
            return f"{kind}(m,MANS({side},{piece}),{property_name}(m))"
        guard = f"GT(COUNT_MANS(SELF,{piece}),0)"
        yield pair("quantification", *(f"ACHIEVE({scoped(f'AND({guard},{quantified(kind, "SELF")})')})"
                                       for kind in ("EXISTS", "FORALL")))
        yield pair("ownership", *(f"ACHIEVE({scoped(quantified('EXISTS', side))})" for side in ("SELF", "OPP")))
    for piece in pieces:
        def previous(side):
            turn = f"PREVIOUS_TURN(T,{side})"
            return f"AND(DEFINED({turn}),CAPTURE({turn}))"
        yield pair("historical_actor", *(f"ACHIEVE({scoped(f'AND({role(piece)},{previous(side)})')})"
                                         for side in ("SELF", "OPP")))
        yield pair("historical_reference", *(f"ACHIEVE({scoped(f'AND({role(piece)},{test})')})"
                                             for test in ("CAPTURE(T)", previous("SELF"))))
        for n in (2, 3):
            yield pair("counting_comparison", *(f"AT_END({op}(COUNT_EVENTS({take(piece)}),{n}))"
                                                for op in ("GTE", "EQ")))
        for n in (4, 6):
            yield pair("turn_scope", *(f"ACHIEVE(AND({take(piece)},LTE({count}(T),{n})))"
                                       for count in ("TURN_NUMBER", "PLAYER_TURN_NUMBER")))


def outcome(ast, trace):
    monitor = compile_reward_machines(ast)
    for event in trace:
        monitor.transition(event)
    monitor.finalize(chess.WHITE, trace[-1])
    return not monitor.failed_rules


def distinguishing_evidence(members, case_builder):
    traces = [trace for ast in members for _, trace, _, _ in case_builder(ast.rules[0])]
    if any("PLAYER_TURN_NUMBER" in repr(ast) for ast in members):
        traces.extend((with_index(event, 2*turn - int(event.actor == chess.WHITE)),)
                      for trace in traces.copy() for event in trace for turn in range(1, 9))
    for ast in members:
        predicate = ast.rules[0].args[0]
        if ast.rules[0].kind == "AT_END" and getattr(predicate, "name", None) == "EQ":
            count, limit = predicate.args
            if getattr(count, "name", None) == "COUNT_EVENTS":
                hit = event_witness(count.args[0], True)
                history = tuple(with_index(hit, 2*i+1) for i in range(limit.value))
                traces.append((with_index(hit, 2*limit.value+1, history),))
    found = {}
    for trace in traces:
        if any(event.post_board.is_game_over() for event in trace[:-1]):
            continue
        results = tuple(outcome(ast, trace) for ast in members)
        if results[0] != results[1] and results not in found:
            found[results] = {"completed": results, "events": [event_details(e) for e in trace],
                              "history": [[event_details(h) for h in e.history] for e in trace],
                              "scope": "constructed evaluator trace finalized as SELF win"}
    return list(found.values())
