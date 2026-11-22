"""Accurate schematic views of the procedural Reward Machine implementation."""

from __future__ import annotations

from typing import Any

from chess_app.grammar import (
    Challenge,
    Rule,
    challenge_text,
    compile_reward_machines,
    expression_text,
    parse_challenge,
    rule_text,
    validate_challenge,
)


def _node(node_id: str, label: str, kind: str = "state") -> dict[str, str]:
    return {"id": node_id, "label": label, "kind": kind}


def _edge(source: str, target: str, label: str, condition: str,
          explanation: str, style: str = "conditional") -> dict[str, str]:
    return {"source": source, "target": target, "label": label, "condition": condition,
            "explanation": explanation, "style": style}


def _condition(rule: Rule, index: int) -> str:
    value = rule.args[index]
    return rule_text(value) if isinstance(value, Rule) else expression_text(value)


def _schematic(rule: Rule, rule_id: str, initial_state: str) -> dict[str, Any]:
    """Describe implemented control states without claiming exhaustive event edges."""
    kind = rule.kind
    nodes = [_node("active", initial_state.title()), _node("failed", "Failed", "failure")]
    edges: list[dict[str, str]] = []
    notes = ["Conditional schematic; chess events and stored obligations are evaluated procedurally."]

    if kind == "FORBID":
        predicate = _condition(rule, 0)
        edges += [_edge("active", "failed", "Forbidden event", predicate,
                        "The current event matches the forbidden condition."),
                  _edge("active", "active", "Continue", f"NOT({predicate})",
                        "The current event does not match the forbidden condition.", "loop")]
    elif kind in {"ACHIEVE", "AT_END"}:
        nodes.append(_node("satisfied", "Satisfied", "success"))
        predicate = _condition(rule, 0)
        if kind == "ACHIEVE":
            edges += [_edge("active", "satisfied", "Goal met", predicate,
                            "An event satisfies the goal condition."),
                      _edge("active", "failed", "Unmet at game end", f"NOT({predicate})",
                            "Finalization fails the rule if no event has satisfied the goal.")]
        else:
            edges += [_edge("active", "satisfied", "End condition met", f"WINNER = SELF AND {predicate}",
                            "At finalization, SELF won and the terminal event satisfies the condition."),
                      _edge("active", "failed", "End condition unmet", f"WINNER != SELF OR NOT({predicate})",
                            "Finalization fails unless SELF won and the terminal condition is true.")]
    elif kind == "BEFORE":
        nodes.append(_node("prerequisite", "Prerequisite met"))
        first, guarded = _condition(rule, 0), _condition(rule, 1)
        edges += [_edge("active", "prerequisite", "Prerequisite met", first, "The prerequisite becomes permanently satisfied."),
                  _edge("active", "failed", "Guarded event first", guarded, "The guarded event occurs before the prerequisite."),
                  _edge("prerequisite", "prerequisite", "Remain compliant", "ANY EVENT", "Once met, the prerequisite remains satisfied.", "loop")]
    elif kind == "SEQUENCE":
        nodes = [_node(f"stage-{i}", f"Stage {i} of {len(rule.args)}") for i in range(len(rule.args) + 1)]
        nodes[-1]["kind"] = "success"
        nodes.append(_node("failed", "Failed", "failure"))
        for i, arg in enumerate(rule.args):
            label = rule_text(arg) if isinstance(arg, Rule) else expression_text(arg)
            edges.append(_edge(f"stage-{i}", f"stage-{i + 1}", f"Complete stage {i + 1}", label, "The next required condition occurs."))
            edges.append(_edge(f"stage-{i}", "failed", "Later stage too early", "ANY LATER STAGE CONDITION", "A later sequence condition occurs before the current stage."))
    elif kind == "WHEN":
        nodes.append(_node("obligated", "Await next SELF move"))
        nodes.append(_node("satisfied", "Obligation satisfied", "success"))
        trigger, response = _condition(rule, 0), _condition(rule, 1)
        edges += [_edge("active", "obligated", "Trigger", trigger, "A trigger creates an obligation for the next SELF move."),
                  _edge("obligated", "satisfied", "Required response", response, "The next SELF move satisfies all due obligations."),
                  _edge("obligated", "failed", "Response missed", f"NOT({response})", "The next SELF move does not satisfy the response condition.")]
        notes.append("Multiple triggers may create obligations; the graph summarizes the obligation lifecycle.")
    elif kind == "WITHIN":
        nodes.append(_node("satisfied", "Satisfied", "success"))
        predicate, deadline = _condition(rule, 1), rule.args[0].value
        edges += [_edge("active", "satisfied", "Goal before deadline", predicate, f"The goal occurs by ply {deadline}."),
                  _edge("active", "failed", "Deadline expired", f"TURN_INDEX >= {deadline}", "The deadline is reached while the goal remains unsatisfied.")]
    elif kind == "WITHIN_AFTER":
        nodes.append(_node("deadline", "Deadline active"))
        nodes.append(_node("satisfied", "Obligation satisfied", "success"))
        trigger, response, distance = _condition(rule, 1), _condition(rule, 2), rule.args[0].value
        edges += [_edge("active", "deadline", "Trigger", trigger, f"Creates a deadline {distance} plies after this event."),
                  _edge("deadline", "satisfied", "Response in time", response, "The response clears all active deadlines."),
                  _edge("deadline", "failed", "Deadline expired", "ANY ACTIVE DEADLINE EXPIRES", "At least one stored deadline expires before a response.")]
        notes.append("Runtime may track multiple deadlines; the graph summarizes one deadline lifecycle.")
    elif kind == "EACH_BLOCK":
        nodes.append(_node("hit", "Block condition seen"))
        predicate, size = _condition(rule, 1), rule.args[0].value
        edges += [_edge("active", "hit", "Condition seen", predicate, "Records a hit in the current block."),
                  _edge("hit", "active", "Next block", f"TURN_INDEX MOD {size} = 0", "A satisfied block boundary resets the hit flag."),
                  _edge("active", "failed", "Block missed", f"TURN_INDEX MOD {size} = 0", "The block boundary is reached without a recorded hit.")]
    return {"rule_id": rule_id, "kind": kind, "expression": rule_text(rule),
            "initial_state": initial_state, "nodes": nodes, "edges": edges, "notes": notes}


def visualize_grammar(grammar: str | None) -> dict[str, Any]:
    if not isinstance(grammar, str) or not grammar.strip():
        return {"valid": False, "canonical": None, "error": "No translated grammar is available.", "machines": []}
    try:
        challenge: Challenge = validate_challenge(parse_challenge(grammar))
        monitor = compile_reward_machines(challenge)
        machines = [_schematic(machine.rule, machine.rule_id, machine.initial_state)
                    for machine in monitor.machines]
        return {"valid": True, "canonical": challenge_text(challenge), "error": None,
                "schematic": True, "machines": machines}
    except (TypeError, ValueError) as error:
        return {"valid": False, "canonical": None, "error": str(error), "machines": []}
