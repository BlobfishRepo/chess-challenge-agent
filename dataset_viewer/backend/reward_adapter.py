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


def _edge(source: str, target: str, label: str, style: str = "conditional") -> dict[str, str]:
    return {"source": source, "target": target, "label": label, "style": style}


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
        edges += [_edge("active", "failed", f"when {_condition(rule, 0)}"),
                  _edge("active", "active", "otherwise", "loop")]
    elif kind in {"ACHIEVE", "AT_END"}:
        nodes.append(_node("satisfied", "Satisfied", "success"))
        timing = "at terminal evaluation, when" if kind == "AT_END" else "when"
        edges += [_edge("active", "satisfied", f"{timing} {_condition(rule, 0)}"),
                  _edge("active", "failed", "at game end if unsatisfied")]
    elif kind == "BEFORE":
        nodes.append(_node("prerequisite", "Prerequisite met"))
        edges += [_edge("active", "prerequisite", f"when {_condition(rule, 0)}"),
                  _edge("active", "failed", f"if {_condition(rule, 1)} occurs first"),
                  _edge("prerequisite", "prerequisite", "remain compliant", "loop")]
    elif kind == "SEQUENCE":
        nodes = [_node(f"stage-{i}", f"Stage {i} of {len(rule.args)}") for i in range(len(rule.args) + 1)]
        nodes[-1]["kind"] = "success"
        nodes.append(_node("failed", "Failed", "failure"))
        for i, arg in enumerate(rule.args):
            label = rule_text(arg) if isinstance(arg, Rule) else expression_text(arg)
            edges.append(_edge(f"stage-{i}", f"stage-{i + 1}", f"when {label}"))
            edges.append(_edge(f"stage-{i}", "failed", "if a later stage occurs early"))
    elif kind == "WHEN":
        nodes.append(_node("obligated", "Await next SELF move"))
        nodes.append(_node("satisfied", "Obligation satisfied", "success"))
        edges += [_edge("active", "obligated", f"trigger: {_condition(rule, 0)}"),
                  _edge("obligated", "satisfied", f"next SELF move satisfies {_condition(rule, 1)}"),
                  _edge("obligated", "failed", "next SELF move does not satisfy condition")]
        notes.append("Multiple triggers may create obligations; the graph summarizes the obligation lifecycle.")
    elif kind == "WITHIN":
        nodes.append(_node("satisfied", "Satisfied", "success"))
        edges += [_edge("active", "satisfied", f"when {_condition(rule, 1)} by ply {rule.args[0].value}"),
                  _edge("active", "failed", f"deadline ply {rule.args[0].value} reached")]
    elif kind == "WITHIN_AFTER":
        nodes.append(_node("deadline", "Deadline active"))
        nodes.append(_node("satisfied", "Obligation satisfied", "success"))
        edges += [_edge("active", "deadline", f"trigger: {_condition(rule, 1)}"),
                  _edge("deadline", "satisfied", f"{_condition(rule, 2)} within {rule.args[0].value} plies"),
                  _edge("deadline", "failed", "any active deadline expires")]
        notes.append("Runtime may track multiple deadlines; the graph summarizes one deadline lifecycle.")
    elif kind == "EACH_BLOCK":
        nodes.append(_node("hit", "Block condition seen"))
        edges += [_edge("active", "hit", f"when {_condition(rule, 1)}"),
                  _edge("hit", "active", f"at each {rule.args[0].value}-ply boundary"),
                  _edge("active", "failed", "boundary reached without a hit")]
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
