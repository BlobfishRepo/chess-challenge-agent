"""Conservative semantic compatibility checks for generated challenges.

These checks prove a small set of local contradictions.  A passing result is
not a claim that a complete legal chess game reaches the requested outcome.
"""

from dataclasses import dataclass, asdict

from chess_app.grammar import Challenge, FunctionCall, Rule, Symbol


MANDATORY_KINDS = {"ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN",
                   "WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}


@dataclass(frozen=True)
class CompatibilityFinding:
    severity: str
    code: str
    rule: int
    detail: str

    def to_dict(self):
        return asdict(self)


def _walk(node):
    yield node
    if isinstance(node, Challenge):
        for rule in node.rules:
            yield from _walk(rule)
    elif isinstance(node, (Rule, FunctionCall)):
        for arg in node.args:
            yield from _walk(arg)


def _call(node, name):
    return isinstance(node, FunctionCall) and node.name == name


def _actor_is(expression, actor):
    """Return true when an expression conjunctively fixes ACTOR(T)."""
    if _call(expression, "EQ"):
        left, right = expression.args
        return any(_call(a, "ACTOR") and a.args == (Symbol("T"),) and b == Symbol(actor)
                   for a, b in ((left, right), (right, left)))
    return _call(expression, "AND") and any(_actor_is(arg, actor) for arg in expression.args)


def _contains_positive(expression, name, negated=False):
    if _call(expression, "NOT"):
        return _contains_positive(expression.args[0], name, not negated)
    if _call(expression, name) and not negated:
        return True
    return isinstance(expression, FunctionCall) and any(
        _contains_positive(arg, name, negated) for arg in expression.args)


def _mandatory_expressions(rule):
    if rule.kind in {"ACHIEVE", "AT_END", "WITHIN"}:
        return rule.args[-1:]
    if rule.kind == "SEQUENCE":
        return rule.args
    if rule.kind == "EACH_BLOCK":
        nested = rule.args[-1]
        return _mandatory_expressions(nested) if isinstance(nested, Rule) else ()
    return ()


def _requires_current_mate(expression):
    if _call(expression, "CHECKMATE"):
        return expression.args == (Symbol("T"),)
    if _call(expression, "AND"):
        return any(map(_requires_current_mate, expression.args))
    if _call(expression, "OR"):
        return all(map(_requires_current_mate, expression.args))
    return False


def compatibility_findings(challenge):
    """Return proven errors plus non-rejecting warnings for ``challenge``."""
    findings = []
    mandatory = []
    forbidden = []
    for index, rule in enumerate(challenge.rules, 1):
        expressions = _mandatory_expressions(rule)
        mandatory.extend((index, expression) for expression in expressions)
        if rule.kind == "FORBID":
            forbidden.extend((index, expression) for expression in rule.args)
        for expression in expressions:
            if _requires_current_mate(expression) and _actor_is(expression, "OPP"):
                findings.append(CompatibilityFinding(
                    "error", "mandatory_opponent_checkmate", index,
                    "SELF must win, but this mandatory condition requires OPP to deliver checkmate."))
            elif _contains_positive(expression, "CHECKMATE") and not _actor_is(expression, "SELF"):
                findings.append(CompatibilityFinding(
                    "warning", "unscoped_mandatory_checkmate", index,
                    "Mandatory checkmate is not explicitly scoped to SELF."))
        if rule.kind == "SEQUENCE":
            terminal = next((position for position, expression in enumerate(rule.args)
                             if _requires_current_mate(expression)), None)
            if terminal is not None and terminal < len(rule.args) - 1:
                findings.append(CompatibilityFinding(
                    "error", "required_event_after_checkmate", index,
                    "An ordered mandatory event is required after a checkmate event."))
    for mandatory_rule, expression in mandatory:
        for forbidden_rule, prohibited in forbidden:
            if expression == prohibited:
                findings.append(CompatibilityFinding(
                    "error", "mandatory_forbidden_same_predicate", mandatory_rule,
                    f"The same predicate is mandatory in rule {mandatory_rule} and forbidden in rule {forbidden_rule}."))
    # Duplicate obligations add no semantics and distort structural coverage.
    seen = {}
    for index, rule in enumerate(challenge.rules, 1):
        key = (rule.kind, rule.args)
        if key in seen:
            findings.append(CompatibilityFinding(
                "warning", "duplicate_obligation", index,
                f"This rule duplicates rule {seen[key]}."))
        seen[key] = index
    return findings


def semantic_compatibility(challenge):
    findings = compatibility_findings(challenge)
    return {
        "status": "rejected" if any(item.severity == "error" for item in findings) else
                  "suspicious" if findings else "pass",
        "scope": "conservative_static_checks_only",
        "findings": [item.to_dict() for item in findings],
    }


def assert_semantically_compatible(challenge):
    result = semantic_compatibility(challenge)
    errors = [item for item in result["findings"] if item["severity"] == "error"]
    if errors:
        raise ValueError("; ".join(item["code"] for item in errors))
    return result
