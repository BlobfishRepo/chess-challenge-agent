from dataset_viewer.backend.reward_adapter import visualize_grammar


def test_valid_grammar_produces_one_machine_per_rule():
    result = visualize_grammar("CHALLENGE(FORBID(CAPTURE(T)),WITHIN(3,CHECK(T)))")
    assert result["valid"]
    assert [row["kind"] for row in result["machines"]] == ["FORBID", "WITHIN"]
    assert all(row["nodes"] and row["edges"] for row in result["machines"])
    assert result["schematic"] is True


def test_invalid_grammar_returns_diagnostic_not_partial_graph():
    result = visualize_grammar("CHALLENGE(FORBID(UNKNOWN(T)))")
    assert not result["valid"]
    assert result["machines"] == []
    assert "unknown function" in result["error"]


def test_missing_grammar_is_explicit():
    result = visualize_grammar(None)
    assert not result["valid"] and "No translated grammar" in result["error"]


def test_forbid_transitions_have_readable_labels_and_complete_predicates():
    machine = visualize_grammar("CHALLENGE(FORBID(AND(CAPTURE(T),CHECK(T))))")["machines"][0]
    assert [edge["label"] for edge in machine["edges"]] == ["Forbidden event", "Continue"]
    assert machine["edges"][0]["condition"] == "AND(CAPTURE(T),CHECK(T))"
    assert machine["edges"][1]["source"] == machine["edges"][1]["target"] == "active"


def test_achieve_success_and_failure_are_independent_terminal_transitions():
    machine = visualize_grammar("CHALLENGE(ACHIEVE(CAPTURE(T)))")["machines"][0]
    assert {(edge["source"], edge["target"]) for edge in machine["edges"]} == {
        ("active", "satisfied"), ("active", "failed")}
    assert all(edge["source"] != "failed" for edge in machine["edges"])

