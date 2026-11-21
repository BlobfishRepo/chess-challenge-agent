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

