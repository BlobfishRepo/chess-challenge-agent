from chess_app.nlp.synthetic import SyntheticConfig, generate_examples
from chess_app.registry.synthetic import ingest_synthetic_rows, plan_human_seeded_rows
from chess_app.registry.validation import validate_registry
from tests.test_registry import _snapshot


def test_existing_synthesizer_rows_ingest_with_identity_recipe_and_safe_reimport():
    rows, _ = generate_examples(SyntheticConfig(count=6, seed=17, paraphrases_per_target=3))
    snapshot = _snapshot()
    result, report = ingest_synthetic_rows(snapshot, rows, run_id="synthetic-test")
    assert report["created_count"] == 6
    created = result.examples[-6:]
    assert len({row["challenge_id"] for row in created}) == 2
    assert all(row["synthetic_generation"]["recipe_id"] for row in created)
    assert all(row["generation_run_id"] == "synthetic-test" for row in created)
    assert validate_registry(result)["valid"]
    repeated, second = ingest_synthetic_rows(result, rows, run_id="synthetic-test")
    assert second["created_count"] == 0 and second["reused_count"] == 6
    assert len(repeated.examples) == len(result.examples)


def test_human_seeded_selection_uses_exact_recipe_output_without_retargeting():
    rows, _ = generate_examples(SyntheticConfig(count=30, seed=23, paraphrases_per_target=3))
    snapshot = _snapshot()
    grammar = rows[0]["target"]["rules"][0]
    snapshot.annotations[0].update(
        grammar=grammar, status="translated", human_reviewed=True, reviewer="Reviewer",
        annotation_state="active", revision_number=1)
    selected, report = plan_human_seeded_rows(
        snapshot, rows, ["AN000001"], paraphrases_per_seed=2, modifications_per_seed=1)
    assert report["seeds"][0]["status"] == "supported"
    assert selected
    exact = [row for row in selected if row["registry_seed"]["mode"] == "paraphrase"]
    assert exact and all(row["target"]["rules"][0] == grammar for row in exact)
    assert all(row["registry_seed"]["annotation_id"] == "AN000001" for row in selected)


def test_human_seeded_selection_reports_unsupported_instead_of_approximating():
    rows, _ = generate_examples(SyntheticConfig(count=9, seed=31, paraphrases_per_target=3))
    snapshot = _snapshot()
    snapshot.annotations[0].update(
        grammar="CHALLENGE(FORBID(CAPTURE(T)))", status="translated",
        human_reviewed=True, reviewer="Reviewer", annotation_state="active", revision_number=1)
    selected, report = plan_human_seeded_rows(snapshot, rows, ["AN000001"])
    assert selected == []
    assert report["seeds"][0]["status"] == "unsupported"
