from copy import deepcopy

import pytest

from chess_app.nlp.deterministic import (FAMILIES, SCOPES, SINGLE_OWNER_FAMILIES, canonical, export_paraphrases,
    filter_reason, generate, import_paraphrases, parameters, registry_rows, render, validate_batch)
from chess_app.registry.datasets import create_dataset_release
from chess_app.registry.synthetic import ingest_synthetic_rows
from tests.test_registry import _snapshot


def test_generic_core_profile_evidence_and_identity():
    from types import SimpleNamespace

    from chess_app.nlp.deterministic import generate_generic_core
    from chess_app.nlp.deterministic_profiles import grammar_identity
    from chess_app.registry.storage import RegistrySnapshot

    first = "CHALLENGE(ACHIEVE(EXISTS(m,MANS(SELF,QUEEN),AND(ATTACKED(m),DEFENDED(m)))))"
    second = "CHALLENGE(ACHIEVE(EXISTS(q,MANS(SELF,QUEEN),AND(DEFENDED(q),ATTACKED(q)))))"
    assert grammar_identity(first) == grammar_identity(second)

    class FixtureTokenizer:
        def encode(self, text):
            return SimpleNamespace(ids=list(text.split()))

    tokenizer = FixtureTokenizer()
    snapshot = RegistrySnapshot()
    options = dict(seed=20261204, run_id="profile-test", quotas={"triggered_deadline": (4, 2)})
    a, rejected = generate_generic_core(snapshot, [], tokenizer, tokenizer, **options)
    b, rejected_again = generate_generic_core(snapshot, [], tokenizer, tokenizer, **options)
    assert (a, rejected) == (b, rejected_again)
    assert len(a["examples"]) == 4
    assert sum(row["compound"] for row in a["examples"]) == 2
    assert all(row["behavioral_fixtures"] for row in a["examples"])
    assert all(row["validation"]["profile_fixture_count"] for row in registry_rows(a))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("scope", SCOPES)
def test_families_validate_and_scope(family, scope):
    if (family in SINGLE_OWNER_FAMILIES and scope == "BOTH") or (family == "end_turn_number" and scope == "OPP"):
        with pytest.raises(ValueError): render(family, scope, parameters(family)[0])
        return
    for parameter in parameters(family):
        rule, text = render(family, scope, parameter)
        grammar = canonical(rule)
        assert text and grammar.startswith("CHALLENGE(")
        if scope != "BOTH" and family != "end_turn_number": assert scope in grammar


def test_periodic_and_count_parameters_preserve_comparisons():
    rule, text = render("end_piece_count", "OPP", ("QUEEN", "GT", 8))
    assert canonical(rule) == "CHALLENGE(AT_END(GT(COUNT_MANS(OPP,QUEEN),8)))"
    assert "more than 8 queens" in text
    rule, text = render("periodic_move", "BOTH", ("ROOK", 3, 1))
    assert "MOD(PLAYER_TURN_NUMBER(T),3),1" in canonical(rule)
    assert "No player" in text and "turn 1 and every 3 turns after that" in text
    rule, text = render("event_count", "BOTH", ("CAPTURE", "LTE", 2))
    assert "COUNT_EVENTS(CAPTURE(T))" in canonical(rule) and "both players together" in text


def test_temporal_boundaries_and_quantifier_vacuity():
    rule, text = render("within_after_event", "OPP", ("CHECK", "CAPTURE", 4))
    assert canonical(rule).startswith("CHALLENGE(WITHIN_AFTER(4,")
    assert "next 4 moves by either player combined" in text and "triggering move does not count" in text


def test_filtering_trivial_counts_preserves_difficult_challenges():
    assert filter_reason("end_piece_count", "SELF", ("QUEEN", "GTE", 0))
    assert filter_reason("event_count", "BOTH", ("CAPTURE", "LT", 0))
    assert filter_reason("capture_piece", "SELF", "KING")
    assert filter_reason("end_piece_count", "SELF", ("QUEEN", "GTE", 8)) is None
    assert filter_reason("event_count", "SELF", ("CASTLE", "GTE", 4)) is None


def test_temporal_wording_preserves_boundaries():
    _, within = render("within_event", "SELF", ("CAPTURE", 4))
    assert "first 4 moves by either player combined" in within
    _, before = render("before_events", "BOTH", ("CAPTURE", "CHECK"))
    assert "earlier move" in before and "not required" in before
    _, sequence = render("sequence_events", "OPP", ("CAPTURE", "CHECK"))
    assert "before or on" in sequence and "Both events are required" in sequence
    _, block = render("each_block_event", "SELF", ("CAPTURE", 4))
    assert "Starting from the first move" in block and "incomplete final group is exempt" in block
    _, distance = render("distance", "SELF", 2)
    assert "larger change in rank or file" in distance
    rule, text = render("quantified_board", "SELF", ("PAWN", "FORALL", "DEFENDED"))
    assert "FORALL(m,MANS(SELF,PAWN),DEFENDED(m))" in canonical(rule)
    assert "also true if there are none" in text


def test_group_and_periodic_conditions_match_real_moves():
    import chess
    from chess_app.grammar import EvaluationContext, evaluate_challenge, Challenge
    board = chess.Board()
    knight_move = chess.Move.from_uci("g1f3")
    pawn_move = chess.Move.from_uci("e2e4")
    rule, _ = render("move_group", "SELF", "MINOR")
    assert evaluate_challenge(Challenge((rule,)), EvaluationContext(board, knight_move, chess.WHITE)).violated
    assert not evaluate_challenge(Challenge((rule,)), EvaluationContext(board, pawn_move, chess.WHITE)).violated
    assert not evaluate_challenge(Challenge((rule,)), EvaluationContext(board, knight_move, chess.BLACK)).violated
    periodic, _ = render("periodic_move", "SELF", ("KNIGHT", 3, 1))
    assert evaluate_challenge(Challenge((periodic,)), EvaluationContext(board, knight_move, chess.WHITE, player_turn_index=1)).violated
    assert not evaluate_challenge(Challenge((periodic,)), EvaluationContext(board, knight_move, chess.WHITE, player_turn_index=2)).violated


def test_source_match_requires_complete_grammar_and_text():
    snapshot = _snapshot()
    annotation = snapshot.annotations[0]
    rule, _ = render("forbid_event", "SELF", "CAPTURE")
    annotation.update(grammar=canonical(rule), status="translated", review_status="approved", annotation_state="active")
    variant = next(v for v in snapshot.text_variants if v["text_variant_id"] == annotation["text_variant_id"])
    variant["text"] = "Every turn of yours must be a non-capturing move."
    report = generate(snapshot, count=1, variants=True)["report"]
    assert annotation["annotation_id"] in report["source_matches"]
    annotation["grammar"] = canonical(render("forbid_event", "OPP", "CAPTURE")[0])
    report = generate(snapshot, count=1, variants=True)["report"]
    assert annotation["annotation_id"] in report["unsupported_annotations"]
    assert report["source_matching"][0]["reason"]


def test_both_wordings_same_grammar():
    neutral, text = render("move_piece", "BOTH", "ROOK")
    explicit, alternate = render("move_piece", "BOTH", "ROOK", True)
    assert canonical(neutral) == canonical(explicit)
    assert text == "No rook can move." and alternate == "Neither player can move a rook."


def test_explicit_approved_seed_and_stale_provenance():
    snapshot = _snapshot()
    annotation = snapshot.annotations[0]
    rule, _ = render("move_piece", "SELF", "QUEEN")
    annotation.update(grammar=canonical(rule), status="translated", review_status="approved",
                      annotation_state="active", human_reviewed=True, reviewer="Reviewer")
    variant = next(v for v in snapshot.text_variants if v["text_variant_id"] == annotation["text_variant_id"])
    variant["text"] = "Your queen is forbidden from making any move."
    from chess_app.nlp.contracts import text_hash
    variant["text_sha256"] = text_hash(variant["text"])
    batch = generate(snapshot, count=3, variants=True)
    assert len(batch["examples"]) == 3
    assert all(row["source"]["annotation_id"] == annotation["annotation_id"] for row in batch["examples"])
    variant["text"] += " Changed."
    with pytest.raises(ValueError, match="provenance"):
        ingest_synthetic_rows(snapshot, registry_rows(batch), run_id="stale")


def test_reproducibility_composition_and_validation():
    snapshot = _snapshot()
    first = generate(snapshot, count=100, seed=17, compose=True)
    assert first == generate(snapshot, count=100, seed=17, compose=True)
    assert validate_batch(first)["valid"]
    assert any(row["generation_method"] == "composition" for row in first["examples"])
    assert len({row["example_id"] for row in first["examples"]}) == len(first["examples"])


def test_paraphrase_roundtrip_rejects_stale_and_duplicates():
    batch = generate(_snapshot(), count=2)
    export = export_paraphrases(batch)
    source = batch["examples"][0]
    response = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"], "examples": [
        {"example_id": source["example_id"], "grammar_sha256": source["grammar_sha256"],
         "paraphrases": ["A completely different proposed wording.", source["text"]], "grammar": "ignored"}]}
    result = import_paraphrases(batch, export, response)
    assert len(result["examples"]) == 1 and result["examples"][0]["grammar"] == source["grammar"]
    assert result["examples"][0]["review_status"] == "needs_review"
    assert len(result["report"]["rejected"]) == 1
    stale = deepcopy(response); stale["examples"][0]["grammar_sha256"] = "stale"
    assert not import_paraphrases(batch, export, stale)["examples"]
    stale["batch_id"] = "bad"
    with pytest.raises(ValueError): import_paraphrases(batch, export, stale)


def test_cli_merges_source_with_paraphrases(tmp_path, capsys):
    import json
    from nlp_data.main import main
    batch = generate(_snapshot(), count=1)
    export = export_paraphrases(batch)
    row = batch["examples"][0]
    response = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"], "examples": [
        {"example_id": row["example_id"], "grammar_sha256": row["grammar_sha256"],
         "paraphrases": ["Another wording that needs review."]}]}
    draft = import_paraphrases(batch, export, response)
    source_path = tmp_path / "source.json"; draft_path = tmp_path / "draft.json"
    source_path.write_text(json.dumps(batch), encoding="utf-8")
    draft_path.write_text(json.dumps(draft), encoding="utf-8")
    assert main(["merge-deterministic", str(source_path), str(draft_path)]) == 0
    merged = json.loads(capsys.readouterr().out)
    assert len(merged["examples"]) == 2


def test_registry_ingestion_is_pending_and_not_release_eligible():
    snapshot = _snapshot(); original = deepcopy(snapshot)
    batch = generate(snapshot, count=3)
    result, report = ingest_synthetic_rows(snapshot, registry_rows(batch), run_id="proposal-test")
    assert report["created_count"] == 3
    assert snapshot == original
    added = result.annotations[len(snapshot.annotations):]
    assert all(a["review_status"] == "needs_review" for a in added)
    release = create_dataset_release(result, seed=1)
    added_ids = {e["example_id"] for e in result.examples[len(snapshot.examples):]}
    assert not added_ids.intersection(e["example_id"] for e in release["examples"])
