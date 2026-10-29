"""Contracts, semantic contrasts, annotation safety, splits, and CLI integration."""

from copy import deepcopy
import json

import pytest

from chess_app.nlp.__main__ import approve_label, export_rules, main
from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import TranslationResult, meaning_key, model_target, parse_model_output
from chess_app.nlp.dataset import (audit_sources, grouped_split, leakage_keys, load_prepared,
                                   make_queue, prepare_dataset, validate_example)
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import write_json
from chess_app.nlp.templates import TemplateTranslator


def test_all_seed_references_and_behavior():
    rows = seed_examples()
    for row in rows:
        validate_example(row)
        result = TranslationResult.from_dict(row["target"])
        assert meaning_key(parse_model_output(model_target(result))) == meaning_key(result)
    report = evaluate_examples(rows, TemplateTranslator())
    assert report["metrics"]["fixture_accuracy"] == 1
    assert report["metrics"]["macro_forbidden_move_recall"] == 1
    assert report["metrics"]["macro_allowed_move_accuracy"] == 1
    assert report["metrics"]["status_accuracy"] == 1
    assert report["metrics"]["false_acceptance_rate"] == 0


@pytest.mark.parametrize("rules", [(), ("",), ("CHALLENGE(FORBID(CAPTURE(SELF)))",),
                                      ("CHALLENGE(FORBID(PREVIOUS(T)))",), ("CHALLENGE(FORBID(FROM(T)))",),
                                      ("CHALLENGE(FORBID(CAPTURE(T) FORBID CHECK(T)))",),
                                      ("CHALLENGE(FORBID(IN(RANK(TO(T)),{1,3,5,7})))",)])
def test_bad_grammar_cannot_be_translated(rules):
    with pytest.raises(ValueError):
        TranslationResult("translated", rules)


def test_contract_rejects_extra_fields_versions_and_rejected_rules():
    result = TemplateTranslator().translate("Your pawns cannot capture.").to_dict()
    with pytest.raises(ValueError, match="exactly"):
        TranslationResult.from_dict({**result, "confidence": .99})
    with pytest.raises(ValueError, match="version"):
        TranslationResult.from_dict({**result, "grammar_version": "2"})
    with pytest.raises(ValueError):
        TranslationResult("unsupported", ("CHALLENGE(FORBID(CAPTURE(T)))",), "not supported")
    oversized = ("CHALLENGE(" + ",".join("FORBID(CAPTURE(T))" for _ in range(50)) + ")",)
    with pytest.raises(ValueError, match="512"):
        TranslationResult("translated", oversized)


@pytest.mark.parametrize("literal", ["0.0000001", "100000000000000000000.0", "-0.0000001"])
def test_numeric_canonicalization_rejects_unparseable_exponent_output(literal):
    with pytest.raises(ValueError, match="exponent"):
        TranslationResult("translated", (f"CHALLENGE(FORBID(GT(DISTANCE(FROM(T),TO(T)),{literal})))",))


@pytest.mark.parametrize("literal", ["0.5", "-1.25", "2", "0.0001"])
def test_supported_numeric_results_round_trip_and_compile(literal):
    result = TranslationResult("translated", (f"CHALLENGE(FORBID(GT(DISTANCE(FROM(T),TO(T)),{literal})))",))
    reloaded = TranslationResult.from_dict(json.loads(json.dumps(result.to_dict())))
    assert reloaded.compile() == result.compile()
    assert meaning_key(parse_model_output(model_target(reloaded))) == meaning_key(result)


def test_partial_match_never_discards_a_clause_or_exception():
    translator = TemplateTranslator()
    for text in ("Your pawns cannot capture unless they give check.",
                 "Your pawns cannot capture and your queen cannot move.",
                 "You cannot castle except after move 10."):
        result = translator.translate(text)
        assert result.status != "translated"
        assert not result.rules
    with pytest.raises(ValueError):
        translator.translate(" ")


def test_status_match_does_not_hide_semantic_errors():
    row = seed_examples()[0]

    class WrongActor:
        def translate(self, text):
            return TemplateTranslator().translate("Your opponent's pawns cannot capture.")

    report = evaluate_examples([row], WrongActor())
    assert report["metrics"]["status_accuracy"] == 1
    assert report["metrics"]["canonical_match_rate"] == 0
    assert report["metrics"]["fixture_accuracy"] < 1
    assert report["metrics"]["macro_forbidden_move_recall"] < 1


def test_equivalent_different_grammar_gets_behavior_credit():
    row = seed_examples()[0]

    class FlatAnd:
        def translate(self, text):
            return TranslationResult("translated", ("CHALLENGE(FORBID(AND(CAPTURE(T),EQ(TYPE(MAN(T)),PAWN),EQ(ACTOR(T),SELF))))",))

    metrics = evaluate_examples([row], FlatAnd())["metrics"]
    assert metrics["canonical_match_rate"] == 0
    assert metrics["macro_behavior_accuracy"] == 1


def test_invalid_generation_and_missing_behavior_count_as_failure():
    class Invalid:
        def translate(self, text):
            return parse_model_output("TRANSLATED FORBID CAPTURE(SELF)")

    metrics = evaluate_examples([seed_examples()[0]], Invalid())["metrics"]
    assert metrics["invalid_outputs"] == 1
    assert metrics["fixture_accuracy"] == 0
    assert metrics["macro_behavior_accuracy"] == 0


def test_false_acceptance_is_reported():
    class Overconfident:
        def translate(self, text):
            return TranslationResult("translated", ("CHALLENGE(FORBID(CAPTURE(T)))",))

    metrics = evaluate_examples([seed_examples()[-1]], Overconfident())["metrics"]
    assert metrics["false_acceptance_rate"] == 1
    assert metrics["fixture_accuracy"] is None


def test_splits_reproducible_with_no_target_or_family_leakage(tmp_path):
    rows = seed_examples()
    result = grouped_split(rows, 10)
    assert result == grouped_split(list(reversed(rows)), 10)
    keys = [set(key for row in group for key in leakage_keys(row)) for group in result.values()]
    assert all(not a & b for index, a in enumerate(keys) for b in keys[index + 1:])
    manifest = prepare_dataset(rows, tmp_path / "dataset", 10)
    assert manifest["pilot_only"] is True
    assert manifest["warnings"] == []
    assert load_prepared(tmp_path / "dataset")[0] == manifest
    with pytest.raises(FileExistsError):
        prepare_dataset(rows, tmp_path / "dataset", 10)


def test_identical_reference_and_video_connect_different_group_ids():
    rows = seed_examples()
    first = deepcopy(rows[0])
    first["group_id"] = "one"
    second = deepcopy(rows[1])
    second["group_id"] = "two"
    third = deepcopy(rows[-1])
    third["source_video_id"] = "same-video"
    second["source_video_id"] = "same-video"
    splits = grouped_split([first, second, third] + rows[6:-1], 0)
    where = {row["example_id"]: name for name, group in splits.items() for row in group}
    assert where[first["example_id"]] == where[second["example_id"]] == where[third["example_id"]]


def test_dataset_tampering_is_rejected(tmp_path):
    prepare_dataset(seed_examples(), tmp_path / "dataset")
    path = tmp_path / "dataset" / "train.json"
    path.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError):
        load_prepared(tmp_path / "dataset")


def _sources(tmp_path):
    path = tmp_path / "sources.json"
    write_json(path, [{"challengeId": "CH000001", "challengeText": "Your pawns cannot capture.",
                      "reviewStatus": "included", "isValidated": True, "sourceVideoId": "video-one"},
                     {"challengeId": "CH000002", "challengeText": "You cannot castle.",
                      "reviewStatus": "included", "isValidated": True, "needsOversight": True},
                     {"challengeId": "CH000003", "challengeText": "You cannot capture.",
                      "reviewStatus": "excluded", "isValidated": True}])
    return path


def test_sources_remain_unchanged_and_candidates_are_not_labels(tmp_path):
    source = _sources(tmp_path)
    before = source.read_bytes()
    audit = audit_sources(source)
    queue = make_queue(source)
    assert audit["eligible_reviewed_texts"] == 1
    assert audit["records_with_grammar_fields"] == 0
    assert queue[0]["target"] is None
    assert queue[0]["review_status"] == "pending"
    assert queue[0]["candidate"]["status"] == "translated"
    with pytest.raises(ValueError):
        prepare_dataset(queue, tmp_path / "bad", sources=source)
    assert source.read_bytes() == before


def test_approval_needs_fixtures_reviewer_and_current_text(tmp_path):
    source = _sources(tmp_path)
    queue = tmp_path / "queue.json"
    write_json(queue, make_queue(source))
    reference = seed_examples()[0]
    result = tmp_path / "result.json"
    write_json(result, reference["target"])
    fixtures = tmp_path / "fixtures.json"
    write_json(fixtures, reference["fixtures"])
    kwargs = dict(queue=queue, example_id="CH000001", result_path=result, reviewer="Test Reviewer",
                  group="pawn-restrictions", fixtures=fixtures, previous=None, sources=source)
    approved = approve_label(**kwargs)
    assert approved[0]["review_status"] == "approved"
    with pytest.raises(ValueError):
        approve_label(**{**kwargs, "fixtures": None})
    with pytest.raises(ValueError):
        approve_label(**{**kwargs, "reviewer": ""})
    raw = json.loads(source.read_text(encoding="utf-8"))
    raw[0]["challengeText"] = "Your opponent's pawns cannot capture."
    source.write_text(json.dumps(raw), encoding="utf-8")
    with pytest.raises(ValueError, match="Stale"):
        approve_label(**kwargs)


def test_fixture_labels_are_independent_checks():
    example = deepcopy(seed_examples()[0])
    example["fixtures"][0]["violated"] = True
    with pytest.raises(ValueError, match="disagrees"):
        validate_example(example)
    example = deepcopy(seed_examples()[0])
    example["fixtures"][0]["move"] = "e2e5"
    with pytest.raises(ValueError, match="not legal"):
        validate_example(example)


def test_export_is_exclusive_and_usable_by_game(tmp_path):
    from chess_app.core import ChessGame
    import chess
    result = TemplateTranslator().translate("Your pawns cannot capture.")
    path = tmp_path / "challenge.grammar"
    export_rules(result, "Your pawns cannot capture.", "Reviewer", path)
    game = ChessGame(path.read_text(), challenged_color=chess.WHITE)
    assert "e2e4" in game.snapshot().compliant_moves
    with pytest.raises(ValueError, match="overwrite"):
        export_rules(result, "Your pawns cannot capture.", "Reviewer", path)
    with pytest.raises(ValueError):
        export_rules(TranslationResult("ambiguous", reason="unclear"), "unclear", "Reviewer", tmp_path / "bad")


def test_cli_offline_workflow(tmp_path, capsys):
    assert main(["prepare", "--include-seeds", "--output", str(tmp_path / "dataset")]) == 0
    assert main(["evaluate", "--dataset", str(tmp_path / "dataset"), "--output", str(tmp_path / "report.json")]) == 0
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["split"] == "validation"
    assert report["metrics"]["fixture_accuracy"] == 1
    assert main(["translate", "Your pawns cannot capture.", "--output", str(tmp_path / "candidate.json")]) == 0
    with pytest.raises(SystemExit):
        main(["translate", "You cannot capture.", "--output", str(tmp_path / "candidate.json")])


def test_interactive_local_model_loads_once_and_continues_after_invalid_generation(monkeypatch, capsys):
    import importlib
    cli = importlib.import_module("chess_app.nlp.__main__")
    loads = []
    calls = []

    class FakeLocalModel:
        def translate(self, text):
            calls.append(text)
            if text == "bad generation":
                raise ValueError("Invalid generated grammar")
            return TemplateTranslator().translate(text)

    def load(args):
        assert args.backend == "seq2seq"
        loads.append(args.checkpoint)
        return FakeLocalModel()

    texts = iter(["Only capture with pawns.", "bad generation", "Your pawns cannot capture.", ""])
    monkeypatch.setattr(cli, "_translator", load)
    monkeypatch.setattr("builtins.input", lambda prompt: next(texts))
    assert main(["interactive", "--checkpoint", "local-checkpoint"]) == 0
    assert len(loads) == 1
    assert calls == ["Only capture with pawns.", "bad generation", "Your pawns cannot capture."]
    output = capsys.readouterr().out
    assert "Invalid generated grammar" in output
    assert output.count('"status": "translated"') == 2


def test_training_refuses_seed_data_before_loading_optional_libraries(tmp_path):
    from chess_app.nlp.training import train
    prepare_dataset(seed_examples(), tmp_path / "dataset")
    with pytest.raises(ValueError, match="allow-seed-data"):
        train(tmp_path / "dataset", tmp_path / "model")
    assert not (tmp_path / "model").exists()


def test_checkpoint_ties_use_validation_loss_without_overruling_generation_quality():
    from chess_app.nlp.training import checkpoint_score
    failed = {"macro_balanced_behavior_accuracy": 0, "false_acceptance_rate": 0,
              "status_accuracy": 0, "canonical_match_rate": 0}
    assert checkpoint_score(failed, 1) > checkpoint_score(failed, 4)
    correct = {"macro_balanced_behavior_accuracy": 1, "false_acceptance_rate": 0,
               "status_accuracy": 1, "canonical_match_rate": 1}
    assert checkpoint_score(correct, 10) > checkpoint_score(failed, .1)


def test_checkpoint_selection_prefers_correct_or_abstain_over_allowing_everything():
    from chess_app.nlp.training import checkpoint_score
    rows = seed_examples()
    references = {row["text"]: row for row in rows}

    class AllowEverything:
        def translate(self, text):
            return TranslationResult("translated", ("CHALLENGE(FORBID(NEQ(ACTOR(T),ACTOR(T))))",))

    class CorrectOrAbstain:
        def translate(self, text):
            row = references[text]
            if row["group_id"] in {"self_pawn_captures", "pawn_captures_only", "pieces_a_file"}:
                return TranslationResult("ambiguous", reason="Requires review")
            return TranslationResult.from_dict(row["target"])

    permissive = evaluate_examples(rows, AllowEverything())["metrics"]
    selective = evaluate_examples(rows, CorrectOrAbstain())["metrics"]
    assert permissive["macro_behavior_accuracy"] > selective["macro_behavior_accuracy"]
    assert permissive["macro_balanced_behavior_accuracy"] == .5
    assert checkpoint_score(selective, 1) > checkpoint_score(permissive, 1)


def test_checkpoint_selection_penalizes_false_acceptance_with_equal_move_behavior():
    from chess_app.nlp.training import checkpoint_score
    metrics = {"macro_balanced_behavior_accuracy": .8, "false_acceptance_rate": 0,
               "status_accuracy": .9, "canonical_match_rate": .7}
    assert checkpoint_score(metrics, 5) > checkpoint_score({**metrics, "false_acceptance_rate": .5}, .1)


@pytest.mark.parametrize("raw,finished", [("TRANSLATED FORBID CAPTURE(SELF)", True),
                                         ("TRANSLATED FORBID CAPTURE(T)", False)])
def test_raw_inspection_exposes_errors_without_accepting_invalid_rules(raw, finished):
    from chess_app.nlp.model import Seq2SeqTranslator
    translator = object.__new__(Seq2SeqTranslator)
    translator.generate_text = lambda text: (raw, finished)
    report = translator.inspect("You cannot capture.")
    assert report["raw_generation"] == raw
    assert report["finished"] == finished
    assert report["translation"] is None
    assert report["validation_error"]
    with pytest.raises(ValueError):
        translator.translate("You cannot capture.")


def test_grammar_size_and_serialization_match_ppo_when_available():
    pytest.importorskip("gymnasium")
    from chess_app.rl.observations import MAX_GRAMMAR_BYTES, grammar_text
    from chess_app.nlp.contracts import MAX_GRAMMAR_BYTES as limit
    assert limit == MAX_GRAMMAR_BYTES
    for example in seed_examples():
        result = TranslationResult.from_dict(example["target"])
        if result.status == "translated":
            assert grammar_text(result.compile()) == result.grammar
