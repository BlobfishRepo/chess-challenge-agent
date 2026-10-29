import json

import pytest

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.__main__ import main
from chess_app.nlp.contracts import TranslationResult, normalize_text
from chess_app.nlp.dataset import load_prepared, validate_example
from chess_app.nlp.synthetic import (
    RULE_FAMILIES, SyntheticConfig, coverage_report, generate_examples,
    import_external_paraphrases, split_examples, validate_synthetic_rows,
    write_generated_dataset, write_splits,
)


def test_generation_is_deterministic_canonical_and_has_provenance():
    config = SyntheticConfig(count=36, seed=17, paraphrases_per_target=3)
    first, first_rejections = generate_examples(config)
    second, second_rejections = generate_examples(config)
    assert first == second and first_rejections == second_rejections
    assert len({normalize_text(row["text"]) for row in first}) == 36
    assert len({row["meaning_id"] for row in first}) == 12
    for row in first:
        validate_example(row)
        result = TranslationResult.from_dict(row["target"])
        assert challenge_text(validate_challenge(parse_challenge(result.grammar))) == result.grammar
        assert row["provenance"] == "deterministic_synthetic"
        assert row["review_status"] == "machine_checked" and row["human_reviewed"] is False
        assert row["validation"]["structural"] and row["validation"]["semantic_sanity"]


@pytest.mark.parametrize("family", RULE_FAMILIES)
def test_every_rule_family_has_exact_semantic_wording(family):
    tier = max(3, {"FORBID": 1, "ACHIEVE": 1, "AT_END": 2, "WITHIN": 2}.get(family, 3))
    rows, _ = generate_examples(SyntheticConfig(count=3, seed=100 + RULE_FAMILIES.index(family),
                                                 tiers=(tier,), rule_families=(family,),
                                                 paraphrases_per_target=3))
    grammar = TranslationResult.from_dict(rows[0]["target"]).grammar
    assert validate_challenge(parse_challenge(grammar)).rules[0].kind == family
    joined = " ".join(row["text"].lower() for row in rows)
    if family in {"WITHIN", "WITHIN_AFTER", "EACH_BLOCK"}: assert "individual pl" in joined
    if family == "WHEN": assert "next individual turn" in joined and "triggering turn does not count" in joined
    if family == "BEFORE": assert "not required" in joined
    if family == "EACH_BLOCK": assert "incomplete final block is exempt" in joined


def test_configuration_controls_tiers_operators_pieces_and_distribution():
    rows, _ = generate_examples(SyntheticConfig(
        count=24, seed=5, paraphrases_per_target=3, tiers=(1,), rule_families=("FORBID",),
        operator_families=("event",), piece_types=("KNIGHT",), piece_groups=(),
    ))
    report = coverage_report(rows)
    assert report["complexity_tier_distribution"] == {"1": 24}
    assert report["rule_family_distribution"] == {"FORBID": 24}
    assert not ({"EVER_OCCURRED", "COUNT_EVENTS", "EXISTS"} & set(report["operator_distribution"]))
    assert all(row["generation"]["complexity_tier"] == 1 for row in rows)


def test_multi_rule_generation_and_coverage_report_all_families():
    rows, rejected = generate_examples(SyntheticConfig(count=180, seed=2026, paraphrases_per_target=3))
    report = coverage_report(rows, rejected)
    assert set(report["rule_family_distribution"]) == set(RULE_FAMILIES)
    assert report["multi_rule_examples"] > 0
    multi = next(row for row in rows if row["generation"]["rule_count"] > 1)
    assert len(TranslationResult.from_dict(multi["target"]).compile().rules) > 1
    assert "independent" in multi["text"].lower()


@pytest.fixture
def generated_rows():
    return generate_examples(SyntheticConfig(count=90, seed=42, paraphrases_per_target=3))[0]


@pytest.mark.parametrize("protocol", ["unseen-wording", "unseen-parameters", "unseen-combinations", "unseen-structures"])
def test_controlled_splits_are_reproducible_and_isolated(generated_rows, protocol):
    first = split_examples(generated_rows, protocol, 9)
    second = split_examples(list(reversed(generated_rows)), protocol, 9)
    assert first == second
    texts = [{normalize_text(row["text"]) for row in first[name]} for name in ("train", "validation", "test")]
    assert all(not left & right for index, left in enumerate(texts) for right in texts[index + 1:])
    meanings = [{row["meaning_id"] for row in first[name]} for name in ("train", "validation", "test")]
    if protocol == "unseen-wording": assert meanings[0] & meanings[1] & meanings[2]
    else: assert all(not left & right for index, left in enumerate(meanings) for right in meanings[index + 1:])


def test_split_manifest_loads_through_existing_training_loader(tmp_path, generated_rows):
    output = tmp_path / "splits"
    manifest = write_splits(generated_rows, output, "unseen-structures", 4)
    loaded_manifest, splits = load_prepared(output)
    assert loaded_manifest == manifest
    assert sum(map(len, splits.values())) == len(generated_rows)
    assert all(row["target"]["status"] == "translated" for row in splits["train"])


def test_insufficient_wording_variants_and_external_paraphrase_validation():
    rows = generate_examples(SyntheticConfig(count=6, seed=3, paraphrases_per_target=2))[0]
    with pytest.raises(ValueError, match="three paraphrases"):
        split_examples(rows, "unseen-wording", 0)
    parent = rows[0]
    imported = import_external_paraphrases(rows, [{"parent_example_id": parent["example_id"],
                                                    "text": "Externally proposed wording that still requires review."}])
    candidate = imported[-1]
    assert candidate["provenance"] == "external_paraphrase"
    assert candidate["validation"]["level"] == "structural" and not candidate["human_reviewed"]


def test_manifest_reproducibility_cli_and_no_overwrite(tmp_path, capsys):
    first, second = tmp_path / "first", tmp_path / "second"
    config = SyntheticConfig(count=30, seed=11, paraphrases_per_target=3)
    assert write_generated_dataset(first, config) == write_generated_dataset(second, config)
    assert (first / "examples.json").read_bytes() == (second / "examples.json").read_bytes()
    with pytest.raises(FileExistsError): write_generated_dataset(first, config)
    assert main(["validate-dataset", "--input", str(first)]) == 0
    assert main(["dataset-report", "--input", str(first)]) == 0
    assert main(["inspect-dataset", "--input", str(first), "--limit", "2"]) == 0
    split = tmp_path / "cli-split"
    assert main(["split-dataset", "--input", str(first), "--protocol", "unseen-wording",
                 "--seed", "2", "--output", str(split)]) == 0
    assert load_prepared(split)[0]["protocol"] == "synthetic_unseen_wording_v1"


def test_validation_rejects_tampering():
    rows = generate_examples(SyntheticConfig(count=3, seed=8, paraphrases_per_target=3))[0]
    validate_synthetic_rows(rows)
    altered = json.loads(json.dumps(rows))
    altered[0]["text"] = altered[1]["text"]
    altered[0]["text_sha256"] = altered[1]["text_sha256"]
    with pytest.raises(ValueError, match="Duplicate synthetic"):
        validate_synthetic_rows(altered)
