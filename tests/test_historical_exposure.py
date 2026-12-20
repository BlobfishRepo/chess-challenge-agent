from chess_app.nlp.historical_exposure import ExposureBuilder, audit_candidate


def test_exposure_separates_exact_and_training_structure_overlap():
    grammar = "CHALLENGE(ACHIEVE(AND(EQ(ACTOR(T),SELF),CAPTURE(T))))"
    builder = ExposureBuilder()
    builder.add("validation", [{"text": "Make a capture.", "target": {"status": "translated", "rules": [grammar]}}],
                role="validation", training=False)
    builder.add("training", [{"text": "Take something.", "target": {"status": "translated", "rules": [grammar]}}],
                role="training", training=True)
    audit = audit_candidate(builder.result(), text="Completely new wording.", grammar=grammar)
    assert audit["exact_target_overlap"]
    assert audit["structural_overlap"]
    assert audit["training_structural_overlap"]
    assert not audit["eligible_exact"]


def test_exposure_reports_missing_sources():
    builder = ExposureBuilder(); builder.gap("archive:x", "unavailable")
    result = builder.result()
    assert result["counts"]["gaps"] == 1
    assert result["gaps"] == [{"source": "archive:x", "reason": "unavailable"}]
