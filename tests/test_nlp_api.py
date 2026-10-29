"""Offline API adapter checks. These tests make no model-quality claim."""

from copy import deepcopy
import io
import json
from urllib.error import HTTPError, URLError

import pytest

from chess_app.nlp import api
from chess_app.nlp.__main__ import main
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.templates import TemplateTranslator


def _response(result=None):
    result = result or TemplateTranslator().translate("Only capture with pawns.").to_dict()
    return {"status": "completed", "output": [{"type": "message", "status": "completed",
            "content": [{"type": "output_text", "text": json.dumps(result)}]}],
            "usage": {"input_tokens": 123, "output_tokens": 45}}


def _mock_transport(monkeypatch, response):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-only")
    captured = []

    def transport(request, timeout):
        captured.append((request, timeout))
        return io.BytesIO(json.dumps(response).encode("utf-8"))

    monkeypatch.setattr(api, "urlopen", transport)
    return captured


def test_api_request_uses_strict_schema_and_existing_grammar_validation(monkeypatch):
    captured = _mock_transport(monkeypatch, _response())
    translator = api.OpenAITranslator("test-model")
    result = translator.translate("You may capture only with pawns.")
    assert result == TemplateTranslator().translate("Only capture with pawns.")
    assert result.compile()
    request, timeout = captured[0]
    payload = json.loads(request.data)
    assert request.full_url == api.ENDPOINT
    assert request.get_header("Authorization") == "Bearer test-key-only"
    assert timeout == 60
    assert payload["input"] == "You may capture only with pawns."
    assert payload["model"] == "test-model"
    assert payload["store"] is False
    assert payload["text"]["format"]["strict"] is True
    assert payload["text"]["format"]["schema"]["additionalProperties"] is False
    assert "test-key-only" not in request.data.decode()


@pytest.mark.parametrize("status", ["ambiguous", "unsupported"])
def test_api_preserves_rejections(monkeypatch, status):
    target = TranslationResult(status, reason="Needs context or capabilities").to_dict()
    _mock_transport(monkeypatch, _response(target))
    result = api.OpenAITranslator("test-model").translate("Unclear challenge")
    assert result.status == status
    assert result.rules == ()


@pytest.mark.parametrize("mutation", ["incomplete", "refusal", "invalid_grammar", "extra_field", "multiple", "assumptions"])
def test_api_never_accepts_failed_or_invalid_generation(monkeypatch, mutation):
    response = _response()
    if mutation == "incomplete":
        response["status"] = "incomplete"
    elif mutation == "refusal":
        response["output"][0]["content"] = [{"type": "refusal", "refusal": "Cannot answer"}]
    elif mutation == "multiple":
        response["output"].append(deepcopy(response["output"][0]))
    else:
        target = json.loads(response["output"][0]["content"][0]["text"])
        if mutation == "invalid_grammar":
            target["rules"] = ["CHALLENGE(FORBID(CAPTURE(SELF)))"]
        elif mutation == "extra_field":
            target["approved"] = True
        else:
            target["assumptions"] = ["Assume SELF"]
        response["output"][0]["content"][0]["text"] = json.dumps(target)
    _mock_transport(monkeypatch, response)
    translator = api.OpenAITranslator("test-model")
    with pytest.raises(ValueError):
        translator.translate("Only capture with pawns.")
    diagnostic = translator.inspect("Only capture with pawns.")
    assert diagnostic["translation"] is None
    assert diagnostic["validation_error"]
    if mutation == "invalid_grammar":
        assert "CAPTURE(SELF)" in diagnostic["raw_generation"]


def test_api_requires_credentials_and_model_before_network(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        api.OpenAITranslator("test-model")
    with pytest.raises(ValueError, match="api-model"):
        api.OpenAITranslator("")


def test_api_input_is_never_silently_truncated(monkeypatch):
    captured = _mock_transport(monkeypatch, _response())
    translator = api.OpenAITranslator("test-model")
    for text in ("", "x" * 8001):
        with pytest.raises(ValueError):
            translator.translate(text)
    assert not captured


@pytest.mark.parametrize("error", [HTTPError(api.ENDPOINT, 401, "test-key-only", {}, None),
                                  URLError("test-key-only")])
def test_api_transport_errors_do_not_echo_credentials(monkeypatch, error):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key-only")

    def fail(request, timeout):
        raise error

    monkeypatch.setattr(api, "urlopen", fail)
    with pytest.raises(ValueError) as problem:
        api.OpenAITranslator("test-model").translate("Only capture with pawns.")
    assert "test-key-only" not in str(problem.value)


def test_api_cli_outputs_a_normal_candidate(monkeypatch, tmp_path, capsys):
    _mock_transport(monkeypatch, _response())
    path = tmp_path / "candidate.json"
    assert main(["translate", "Only capture with pawns.", "--backend", "openai",
                 "--api-model", "test-model", "--output", str(path)]) == 0
    result = TranslationResult.from_dict(json.loads(path.read_text()))
    assert result == TemplateTranslator().translate("Only capture with pawns.")


def test_existing_output_is_refused_before_a_billable_request(monkeypatch, tmp_path):
    captured = _mock_transport(monkeypatch, _response())
    path = tmp_path / "existing.json"
    path.write_text("preserve me")
    with pytest.raises(SystemExit):
        main(["translate", "Only capture with pawns.", "--backend", "openai",
              "--api-model", "test-model", "--output", str(path)])
    assert not captured
    assert path.read_text() == "preserve me"
