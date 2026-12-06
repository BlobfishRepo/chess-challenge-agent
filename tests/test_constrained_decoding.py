from pathlib import Path

import pytest

from chess_app.nlp.constrained_decoding import ConstrainedDecodingError, GrammarPrefixRecognizer, PrefixAllowedTokens
from chess_app.nlp.constrained_evaluation import compare_decoding
from chess_app.nlp.contracts import TranslationResult


@pytest.fixture(scope="module")
def recognizer():
    return GrammarPrefixRecognizer()


@pytest.mark.parametrize("text", [
    "TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))",
    "TRANSLATEDCHALLENGE (FORBID (CAPTURE(T)))",
    "TRANSLATED CHALLENGE(FORBID(AND(CAPTURE(T),NOT(CHECK(T)))))",
    "TRANSLATED CHALLENGE(WITHIN_AFTER(3,CAPTURE(T),CHECK(T)))",
    "TRANSLATED CHALLENGE(FORBID(EXISTS(m,MANS(SELF,PAWN),ATTACKED(m))))",
    "TRANSLATED CHALLENGE(SEQUENCE(CAPTURE(T),CHECK(T),CASTLE(T)))",
])
def test_complete_valid_typed_grammar(recognizer, text):
    assert recognizer.status(text) == (True, True)
    assert recognizer.validate_complete(text)


@pytest.mark.parametrize("text", [
    "", "TRANS", "TRANSLATED ", "TRANSLATED CHALL", "TRANSLATEDCHALL",
    "TRANSLATED CHALLENGE(FORBID(AND(CAPTURE(T),",
    "TRANSLATED CHALLENGE(FORBID(EXISTS(man,MANS(SELF,PAWN),ATTACK",
])
def test_valid_incomplete_prefixes(recognizer, text):
    assert recognizer.status(text) == (True, False)


@pytest.mark.parametrize("text", [
    "GARBAGE", "TRANSLATEDX ",
    "T ", "T ),AND(EQ(T),burger", "AMB reason", "UNSUP\n",
    "TRANSLATED CHALLENGE(FORBID(FROM(T)))",
    "TRANSLATED CHALLENGE(FORBID(NOT(CAPTURE(T),CHECK(T))))",
    "TRANSLATED CHALLENGE(FORBID(CAPTURE(SELF)))",
    "TRANSLATED CHALLENGE(WITHIN(0,CAPTURE(T)))",
    "TRANSLATED CHALLENGE(FORBID(EQ(SELF,PAWN)))",
])
def test_invalid_prefixes_arity_and_types(recognizer, text):
    assert recognizer.status(text)[0] is False


def test_square_prefix_does_not_fall_through_to_number(recognizer):
    prefix = "TRANSLATED CHALLENGE(FORBID(EQ(TO(T),"
    assert recognizer.status(prefix + "g")[0] is True
    assert recognizer.status(prefix + "g4" + ")))") == (True, True)
    assert recognizer.status(prefix + "4")[0] is False
    assert recognizer.status(prefix + "400000000000000000")[0] is False


def test_quantifier_variables_are_scoped(recognizer):
    assert recognizer.status("TRANSLATED CHALLENGE(FORBID(ATTACKED(unbound))")[0] is False
    assert recognizer.status("TRANSLATED CHALLENGE(FORBID(EXISTS(man,MANS(SELF,PAWN),ATTACKED(man))))") == (True, True)
    assert recognizer.status("TRANSLATED CHALLENGE(FORBID(EXISTS(man,MANS(SELF,PAWN),ATTACKED(other))))")[0] is False


def test_eos_only_for_complete_output():
    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0
        decoder_start_token_id = 0
        unk_token_id = 2
        pieces = {0: "<pad>", 1: "</s>", 2: "<unk>", 3: "▁TRANSLATED", 4: "▁CHALLENGE",
                  5: "(", 6: "FORBID", 7: "(", 8: "CAPTURE", 9: "(", 10: "T", 11: ")))",
                  12: "X"}
        def __len__(self): return len(self.pieces)
        def convert_ids_to_tokens(self, token_id): return self.pieces[token_id]
        def convert_tokens_to_string(self, tokens): return tokens[0].replace("▁", "")

    constraint = PrefixAllowedTokens(Tokenizer())
    incomplete = [0, 3, 4, 5, 6, 7]
    assert 1 not in constraint(0, incomplete)
    complete = incomplete + [8, 9, 10, 11]
    assert 1 in constraint(0, complete)
    assert 12 not in constraint(0, incomplete)


def test_byte_limit_uses_serialized_grammar_not_added_token_spacing():
    grammar = "CHALLENGE(FORBID(CAPTURE(T)))"
    spaced = "TRANSLATEDCHALLENGE   (   FORBID   (   CAPTURE   (   T   )   )   )"
    assert GrammarPrefixRecognizer(len(grammar)).validate_complete(spaced) == grammar
    assert GrammarPrefixRecognizer(len(grammar) - 1).status(spaced) == (False, False)


def test_free_text_reason_bypasses_grammar_cache_without_early_eos():
    class Tokenizer:
        eos_token_id = 1
        pad_token_id = 0
        unk_token_id = 2
        pieces = ["<pad>", "</s>", "<unk>", "AMBIGUOUS", " ", "reason", "a word",
                  "T", "RANSLATED"]

        def __len__(self):
            return len(self.pieces)

        def convert_ids_to_tokens(self, token_id):
            return self.pieces[token_id]

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

    adapter = PrefixAllowedTokens(Tokenizer())
    assert adapter(0, [3]) == [4]
    assert set(adapter(0, [3, 4])) == {3, 4, 5, 6, 7, 8}
    assert set(adapter(0, [3, 4, 5])) == {1, 3, 4, 5, 6, 7, 8}
    assert not adapter.recognizer._status_cache
    assert not adapter._cache
    assert adapter(0, [7]) == [8]
    with pytest.raises(ConstrainedDecodingError, match="invalid constrained prefix"):
        adapter(0, [7, 4])


def test_greedy_tensor_mask_matches_stock_prefix_processor():
    torch = pytest.importorskip("torch")
    processors = pytest.importorskip("transformers.generation.logits_process")
    from chess_app.nlp.constrained_decoding import GreedyGrammarLogitsMask

    class Adapter:
        _reason_tokens = [3, 4, 5]
        _reason_tokens_with_eos = [1, 3, 4, 5]

        def __call__(self, batch_id, prefix):
            return self._reason_tokens_with_eos if len(prefix) > 1 else [4]

    adapter = Adapter()
    stock = processors.PrefixConstrainedLogitsProcessor(adapter, num_beams=1)
    optimized = GreedyGrammarLogitsMask(adapter, torch)
    for prefix in (torch.tensor([[0]]), torch.tensor([[0, 3]])):
        for scores in (torch.arange(6, dtype=torch.float).unsqueeze(0), torch.full((1, 6), -torch.inf)):
            assert torch.equal(optimized(prefix, scores), stock(prefix, scores))
    assert len(optimized._reason_masks) == 1


def test_no_valid_next_token_is_explicit_failure():
    class Tokenizer:
        eos_token_id = 1; pad_token_id = 0; unk_token_id = 2
        pieces = {0: "<pad>", 1: "</s>", 2: "<unk>", 3: "X"}
        def __len__(self): return len(self.pieces)
        def convert_ids_to_tokens(self, token_id): return self.pieces[token_id]
        def convert_tokens_to_string(self, tokens): return tokens[0]
    with pytest.raises(ConstrainedDecodingError, match="No valid next"):
        PrefixAllowedTokens(Tokenizer())(0, [0])


def test_grammar_byte_limit_blocks_overlong_prefix():
    recognizer = GrammarPrefixRecognizer(max_grammar_bytes=10)
    assert recognizer.status("TRANSLATED CHALLENGE(FORBID(")[0] is False


@pytest.mark.parametrize("relative", [
    "artifacts/nlp/01_flan_smallandbase/flan-pilot-2026-e10/best",
    "artifacts/nlp/01_flan_smallandbase/flan-base-pilot-2026-e10/best",
])
def test_available_flan_sentencepiece_boundaries(relative):
    checkpoint = Path(relative)
    if not checkpoint.is_dir(): pytest.skip(f"local checkpoint unavailable: {relative}")
    transformers = pytest.importorskip("transformers")
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    constraint = PrefixAllowedTokens(tokenizer)
    source = "TRANSLATED CHALLENGE(FORBID(AND(CAPTURE(T),CHECK(T))))"
    token_ids = tokenizer(source, add_special_tokens=False).input_ids
    rebuilt = constraint._text(token_ids)
    assert rebuilt == tokenizer.decode(token_ids, skip_special_tokens=True).strip()
    assert constraint.recognizer.status(rebuilt) == (True, True)
    for index in range(1, len(token_ids) + 1):
        assert constraint.recognizer.status(constraint._text(token_ids[:index]))[0]


def test_matched_evaluation_reports_syntax_static_exact_and_failure_metrics():
    expected = "CHALLENGE(FORBID(CAPTURE(T)))"
    class Translator:
        def inspect(self, text, *, constrained):
            raw = f"TRANSLATED {expected}" if constrained else "TRANSLATED CHALLENGE(FORBID(FROM(T)))"
            return {"raw_generation": raw, "finished": True,
                    "validation_error": None if constrained else "type error", "constraint_failure": False}
    rows = [{"example_id": "one", "text": "No captures",
             "target": TranslationResult("translated", (expected,)).to_dict()}]
    report = compare_decoding(Translator(), rows)
    assert report["metrics"]["unconstrained"]["syntax_validity_rate"] == 1
    assert report["metrics"]["unconstrained"]["static_validation_rate"] == 0
    assert report["metrics"]["constrained"]["exact_match_accuracy"] == 1


def test_generation_limit_without_eos_remains_a_reported_failure():
    from chess_app.nlp.model import Seq2SeqTranslator
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.constrained_decoding = False
    translator.generate_text = lambda text, constrained=None: ("TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))", False)
    report = translator.inspect("No captures")
    assert report["finished"] is False
    assert "did not finish with EOS" in report["validation_error"]


def test_translator_uses_constraints_by_default_and_allows_opt_out():
    from chess_app.nlp.model import Seq2SeqTranslator
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.constrained_decoding = True
    calls = []
    translator.generate_text = lambda text, constrained=None: (
        calls.append(constrained) or "TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))", True)
    default_report = translator.inspect("No captures")
    baseline_report = translator.inspect("No captures", constrained=False)
    assert calls == [None, False]
    assert default_report["decoding"] == "grammar_constrained"
    assert baseline_report["decoding"] == "unconstrained"
def test_greedy_mask_ignores_causal_prompt_and_padding():
    import pytest
    torch = pytest.importorskip("torch")
    from chess_app.nlp.constrained_decoding import GreedyGrammarLogitsMask

    class Constraint:
        _reason_tokens = []
        _reason_tokens_with_eos = []

        def __call__(self, batch_id, ids):
            assert batch_id == 0
            return [1] if ids.tolist() == [] else [2] if ids.tolist() == [1] else [3]

    mask = GreedyGrammarLogitsMask(Constraint(), torch, prompt_width=3)
    scores = torch.zeros(1, 4)
    assert mask(torch.tensor([[0, 99, 98]]), scores).argmax().item() == 1
    assert mask(torch.tensor([[0, 99, 98, 1]]), scores).argmax().item() == 2
    assert mask(torch.tensor([[0, 97, 96]]), scores).argmax().item() == 1
