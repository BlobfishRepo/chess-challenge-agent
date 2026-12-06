from pathlib import Path
from types import SimpleNamespace

import pytest

from chess_app.nlp.beam_evaluation import assess_ranked, ranked_metrics
from chess_app.nlp.constrained_decoding import BeamGrammarLogitsMask, PrefixAllowedTokens
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.model import Seq2SeqTranslator, validate_beam_options


@pytest.mark.parametrize("grammar_aware", [False, True])
def test_mask_follows_reordered_prefixes_and_isolates_invalid_rows(grammar_aware):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    path = Path("runs/expanded-synthesis-base-native-30ep-v1/best")
    if not path.is_dir():
        pytest.skip("local native tokenizer unavailable")
    tokenizer = transformers.AutoTokenizer.from_pretrained(path, local_files_only=True)
    if grammar_aware:
        from chess_app.nlp.training import add_grammar_tokens

        add_grammar_tokens(tokenizer)
    constraint = PrefixAllowedTokens(tokenizer)
    mask = BeamGrammarLogitsMask(constraint, torch)

    def encode(text):
        return [tokenizer.pad_token_id, *tokenizer(text, add_special_tokens=False)["input_ids"]]

    complete = encode("TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))")
    partial = encode("TRANSLATED CHALLENGE(FORBID(CAPTURE(")
    rejection = encode("AMBIGUOUS Need a side")
    invalid = encode("XYZ")
    rows = [complete, partial, rejection, invalid, [*complete, tokenizer.eos_token_id]]
    width = max(map(len, rows))
    padded = torch.tensor([r + [tokenizer.pad_token_id] * (width - len(r)) for r in rows])
    logits = torch.zeros((len(rows), len(tokenizer)))
    result = mask(padded, logits)
    assert torch.isfinite(result[0, tokenizer.eos_token_id])
    assert torch.isneginf(result[1, tokenizer.eos_token_id])
    assert torch.isfinite(result[2, tokenizer.eos_token_id])
    assert torch.isneginf(result[3]).all()
    assert torch.isfinite(result[4]).sum() == 1
    permutation = torch.tensor([3, 1, 4, 0, 2])
    assert torch.equal(mask(padded[permutation], logits[permutation]), result[permutation])


def test_candidate_dedup_keeps_raw_rank_and_refuses_unfinished_translation():
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.max_output_tokens = 2
    translator.tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda ids, **_: {
        2: "TRANSLATED CHALLENGE(FORBID(CHECK(T)))",
        3: "TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))",
        4: "AMBIGUOUS Missing side",
    }[ids[1]])
    candidates = [translator._candidate(tokens, score, True) for tokens, score in [
        ([0, 2, 1, 0], -.1), ([0, 2, 1], -.2), ([0, 3, 1], -.3),
        ([0, 3, 0], -.4), ([0, 4, 1], -.5),
    ]]
    reference = TranslationResult("translated", ("CHALLENGE(FORBID(CAPTURE(T)))",))
    report = assess_ranked(candidates, reference)
    assert report["first_correct_rank"] == 3
    assert report["distinct_executable"] == 2
    assert report["candidates"][1]["duplicate_executable"]
    assert report["candidates"][3]["truncated"] and not report["candidates"][3]["executable"]
    assert report["candidates"][4]["status"] == "ambiguous"
    assert [candidate["sequence_score"] for candidate in report["candidates"]] == [-.1, -.2, -.3, -.4, -.5]
    metrics = ranked_metrics([dict(report, latency_seconds=.2)])
    assert (metrics["top1_exact"], metrics["oracle_exact"], metrics["candidate_truncated"]) == (0, 1, 1)


def test_grammar_aware_status_without_space_is_syntax_valid():
    target = TranslationResult("translated", ("CHALLENGE(FORBID(CHECK(T)))",))
    candidate = {"translation": target.to_dict(), "raw_generation": "TRANSLATEDCHALLENGE (FORBID (CHECK (T)))"}
    result = assess_ranked([candidate], target)["candidates"][0]
    assert result["syntax_valid"] and result["static_valid"] and result["executable"]


@pytest.mark.parametrize("width,count,constrained", [(0, 1, True), (3, 4, True), (3, 1, False)])
def test_reject_invalid_beam_options(width, count, constrained):
    with pytest.raises(ValueError):
        validate_beam_options(width, count, constrained)


def test_beam_api_uses_backend_order_and_skips_placeholders():
    torch = pytest.importorskip("torch")
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.torch = torch
    translator.constrained_decoding = True
    translator.max_output_tokens = 2
    translator._encode = lambda text: {"input_ids": torch.tensor([[9]])}
    translator._constraint = lambda: SimpleNamespace(reset=lambda: None)
    translator.tokenizer = SimpleNamespace(eos_token_id=1, decode=lambda ids, **_: {
        2: "TRANSLATED CHALLENGE(FORBID(CHECK(T)))",
        3: "TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))",
    }[ids[1]])

    def generate(**kwargs):
        assert kwargs["num_beams"] == kwargs["num_return_sequences"] == 3
        assert kwargs["early_stopping"] is False
        assert isinstance(kwargs["logits_processor"][0], BeamGrammarLogitsMask)
        return SimpleNamespace(sequences=torch.tensor([[0, 2, 1], [0, 3, 1], [0, 0, 0]]),
                               sequences_scores=torch.tensor([-.1, -.2, -torch.inf]), scores=(None, None))

    translator.model = SimpleNamespace(generate=generate)
    result = translator.inspect_candidates("Avoid capture", beam_width=3, candidate_count=3)
    assert [row["translation"]["rules"][0] for row in result] == [
        "CHALLENGE(FORBID(CHECK(T)))", "CHALLENGE(FORBID(CAPTURE(T)))"]


def test_scored_width_one_uses_same_greedy_path_and_sequence():
    torch = pytest.importorskip("torch")
    translator = Seq2SeqTranslator.__new__(Seq2SeqTranslator)
    translator.torch = torch
    translator.constrained_decoding = True
    translator.max_output_tokens = 2
    translator._encode = lambda text: {"input_ids": torch.tensor([[9]])}
    translator._constraint = lambda: SimpleNamespace(reset=lambda: None)
    translator.tokenizer = SimpleNamespace(
        eos_token_id=1, decode=lambda ids, **_: "TRANSLATED CHALLENGE(FORBID(CAPTURE(T)))")
    tokens = torch.tensor([[0, 2, 1]])

    def generate(**kwargs):
        assert kwargs["num_beams"] == 1 and kwargs["do_sample"] is False
        assert kwargs["logits_processor"] == [translator._grammar_logits_mask]
        if kwargs.get("output_logits"):
            return SimpleNamespace(sequences=tokens, logits=(torch.zeros((1, 4)), torch.zeros((1, 4))))
        return tokens

    translator.model = SimpleNamespace(generate=generate)
    legacy, finished = translator.generate_text("No captures")
    result, = translator.inspect_candidates("No captures")
    assert finished and result["finished"] and legacy == result["raw_generation"]
    assert result["token_ids"] == tokens[0].tolist()
    assert result["sequence_score"] == pytest.approx(-1.386294)


def test_identifier_shortcut_matches_full_trie_walk_near_cap(monkeypatch):
    from chess_app.nlp.constrained_decoding import GrammarPrefixRecognizer

    class Tokenizer:
        eos_token_id, pad_token_id, unk_token_id = 1, 0, 2
        pieces = ["", "", "", "TRANSLATED CHALLENGE(FORBID(EXISTS(", "m", "_T", "X",
                  "7", "m,", " ", "MANS", "(", ")", "!!", "z9", "m4)", "X9q", ",MANS("]

        def __len__(self):
            return len(self.pieces)

        def convert_ids_to_tokens(self, token_id):
            return self.pieces[token_id]

        def convert_tokens_to_string(self, tokens):
            return "".join(tokens)

    for budget in (28, 31, 36, 512):
        fast = PrefixAllowedTokens(Tokenizer(), GrammarPrefixRecognizer(budget))
        slow = PrefixAllowedTokens(Tokenizer(), GrammarPrefixRecognizer(budget))
        monkeypatch.setattr(slow.recognizer, "binder_extension_budget", lambda prefix: 0)
        for prefix in ([0, 3, 4], [0, 3, 4, 5]):
            assert fast(0, prefix) == slow(0, prefix)


def test_cached_lexer_and_binding_match_uncached_states():
    from chess_app.nlp.constrained_decoding import GrammarPrefixRecognizer

    fast = GrammarPrefixRecognizer()
    uncached = GrammarPrefixRecognizer()
    uncached._lex = uncached._lex_uncached
    uncached._scoped_variables = uncached._variable_context
    examples = (
        "TRANSLATED CHALLENGE(FORBID(EXISTS(m,MANS(SELF,PAWN),ATTACKED(m))))",
        "TRANSLATED CHALLENGE(AT_END(EQ(COUNT_MANS(OPP,KNIGHT), +1.5)))",
        "TRANSLATEDCHALLENGE ( FORBID ( EQ ( FROM ( T ) , a4 ) ) )",
        "TRANSLATED CHALLENGE(FORBID(EXISTS(m,MANS(SELF,PAWN),ATTACKED(n))))",
        "TRANSLATED CHALLENGE(WITHIN(1. ,CAPTURE(T)))",
    )
    for text in examples:
        for length in range(len(text) + 1):
            prefix = text[:length]
            assert fast.status(prefix) == uncached.status(prefix)
