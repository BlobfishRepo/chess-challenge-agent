"""Optional real-transformer smoke test; local random weights, no downloads."""

import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast, T5Config, T5ForConditionalGeneration

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import TranslationResult, model_target
from chess_app.nlp.dataset import prepare_dataset
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.model import Seq2SeqTranslator, input_prompt
from chess_app.nlp.training import make_batch, tokenize_examples, train
from chess_app.nlp.evaluation import _average


class _CharacterChatTokenizer:
    eos_token_id = 0
    chat_template = "native-test-template"

    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt):
        assert tokenize is False and add_generation_prompt is True
        return "<system>" + messages[0]["content"] + "<user>" + messages[1]["content"] + "<assistant>"

    def __call__(self, text, *, add_special_tokens=False, truncation=False):
        assert add_special_tokens is False and truncation is False
        return {"input_ids": [ord(character) for character in text]}

    def decode(self, ids, *, skip_special_tokens=True):
        assert skip_special_tokens is True
        return "".join(chr(value) for value in ids if value)


def test_causal_tokenization_masks_prompt_and_preserves_target():
    from chess_app.nlp.causal import tokenize_causal_examples

    row = seed_examples()[0]
    encoded = tokenize_causal_examples([row], _CharacterChatTokenizer(), 2048, 512)[0]
    boundary = encoded["prompt_tokens"]
    assert boundary > 0
    assert encoded["labels"][:boundary] == [-100] * boundary
    assert encoded["labels"][boundary:] == encoded["input_ids"][boundary:]
    assert encoded["labels"][-1] == _CharacterChatTokenizer.eos_token_id
    with pytest.raises(ValueError, match="Sequence limit"):
        tokenize_causal_examples([row], _CharacterChatTokenizer(), 10, 512)


def test_metric_average_ignores_unavailable_fixture_scores():
    assert _average([None, 1.0, None, 0.0]) == .5
    assert _average([None, None]) is None


def test_grammar_resize_preserves_loaded_untied_head():
    from chess_app.nlp.training import resize_grammar_embeddings

    model = T5ForConditionalGeneration(T5Config(vocab_size=32, d_model=16, d_ff=32,
                                               num_layers=1, num_heads=2, decoder_start_token_id=0))
    model.set_output_embeddings(torch.nn.Linear(16, 32, bias=False))
    model.config.tie_word_embeddings = True
    inputs = model.get_input_embeddings().weight.detach().clone()
    head = model.get_output_embeddings().weight.detach().clone()
    resize_grammar_embeddings(model, 35)
    assert model.get_input_embeddings().num_embeddings == 35
    assert model.get_output_embeddings().out_features == 35
    assert model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr()
    assert torch.equal(model.get_input_embeddings().weight[:32], inputs)
    assert torch.equal(model.get_output_embeddings().weight[:32], head)


def _tiny_checkpoint(path):
    splitter = pre_tokenizers.Whitespace()
    vocabulary = {"<pad>": 0, "</s>": 1, "<unk>": 2}
    for row in seed_examples():
        for text in (input_prompt(row["text"]), model_target(TranslationResult.from_dict(row["target"]))):
            for token, _ in splitter.pre_tokenize_str(text):
                vocabulary.setdefault(token, len(vocabulary))
    backend = Tokenizer(models.WordLevel(vocabulary, unk_token="<unk>"))
    backend.pre_tokenizer = splitter
    backend.post_processor = processors.TemplateProcessing(single="$A </s>", special_tokens=[("</s>", 1)])
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", eos_token="</s>",
                                       unk_token="<unk>", model_input_names=["input_ids", "attention_mask"])
    torch.manual_seed(7)
    model = T5ForConditionalGeneration(T5Config(vocab_size=len(tokenizer), d_model=16, d_kv=8,
                                                d_ff=32, num_layers=1, num_decoder_layers=1, num_heads=2,
                                                dropout_rate=0.0, decoder_start_token_id=0,
                                                pad_token_id=0, eos_token_id=1))
    path.mkdir()
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return model, tokenizer


def test_real_training_save_load_and_validation_only_selection(tmp_path):
    original, tokenizer = _tiny_checkpoint(tmp_path / "initial")
    prepare_dataset(seed_examples(), tmp_path / "dataset")
    result = train(tmp_path / "dataset", tmp_path / "run", model_name=str(tmp_path / "initial"),
                   epochs=1, batch_size=8, seed=7, max_output_tokens=256,
                   allow_seed_data=True, local_files_only=True,
                   registry_root=tmp_path / "isolated-registry")
    assert result["best_epoch"] == 1
    assert result["test_evaluated"] is False
    assert result["last_epoch"] == 1
    assert (tmp_path / "run" / "last" / "model.safetensors").is_file()
    assert result["history"][0]["validation_loss"] > 0
    epoch_report = json.loads((tmp_path / "run" / "epoch-001.json").read_text())
    assert epoch_report["raw_generations"]
    translator = Seq2SeqTranslator(tmp_path / "run" / "best")
    assert not torch.equal(original.shared.weight, translator.model.shared.weight[:len(tokenizer)])
    report = evaluate_examples(seed_examples()[:1], translator)
    assert report["metrics"]["examples"] == 1
    # Random tiny-model output may be invalid; the validator must report it, not crash.
    summary = json.loads((tmp_path / "run" / "training_summary.json").read_text())
    assert summary["history"][0]["training_loss"] > 0
    with pytest.raises(ValueError, match="already exists"):
        train(tmp_path / "dataset", tmp_path / "run", allow_seed_data=True)


def test_training_never_truncates_or_changes_target_meaning(tmp_path):
    _, tokenizer = _tiny_checkpoint(tmp_path / "initial")
    rows = seed_examples()[:2]
    with pytest.raises(ValueError, match="limit"):
        tokenize_examples(rows, tokenizer, max_input_tokens=2, max_output_tokens=2)
    data = tokenize_examples(rows, tokenizer, 256, 256)
    batch = make_batch(data, tokenizer.pad_token_id, torch, "cpu")
    assert batch["input_ids"].shape[0] == 2
    assert batch["labels"].shape[0] == 2
    # A target token absent from the tokenizer must fail before any optimizer step.
    rows[0]["target"]["rules"] = ["CHALLENGE(FORBID(EQ(FROM(T), h8)))"]
    with pytest.raises(ValueError, match="Unknown target"):
        tokenize_examples(rows, tokenizer, 256, 256)


def test_real_model_scoring_selects_only_declared_known_rules(tmp_path):
    from chess_app.nlp.catalogue import KnownRuleTranslator
    from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION
    from chess_app.nlp.io import write_json
    from chess_app.nlp.model import PROMPT_PREFIX

    checkpoint = tmp_path / "known"
    _tiny_checkpoint(checkpoint)
    write_json(checkpoint / "nlp_configuration.json", {
        "pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
        "prompt_prefix": PROMPT_PREFIX, "max_input_tokens": 256, "max_output_tokens": 256,
        "checkpoint_epoch": 1, "split_hashes": {"train": "tiny-reference-hash"}})
    seeds = seed_examples()
    targets = [next(row["target"] for row in seeds if row["target"]["status"] == status)
               for status in ("translated", "ambiguous", "unsupported")]
    write_json(checkpoint / "known_rules.json", {
        "pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
        "checkpoint_epoch": 1, "training_sha256": "tiny-reference-hash", "targets": targets})
    translator = KnownRuleTranslator(checkpoint)
    report = translator.inspect("Your pawns cannot capture.")
    assert report["decoding"] == "known_rule_scoring"
    assert report["translation"] in targets
    assert report["candidate_count"] == 3
    assert report["top_candidates"][0]["sequence_nll"] >= 0
    # A randomly initialized model may choose the wrong meaning; the output
    # contract and declared finite scope must still hold.
    TranslationResult.from_dict(report["translation"])


def test_external_agent_dataset_trains_and_selects_with_known_rule_scoring(tmp_path):
    from copy import deepcopy
    from chess_app.nlp.contracts import text_hash
    from chess_app.nlp.dataset import prepare_wording_dataset
    from chess_app.nlp.io import write_json
    from chess_app.nlp.known_training import train_known
    _tiny_checkpoint(tmp_path / "initial")
    seeds = seed_examples()
    training = [deepcopy(next(r for r in seeds if r["target"]["status"] == status))
                for status in ("translated", "ambiguous", "unsupported")]
    for row in training:
        row.update(provenance="agent_annotation", review_status="machine_checked", human_reviewed=False,
                   annotator="Codex", reviewer=None, annotation_origin="user_table")
    splits = {"train": training}
    for name in ("validation", "test"):
        rows = []
        for parent in training:
            row = deepcopy(parent)
            row.update(example_id=parent["example_id"] + ":" + name, text=name + " wording " + parent["text"],
                       annotation_origin="agent_paraphrase", parent_example_id=parent["example_id"],
                       parent_text_sha256=parent["text_sha256"])
            row["text_sha256"] = text_hash(row["text"])
            rows.append(row)
        splits[name] = rows
    write_json(tmp_path / "sources.json", [])
    prepare_wording_dataset(splits, tmp_path / "dataset", tmp_path / "sources.json")
    result = train_known(tmp_path / "dataset", tmp_path / "run", tmp_path / "initial", epochs=1,
                         allow_agent_labels=True, max_output_tokens=256)
    assert result["best_epoch"] == 1
    report = json.loads((tmp_path / "run/results.json").read_text())
    assert report["test_evaluated_after_selection"] is True
    assert report["human_reviewed"] is False
    epoch = json.loads((tmp_path / "run/epoch-001.json").read_text())
    assert epoch["candidate_scoring"]
    assert (tmp_path / "run/best/known_rules.json").is_file()


def test_real_encoder_intent_training_save_load_and_grammar_output(tmp_path):
    from copy import deepcopy
    from chess_app.nlp.contracts import text_hash
    from chess_app.nlp.dataset import prepare_wording_dataset
    from chess_app.nlp.intent import IntentTranslator
    from chess_app.nlp.intent_training import train_intent
    from chess_app.nlp.io import write_json
    original, _ = _tiny_checkpoint(tmp_path / "initial")
    seeds = seed_examples()
    training = [deepcopy(next(r for r in seeds if r["target"]["status"] == status))
                for status in ("translated", "ambiguous", "unsupported")]
    splits = {"train": training}
    for split in ("validation", "test"):
        rows = deepcopy(training)
        for row in rows:
            row["example_id"] += ":" + split
            row["text"] = split + " " + row["text"]
            row["text_sha256"] = text_hash(row["text"])
        splits[split] = rows
    write_json(tmp_path / "sources.json", [])
    prepare_wording_dataset(splits, tmp_path / "dataset", tmp_path / "sources.json")
    report = train_intent(tmp_path / "dataset", tmp_path / "run", tmp_path / "initial",
                          epochs=1, batch_size=3, allow_seed_data=True)
    translator = IntentTranslator(tmp_path / "run/best")
    assert not torch.equal(original.encoder.block[0].layer[0].SelfAttention.q.weight,
                           translator.encoder.encoder.block[0].layer[0].SelfAttention.q.weight)
    result = translator.translate("Your pawns cannot capture.")
    assert result.status in {"translated", "ambiguous", "unsupported"}
    assert report["test"]["invalid_outputs"] == 0
    assert (tmp_path / "run/best/classifier.safetensors").is_file()
    with pytest.raises(ValueError, match="token limit"):
        translator.translate("words " * 300)
    from chess_app.nlp.__main__ import main
    assert main(["translate", "Your pawns cannot capture.", "--backend", "intent",
                 "--checkpoint", str(tmp_path / "run/best")]) == 0
