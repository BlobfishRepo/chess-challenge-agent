"""Learned selection among a checkpoint's finite, declared rule catalogue.

Scores complete candidate targets under the fine-tuned seq2seq model. No input
templates, external API, generated-syntax repair, or unconstrained fallback.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from chess_app.nlp.contracts import (GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult,
                                     meaning_key, model_target, parse_model_output, text_hash)
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.model import Seq2SeqTranslator, input_prompt
from chess_app.nlp.training import make_batch


def catalogue_results(data: dict) -> list[TranslationResult]:
    if not isinstance(data, dict) or data.get("pipeline_version") != PIPELINE_VERSION or data.get("grammar_version") != GRAMMAR_VERSION:
        raise ValueError("Incompatible known-rule catalogue")
    rows = data.get("targets")
    if not isinstance(rows, list) or not rows:
        raise ValueError("Known-rule catalogue requires nonempty targets")
    results = [TranslationResult.from_dict(row) for row in rows]
    if any(result.assumptions for result in results):
        raise ValueError("Catalogue targets cannot have unresolved assumptions")
    if {result.status for result in results} != {"translated", "ambiguous", "unsupported"}:
        raise ValueError("Known-rule catalogue must include supported and rejection targets")
    if len({model_target(result) for result in results}) != len(results):
        raise ValueError("Duplicate catalogue targets")
    return results


def write_catalogue(checkpoint: Path, training_rows: list[dict]) -> None:
    configuration = read_json(checkpoint / "nlp_configuration.json")
    training_hash = text_hash(json.dumps(training_rows, sort_keys=True, ensure_ascii=False))
    if training_hash != configuration.get("split_hashes", {}).get("train"):
        raise ValueError("Catalogue source does not match checkpoint training data")
    targets = {model_target(TranslationResult.from_dict(row["target"])): row["target"] for row in training_rows}
    data = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
            "checkpoint_epoch": configuration["checkpoint_epoch"], "training_sha256": training_hash,
            "scope": "Finite catalogue derived only from checkpoint training labels; no validation or test targets added.",
            "targets": [targets[key] for key in sorted(targets)]}
    catalogue_results(data)
    write_json(checkpoint / "known_rules.json", data)


class KnownRuleTranslator(Seq2SeqTranslator):
    def __init__(self, checkpoint: Path, device: str = "cpu", torch_threads: int = 1):
        super().__init__(checkpoint, device, torch_threads)
        catalogue = read_json(checkpoint / "known_rules.json")
        configuration = read_json(checkpoint / "nlp_configuration.json")
        if catalogue.get("checkpoint_epoch") != configuration.get("checkpoint_epoch"):
            raise ValueError("Known-rule catalogue checkpoint epoch mismatch")
        if not catalogue.get("training_sha256") or catalogue["training_sha256"] != configuration.get("split_hashes", {}).get("train"):
            raise ValueError("Known-rule catalogue training data mismatch")
        self.generations = None
        self.length_penalty = 0.0
        self._prepare_targets(catalogue_results(catalogue))
        scoring_path = checkpoint / "known_rule_scoring.json"
        if scoring_path.is_file():
            scoring = read_json(scoring_path)
            if not scoring.get("validation_sha256") or scoring.get("checkpoint_epoch") != configuration.get("checkpoint_epoch") or scoring.get("validation_sha256") != configuration.get("split_hashes", {}).get("validation"):
                raise ValueError("Known-rule scoring configuration does not match checkpoint validation")
            penalty = scoring.get("length_penalty")
            if not isinstance(penalty, (int, float)) or not math.isfinite(penalty) or not 0 <= penalty <= 1:
                raise ValueError("Invalid known-rule length penalty")
            self.length_penalty = float(penalty)

    def _prepare_targets(self, results):
        self.results = results
        self.targets = []
        for result in self.results:
            labels = self.tokenizer(model_target(result), truncation=False)["input_ids"]
            if len(labels) > self.max_output_tokens:
                raise ValueError("Catalogue target exceeds checkpoint token limit")
            if self.tokenizer.unk_token_id is not None and self.tokenizer.unk_token_id in labels:
                raise ValueError("Unknown catalogue target token")
            recovered = parse_model_output(self.tokenizer.decode(labels, skip_special_tokens=True))
            if meaning_key(recovered) != meaning_key(result):
                raise ValueError("Catalogue target does not round-trip")
            self.targets.append(labels)

    @classmethod
    def from_training(cls, model, tokenizer, torch, device, max_input_tokens, max_output_tokens, rows):
        instance = cls.__new__(cls)
        instance.model, instance.tokenizer, instance.torch, instance.device = model, tokenizer, torch, device
        instance.max_input_tokens, instance.max_output_tokens = max_input_tokens, max_output_tokens
        instance.length_penalty = 0.0
        targets = {model_target(TranslationResult.from_dict(row["target"])): row["target"] for row in rows}
        data = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "targets": [targets[key] for key in sorted(targets)]}
        instance._prepare_targets(catalogue_results(data))
        instance.generations = {}
        return instance

    def _score(self, text: str) -> tuple[int, list[float]]:
        encoded = self.tokenizer(input_prompt(text), truncation=False)
        ids = encoded["input_ids"]
        if len(ids) > self.max_input_tokens:
            raise ValueError("Input exceeds checkpoint token limit; no text was truncated")
        scores = []
        with self.torch.inference_mode():
            for start in range(0, len(self.targets), 8):
                items = [{"input_ids": ids, "attention_mask": [1] * len(ids), "labels": labels}
                         for labels in self.targets[start:start + 8]]
                batch = make_batch(items, self.tokenizer.pad_token_id, self.torch, self.device)
                logits = self.model(**batch).logits
                # Sum token NLLs, including EOS, to rank full candidate sequences.
                # These are relative scores, not calibrated semantic confidence.
                losses = self.torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), batch["labels"], reduction="none", ignore_index=-100)
                scores.extend(losses.sum(dim=1).detach().cpu().tolist())
        if not bool(self.torch.isfinite(self.torch.tensor(scores)).all()):
            raise ValueError("Nonfinite candidate scores")
        return min(range(len(scores)), key=lambda i: self.ranking_score(scores, i)), scores

    def ranking_score(self, scores: list[float], index: int) -> float:
        return scores[index] / len(self.targets[index]) ** self.length_penalty

    def translate(self, text: str) -> TranslationResult:
        if self.generations is not None:
            diagnostic = self.inspect(text)
            self.generations[text] = diagnostic
            return TranslationResult.from_dict(diagnostic["translation"])
        index, _ = self._score(text)
        return self.results[index]

    def inspect(self, text: str) -> dict:
        index, scores = self._score(text)
        order = sorted(range(len(scores)), key=lambda i: self.ranking_score(scores, i))[:3]
        return {"decoding": "known_rule_scoring", "translation": self.results[index].to_dict(),
                "candidate_count": len(scores), "length_penalty": self.length_penalty,
                "top_candidates": [{"target": self.results[i].to_dict(), "sequence_nll": scores[i],
                                    "ranking_score": self.ranking_score(scores, i)} for i in order],
                "limitations": "Chooses among this checkpoint's known rules and rejection targets. Cannot construct a new rule. Scores are not calibrated confidence; meaning still requires review."}
