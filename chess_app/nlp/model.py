"""Optional local seq2seq inference; grammar validation remains authoritative."""

from __future__ import annotations

from pathlib import Path

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, parse_model_output
from chess_app.nlp.io import read_json

PROMPT_PREFIX = "Translate this chess restriction into grammar v1, or classify it as AMBIGUOUS or UNSUPPORTED: "


def ml_dependencies():
    try:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as error:
        raise ValueError("Optional NLP dependencies are missing. Install chess_app/nlp/requirements.txt in a new environment.") from error
    return torch, AutoModelForSeq2SeqLM, AutoTokenizer


def input_prompt(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Challenge text cannot be blank")
    return PROMPT_PREFIX + text.strip()


class Seq2SeqTranslator:
    def __init__(self, checkpoint: Path, device: str = "cpu", torch_threads: int = 1,
                 constrained_decoding: bool = True):
        if torch_threads < 1:
            raise ValueError("torch_threads must be positive")
        torch, model_class, tokenizer_class = ml_dependencies()
        torch.set_num_threads(torch_threads)
        config = read_json(checkpoint / "nlp_configuration.json")
        if config.get("pipeline_version") != PIPELINE_VERSION or config.get("grammar_version") != GRAMMAR_VERSION:
            raise ValueError("Incompatible NLP checkpoint")
        if config.get("prompt_prefix") != PROMPT_PREFIX:
            raise ValueError("Checkpoint prompt format is incompatible")
        self.torch = torch
        self.tokenizer = tokenizer_class.from_pretrained(str(checkpoint), local_files_only=True)
        self.model = model_class.from_pretrained(str(checkpoint), local_files_only=True).to(device)
        self.model.eval()
        self.device = device
        self.max_input_tokens = config["max_input_tokens"]
        self.max_output_tokens = config["max_output_tokens"]
        self.constrained_decoding = constrained_decoding
        self._prefix_constraint = None

    def _constraint(self):
        if self._prefix_constraint is None:
            from chess_app.nlp.constrained_decoding import PrefixAllowedTokens
            self._prefix_constraint = PrefixAllowedTokens(self.tokenizer)
        return self._prefix_constraint

    def generate_text(self, text: str, *, constrained: bool | None = None) -> tuple[str, bool]:
        """Return actual model text and completion state, including invalid output."""
        use_constraint = getattr(self, "constrained_decoding", True) if constrained is None else constrained
        encoded = self.tokenizer(input_prompt(text), return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[-1] > self.max_input_tokens:
            raise ValueError("Input exceeds checkpoint token limit; no text was truncated")
        encoded = {key: value.to(self.device) for key, value in encoded.items()}
        generation = {"max_new_tokens": self.max_output_tokens, "do_sample": False, "num_beams": 1}
        if use_constraint:
            from chess_app.nlp.constrained_decoding import GreedyGrammarLogitsMask

            constraint = self._constraint()
            constraint.reset()
            mask = getattr(self, "_grammar_logits_mask", None)
            if mask is None:
                mask = self._grammar_logits_mask = GreedyGrammarLogitsMask(constraint, self.torch)
            generation["logits_processor"] = [mask]
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, **generation)
        tokens = output[0].tolist()
        finished = self.tokenizer.eos_token_id in tokens[1:]
        return self.tokenizer.decode(tokens, skip_special_tokens=True), finished

    def translate(self, text: str, *, constrained: bool | None = None) -> TranslationResult:
        raw, finished = self.generate_text(text) if constrained is None else self.generate_text(text, constrained=constrained)
        if not finished:
            raise ValueError("Generation did not finish with EOS; possible truncated grammar")
        return parse_model_output(raw)

    def inspect(self, text: str, *, constrained: bool | None = None) -> dict:
        """Expose generation errors for review without accepting invalid grammar."""
        use_constraint = getattr(self, "constrained_decoding", True) if constrained is None else constrained
        try:
            raw, finished = self.generate_text(text) if constrained is None else self.generate_text(text, constrained=use_constraint)
        except ValueError as error:
            from chess_app.nlp.constrained_decoding import ConstrainedDecodingError
            if not isinstance(error, ConstrainedDecodingError): raise
            return {"raw_generation": error.prefix, "finished": False, "translation": None,
                    "validation_error": str(error), "decoding": "grammar_constrained",
                    "constraint_failure": True}
        result = {"raw_generation": raw, "finished": finished, "translation": None,
                  "validation_error": None,
                  "decoding": "grammar_constrained" if use_constraint else "unconstrained",
                  "constraint_failure": False}
        try:
            if not finished:
                raise ValueError("Generation did not finish with EOS; possible truncated grammar")
            result["translation"] = parse_model_output(raw).to_dict()
        except ValueError as error:
            result["validation_error"] = str(error)
        return result
