"""Optional local seq2seq inference; grammar validation remains authoritative."""

from __future__ import annotations

from pathlib import Path
import math

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, parse_model_output
from chess_app.nlp.io import read_json


def parse_target_output(raw: str, representation: str = "grammar") -> TranslationResult:
    if representation == "conservative-ir" and raw.lstrip().startswith("TRANSLATED"):
        from chess_app.nlp.grounding_ir import compile_ir, encode
        grammar = compile_ir(raw.lstrip()[len("TRANSLATED"):].strip())
        if "".join(raw.lstrip()[len("TRANSLATED"):].split()) != encode(grammar):
            raise ValueError("Expected conservative IR")
        raw = "TRANSLATED " + grammar
    return parse_model_output(raw)
PROMPT_PREFIX = "Translate this chess restriction into grammar v1, or classify it as AMBIGUOUS or UNSUPPORTED: "


def load_native_tokenizer(tokenizer_class, source, **options):
    """Read legacy RoBERTa AddedToken objects without changing their IDs."""
    token_map = Path(source) / "special_tokens_map.json"
    config = Path(source) / "tokenizer_config.json"
    if token_map.is_file() and config.is_file() and read_json(config).get("tokenizer_class") == "RobertaTokenizer":
        from tokenizers import AddedToken

        def convert(value):
            if isinstance(value, dict):
                fields = {key: item for key, item in value.items() if key not in {"__type", "special"}}
                return AddedToken(**fields, special=True)
            if isinstance(value, list):
                return [convert(item) for item in value]
            return value

        options.update({name: convert(value) for name, value in read_json(token_map).items()})
    return tokenizer_class.from_pretrained(str(source), **options)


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


def validate_beam_options(beam_width: int, candidate_count: int, constrained: bool) -> None:
    if beam_width < 1 or not 1 <= candidate_count <= beam_width:
        raise ValueError("Require 1 <= candidate count <= beam width")
    if beam_width > 1 and not constrained:
        raise ValueError("Beam generation requires constrained decoding")


class Seq2SeqTranslator:
    def __init__(self, checkpoint: Path, device: str = "cpu", torch_threads: int = 1,
                 constrained_decoding: bool = True, *, beam_width: int = 1, candidate_count: int = 1):
        validate_beam_options(beam_width, candidate_count, constrained_decoding)
        if torch_threads < 1:
            raise ValueError("torch_threads must be positive")
        torch, model_class, tokenizer_class = ml_dependencies()
        torch.set_num_threads(torch_threads)
        config = read_json(checkpoint / "nlp_configuration.json")
        self.target_representation = config.get("target_representation", "grammar")
        if self.target_representation not in {"grammar", "conservative-ir"}:
            raise ValueError("Unknown target representation")
        if self.target_representation == "conservative-ir" and (constrained_decoding or beam_width != 1):
            raise ValueError("Conservative IR currently requires unconstrained greedy decoding")
        if config.get("pipeline_version") != PIPELINE_VERSION or config.get("grammar_version") != GRAMMAR_VERSION:
            raise ValueError("Incompatible NLP checkpoint")
        if config.get("prompt_prefix") != PROMPT_PREFIX:
            raise ValueError("Checkpoint prompt format is incompatible")
        self.torch = torch
        self.tokenizer = load_native_tokenizer(tokenizer_class, checkpoint, local_files_only=True)
        self.model = model_class.from_pretrained(str(checkpoint), local_files_only=True).to(device)
        self.model.eval()
        self.device = device
        self.max_input_tokens = config["max_input_tokens"]
        self.max_output_tokens = config["max_output_tokens"]
        self.constrained_decoding = constrained_decoding
        self.beam_width = beam_width
        self.candidate_count = candidate_count
        self._prefix_constraint = None

    def _constraint(self):
        if getattr(self, "target_representation", "grammar") != "grammar":
            raise ValueError("Conservative IR currently requires unconstrained greedy decoding")
        if self._prefix_constraint is None:
            from chess_app.nlp.constrained_decoding import PrefixAllowedTokens
            self._prefix_constraint = PrefixAllowedTokens(self.tokenizer)
        return self._prefix_constraint

    def generate_text(self, text: str, *, constrained: bool | None = None) -> tuple[str, bool]:
        """Return actual model text and completion state, including invalid output."""
        use_constraint = getattr(self, "constrained_decoding", True) if constrained is None else constrained
        if getattr(self, "beam_width", 1) > 1:
            top = self.inspect_candidates(text, constrained=use_constraint)[0]
            if top["constraint_failure"]:
                from chess_app.nlp.constrained_decoding import ConstrainedDecodingError
                raise ConstrainedDecodingError(top["validation_error"], top["raw_generation"])
            return top["raw_generation"], top["finished"]
        tokens, _ = self._generate_greedy(text, use_constraint)
        self._last_generated_tokens = len(tokens) - 1
        return self.tokenizer.decode(tokens, skip_special_tokens=True), self.tokenizer.eos_token_id in tokens[1:]

    def _encode(self, text):
        encoded = self.tokenizer(input_prompt(text), return_tensors="pt", truncation=False)
        if encoded["input_ids"].shape[-1] > self.max_input_tokens:
            raise ValueError("Input exceeds checkpoint token limit; no text was truncated")
        return {key: value.to(self.device) for key, value in encoded.items()}

    def _generate_greedy(self, text, constrained, *, scored=False):
        encoded = self._encode(text)
        generation = {"max_new_tokens": self.max_output_tokens, "do_sample": False, "num_beams": 1}
        if constrained:
            from chess_app.nlp.constrained_decoding import GreedyGrammarLogitsMask

            constraint = self._constraint()
            constraint.reset()
            mask = getattr(self, "_grammar_logits_mask", None)
            if mask is None:
                mask = self._grammar_logits_mask = GreedyGrammarLogitsMask(constraint, self.torch)
            generation["logits_processor"] = [mask]
        if scored:
            generation.update(return_dict_in_generate=True, output_logits=True)
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, **generation)
            if scored:
                ids = output.sequences[0]
                if len(output.logits):
                    logits = self.torch.stack(output.logits)[:, 0, :].float()
                    chosen = logits.log_softmax(-1).gather(1, ids[1:, None])
                    score = float(chosen.mean())
                    if not math.isfinite(score):
                        score = None
                else:
                    score = None
                return ids.tolist(), score
        return output[0].tolist(), None

    def inspect_candidates(self, text: str, *, beam_width: int | None = None,
                           candidate_count: int | None = None, constrained: bool | None = None) -> list[dict]:
        """Return raw ranked hypotheses and validity without consulting references."""
        from chess_app.nlp.constrained_decoding import BeamGrammarLogitsMask, ConstrainedDecodingError

        width = getattr(self, "beam_width", 1) if beam_width is None else beam_width
        count = getattr(self, "candidate_count", 1) if candidate_count is None else candidate_count
        use_constraint = self.constrained_decoding if constrained is None else constrained
        validate_beam_options(width, count, use_constraint)
        if width == 1:
            try:
                tokens, score = self._generate_greedy(text, use_constraint, scored=True)
            except ConstrainedDecodingError as error:
                return [self._candidate([], None, use_constraint, error=error)]
            return [self._candidate(tokens, score, use_constraint)]

        constraint = self._constraint()
        constraint.reset()
        with self.torch.inference_mode():
            output = self.model.generate(
                **self._encode(text), num_beams=width, num_return_sequences=count,
                max_new_tokens=self.max_output_tokens, do_sample=False,
                length_penalty=1.0, early_stopping=False,
                logits_processor=[BeamGrammarLogitsMask(constraint, self.torch)],
                return_dict_in_generate=True, output_scores=True,
            )
        # Transformers reserves very negative scores for empty beam slots.
        candidates = [dict(self._candidate(ids, score, True), search_steps=len(output.scores))
                      for ids, score in zip(output.sequences.tolist(), output.sequences_scores.tolist())
                      if math.isfinite(score) and score > -1e8]
        if not candidates:
            candidates = [self._candidate([], None, True,
                          error=ConstrainedDecodingError("No finite constrained beam survived"))]
        return candidates

    def _candidate(self, tokens, score, constrained, *, error=None):
        eos = self.tokenizer.eos_token_id
        finished = eos in tokens[1:]
        if finished:
            tokens = tokens[:tokens.index(eos, 1) + 1]
        raw = error.prefix if error else self.tokenizer.decode(tokens, skip_special_tokens=True)
        diagnostic = self._inspect_output(raw, finished, constrained)
        if error:
            diagnostic.update(validation_error=str(error), constraint_failure=True)
        return {**diagnostic, "token_ids": tokens, "sequence_score": score,
                "truncated": not finished and len(tokens) - 1 >= self.max_output_tokens}

    def translate(self, text: str, *, constrained: bool | None = None) -> TranslationResult:
        raw, finished = self.generate_text(text) if constrained is None else self.generate_text(text, constrained=constrained)
        if not finished:
            raise ValueError("Generation did not finish with EOS; possible truncated grammar")
        return parse_target_output(raw, getattr(self, "target_representation", "grammar"))

    def inspect(self, text: str, *, constrained: bool | None = None) -> dict:
        """Expose generation errors for review without accepting invalid grammar."""
        use_constraint = getattr(self, "constrained_decoding", True) if constrained is None else constrained
        if getattr(self, "beam_width", 1) > 1:
            candidates = self.inspect_candidates(text, constrained=use_constraint)
            return {**candidates[0], "candidates": candidates}
        try:
            raw, finished = self.generate_text(text) if constrained is None else self.generate_text(text, constrained=use_constraint)
        except ValueError as error:
            from chess_app.nlp.constrained_decoding import ConstrainedDecodingError
            if not isinstance(error, ConstrainedDecodingError): raise
            return {"raw_generation": error.prefix, "finished": False, "translation": None,
                    "validation_error": str(error), "decoding": "grammar_constrained",
                    "constraint_failure": True}
        result = self._inspect_output(raw, finished, use_constraint)
        count = getattr(self, "_last_generated_tokens", None)
        if count is not None:
            result.update(generated_tokens=count, truncated=not finished and count >= self.max_output_tokens)
        return result

    def _inspect_output(self, raw, finished, use_constraint):
        result = {"raw_generation": raw, "finished": finished, "translation": None,
                  "validation_error": None,
                  "decoding": "grammar_constrained" if use_constraint else "unconstrained",
                  "constraint_failure": False}
        try:
            if not finished:
                raise ValueError("Generation did not finish with EOS; possible truncated grammar")
            result["translation"] = parse_target_output(raw, getattr(self, "target_representation", "grammar")).to_dict()
        except ValueError as error:
            result["validation_error"] = str(error)
        return result
