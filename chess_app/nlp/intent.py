"""Local T5-encoder intent classifier with deterministic validated grammar output."""

from __future__ import annotations

from pathlib import Path

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult
from chess_app.nlp.io import read_json
from chess_app.nlp.model import ml_dependencies

INTENT_PREFIX = "Chess restriction: "


def intent_prompt(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Challenge text cannot be blank")
    return INTENT_PREFIX + text.strip()


def pooled_logits(encoder, head, torch, batch):
    hidden = encoder(**batch).last_hidden_state
    mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
    return head(pooled)


class IntentTranslator:
    def __init__(self, checkpoint: Path, device: str = "cpu", torch_threads: int = 2):
        torch, _, tokenizer_class = ml_dependencies()
        from transformers import T5EncoderModel
        from safetensors.torch import load_file
        if torch_threads < 1:
            raise ValueError("torch_threads must be positive")
        torch.set_num_threads(torch_threads)
        config = read_json(checkpoint / "intent_configuration.json")
        if config.get("pipeline_version") != PIPELINE_VERSION or config.get("grammar_version") != GRAMMAR_VERSION or config.get("model_type") != "t5_encoder_intent":
            raise ValueError("Incompatible intent checkpoint")
        if config.get("prompt_prefix") != INTENT_PREFIX:
            raise ValueError("Incompatible intent prompt")
        self.results = [TranslationResult.from_dict(row) for row in config["targets"]]
        if {row.status for row in self.results} != {"translated", "ambiguous", "unsupported"} or any(row.assumptions for row in self.results):
            raise ValueError("Invalid intent targets")
        self.torch, self.device, self.max_input_tokens = torch, device, config["max_input_tokens"]
        self.tokenizer = tokenizer_class.from_pretrained(str(checkpoint), local_files_only=True)
        self.encoder = T5EncoderModel.from_pretrained(str(checkpoint / "encoder"), local_files_only=True).to(device)
        self.head = torch.nn.Linear(self.encoder.config.d_model, len(self.results)).to(device)
        self.head.load_state_dict(load_file(str(checkpoint / "classifier.safetensors"), device=device))
        self.encoder.eval()
        self.head.eval()

    def _probabilities(self, text):
        batch = self.tokenizer(intent_prompt(text), return_tensors="pt", truncation=False)
        if batch["input_ids"].shape[-1] > self.max_input_tokens:
            raise ValueError("Input exceeds checkpoint token limit; no truncation is allowed")
        batch = {key: value.to(self.device) for key, value in batch.items()}
        with self.torch.inference_mode():
            return pooled_logits(self.encoder, self.head, self.torch, batch).softmax(dim=-1)[0].cpu().tolist()

    def translate(self, text: str) -> TranslationResult:
        probabilities = self._probabilities(text)
        return self.results[max(range(len(probabilities)), key=probabilities.__getitem__)]

    def inspect(self, text: str) -> dict:
        probabilities = self._probabilities(text)
        order = sorted(range(len(probabilities)), key=probabilities.__getitem__, reverse=True)
        return {"decoding": "encoder_intent_classification", "translation": self.results[order[0]].to_dict(),
                "candidate_count": len(self.results),
                "top_candidates": [{"target": self.results[i].to_dict(), "model_probability": probabilities[i]} for i in order[:3]],
                "limitations": "Finite trained rule inventory. Probabilities are not calibrated semantic approval; review meaning before export."}
