"""Measure local reference-prefix rankings without generating new predictions."""
import json
from pathlib import Path

from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.model import Seq2SeqTranslator, input_prompt
from chess_app.nlp.training import model_target

OUT = Path(__file__).resolve().parent
RUN = Path("runs/expanded-synthesis-base-native-30ep-v1")
CASES = {
    "EX000097": "logical connective or negation",
    "EX000154": "moving versus captured piece",
    "EX000427": "actor",
    "EX000555": "file constant",
    "EX000671": "top-level prerequisite",
    "EX000602": "quantified board condition",
    "EX000661": "terminal rule and mover",
    "EX000517": "history and parity",
}


def main():
    epoch = json.loads((RUN / "epoch-020.json").read_bytes())
    model = Seq2SeqTranslator(RUN / "best", torch_threads=2)
    tokenizer, torch = model.tokenizer, model.torch
    constraint = model._constraint()
    results = []
    for row in epoch["validation_report"]["details"]:
        eid = row["example_id"]
        if eid not in CASES or row["canonical_match"]:
            continue
        raw = epoch["raw_generations"][row["text"]]["raw_generation"]
        reference = model_target(TranslationResult.from_dict(row["expected"]))
        refs = tokenizer(reference)["input_ids"]
        generated = tokenizer(raw)["input_ids"]
        divergence = next((i for i, (a, b) in enumerate(zip(refs, generated)) if a != b), None)
        encoded = tokenizer(input_prompt(row["text"]), return_tensors="pt")
        labels = torch.tensor([refs])
        with torch.inference_mode():
            logits = model.model(**encoded, labels=labels).logits[0]
            log_probs = logits.log_softmax(dim=-1)
        blocked = []
        ranking = None
        constraint.reset()
        start = model.model.config.decoder_start_token_id
        for i, ref in enumerate(refs):
            try:
                allowed = constraint(0, [start, *refs[:i]])
            except ValueError as error:
                blocked.append({"index": i, "error": str(error)})
                continue
            if ref not in allowed:
                blocked.append({"index": i, "token": tokenizer.convert_ids_to_tokens(ref)})
            if divergence == i:
                allowed_logits = logits[i, allowed]
                top = allowed[int(allowed_logits.argmax())]
                other = generated[i]
                ranking = {"index": i, "reference_token": tokenizer.convert_ids_to_tokens(ref),
                           "retokenized_prediction_token": tokenizer.convert_ids_to_tokens(other),
                           "reference_allowed": ref in allowed,
                           "reference_rank_among_allowed": 1 + int((allowed_logits > logits[i, ref]).sum())
                           if ref in allowed else None,
                           "allowed_top_token": tokenizer.convert_ids_to_tokens(top),
                           "same_as_retokenized_prediction": top == other,
                           "top_minus_reference_logit": float(logits[i, top] - logits[i, ref])}
        results.append({"example_id": eid, "dimension": CASES[eid], "text": row["text"],
                        "reference_output": reference, "stored_raw_prediction": raw,
                        "reference_nll_per_token": -float(mean_logprob(log_probs, refs, torch)),
                        "reference_steps": len(refs), "blocked_reference_steps": blocked,
                        "first_retokenized_divergence": ranking})
    (OUT / "confidence-probe.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def mean_logprob(log_probs, refs, torch):
    return log_probs[torch.arange(len(refs)), refs].mean()


if __name__ == "__main__":
    main()
