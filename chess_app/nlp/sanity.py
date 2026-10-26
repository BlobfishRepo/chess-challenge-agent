"""A deliberate three-example memorization check, not a generalization benchmark."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import math
from pathlib import Path

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION
from chess_app.nlp.dataset import validate_example
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import new_directory, write_json
from chess_app.nlp.model import PROMPT_PREFIX, Seq2SeqTranslator, ml_dependencies
from chess_app.nlp.training import add_grammar_tokens, fit_model


def run(output: Path, model_name: str = "google/flan-t5-small", epochs: int = 120,
        learning_rate: float = .001, seed: int = 42, torch_threads: int = 2,
        eval_every_epochs: int = 10, tokenizer_mode: str = "native", local_files_only: bool = False) -> dict:
    if min(epochs, torch_threads, eval_every_epochs) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Epochs, threads, interval, and learning rate must be positive")
    if tokenizer_mode not in ("native", "grammar"):
        raise ValueError("Unknown tokenizer mode")
    if output.exists():
        raise ValueError("Choose a new sanity output directory")
    groups = ("self_pawn_captures", "pawn_captures_only", "no_queen")
    examples = seed_examples()
    rows = [next(row for row in examples if row["group_id"] == group) for group in groups]
    paraphrases = [next(row for row in examples if row["group_id"] == group and row not in rows) for group in groups]
    for row in rows + paraphrases:
        validate_example(row)
    torch, model_class, tokenizer_class = ml_dependencies()
    from transformers import set_seed
    set_seed(seed)
    torch.set_num_threads(torch_threads)
    new_directory(output)
    cache = str(output / "model-cache")
    tokenizer = tokenizer_class.from_pretrained(model_name, cache_dir=cache, local_files_only=local_files_only)
    model = model_class.from_pretrained(model_name, cache_dir=cache, local_files_only=local_files_only)
    added = add_grammar_tokens(tokenizer) if tokenizer_mode == "grammar" else 0
    if added and len(tokenizer) > model.get_input_embeddings().num_embeddings:
        model.resize_token_embeddings(len(tokenizer))
    configuration = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                     "experiment": "three_example_memorization", "pilot_only": True,
                     "model_name": model_name, "resolved_revision": getattr(model.config, "_commit_hash", None),
                     "prompt_prefix": PROMPT_PREFIX, "max_input_tokens": 256, "max_output_tokens": 256,
                     "tokenizer_mode": tokenizer_mode, "added_tokens": added, "epochs": epochs,
                     "learning_rate": learning_rate, "seed": seed, "torch_threads": torch_threads,
                     "eval_every_epochs": eval_every_epochs, "training_ids": [row["example_id"] for row in rows],
                     "training_text_hashes": [row["text_sha256"] for row in rows],
                     "evaluation_role": "Same three training examples; selection is training fit, not independent validation",
                     "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers")}}
    write_json(output / "configuration.json", configuration)
    write_json(output / "training-examples.json", rows)
    summary = fit_model(model, tokenizer, rows, rows, output=output, epochs=epochs, batch_size=3,
                        learning_rate=learning_rate, seed=seed, device="cpu", max_input_tokens=256,
                        max_output_tokens=256, configuration=configuration, eval_every_epochs=eval_every_epochs,
                        stop_on_perfect=True)
    del model
    translator = Seq2SeqTranslator(output / "best", torch_threads=torch_threads)
    fit_report = evaluate_examples(rows, translator)
    paraphrase_report = evaluate_examples(paraphrases, translator)
    diagnostics = [{"input": row["text"], "role": role, **translator.inspect(row["text"])}
                   for role, collection in (("training", rows), ("paraphrase_diagnostic", paraphrases)) for row in collection]
    report = {"training_fit": fit_report, "paraphrase_diagnostic": paraphrase_report,
              "samples": diagnostics, "best_epoch": summary["best_epoch"], "last_epoch": summary["last_epoch"],
              "passed": fit_report["metrics"]["canonical_match_rate"] == 1,
              "limitations": "Training-fit check only. Paraphrases share the three rule meanings. No held-out challenge or chess-policy quality claim."}
    write_json(output / "sanity-results.json", report)
    # Only mark binary outputs ignored after all model writes are complete.
    with (output / ".gitignore").open("x", encoding="utf-8") as stream:
        stream.write("/model-cache/\n/best/*.safetensors\n/best/*.bin\n/last/*.safetensors\n/last/*.bin\n")
    return {key: report[key] for key in ("passed", "best_epoch", "last_epoch", "limitations")} | {
        "training_metrics": fit_report["metrics"], "paraphrase_metrics": paraphrase_report["metrics"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default="google/flan-t5-small")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--torch-threads", type=int, default=2)
    parser.add_argument("--eval-every-epochs", type=int, default=10)
    parser.add_argument("--tokenizer-mode", choices=("native", "grammar"), default="native")
    parser.add_argument("--local-files-only", action="store_true")
    args = vars(parser.parse_args(argv))
    args["model_name"] = args.pop("model")
    try:
        import json
        print(json.dumps(run(**args), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
