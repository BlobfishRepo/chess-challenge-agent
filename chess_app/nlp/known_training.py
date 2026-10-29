"""Train known-rule mode from a frozen external annotation dataset."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
import math
from pathlib import Path

from chess_app.nlp.catalogue import KnownRuleTranslator, write_catalogue
from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION
from chess_app.nlp.dataset import load_wording_prepared
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.model import PROMPT_PREFIX, ml_dependencies
from chess_app.nlp.training import fit_model


def train_known(dataset: Path, output: Path, model_path: Path, *, epochs: int = 8,
                batch_size: int = 8, learning_rate: float = .0003, threads: int = 4,
                max_input_tokens: int = 256, max_output_tokens: int = 384,
                eval_every_epochs: int = 4, allow_agent_labels: bool = False,
                allow_seed_data: bool = False, seed: int = 42) -> dict:
    if output.exists():
        raise ValueError("Training output already exists; choose a new path")
    if min(epochs, batch_size, threads, max_input_tokens, max_output_tokens, eval_every_epochs) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training sizes and learning rate must be finite and positive")
    manifest, splits = load_wording_prepared(dataset)
    rows = [row for split in splits.values() for row in split]
    has_agents = any(row["provenance"] == "agent_annotation"
                     or (row["provenance"] == "human_annotation" and row.get("human_reviewed") is not True)
                     for row in rows)
    has_seeds = any(row["provenance"] == "developer_seed" for row in rows)
    if has_agents and not allow_agent_labels:
        raise ValueError("AI-authored or unreviewed labels require --allow-agent-labels explicitly")
    if has_seeds and not allow_seed_data:
        raise ValueError("Developer references require --allow-seed-data")
    if not model_path.is_dir():
        raise ValueError("This local trainer requires an existing pretrained model or checkpoint directory")
    torch, model_class, tokenizer_class = ml_dependencies()
    from transformers import set_seed
    set_seed(seed)
    torch.set_num_threads(threads)
    new_directory(output)
    configuration = {
        "pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
        "experiment": "external_annotations_known_rule_wording", "prompt_prefix": PROMPT_PREFIX,
        "model_name": str(model_path), "seed": seed, "device": "cpu", "torch_threads": threads,
        "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
        "max_input_tokens": max_input_tokens, "max_output_tokens": max_output_tokens,
        "eval_every_epochs": eval_every_epochs, "validation_mode": "known-rules",
        "pilot_only": has_agents or has_seeds,
        "human_reviewed": not (has_agents or has_seeds) and bool(manifest.get("human_reviewed", False)),
        "agent_labels": has_agents, "dataset": str(dataset), "dataset_manifest": manifest,
        "split_hashes": {name: manifest["splits"][name]["sha256"] for name in splits},
        "evaluation_role": manifest["limitations"],
        "initial_checkpoint_configuration": read_json(model_path / "nlp_configuration.json")
        if (model_path / "nlp_configuration.json").is_file() else None,
        "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
    }
    write_json(output / "configuration.json", configuration)
    tokenizer = tokenizer_class.from_pretrained(str(model_path), local_files_only=True)
    model = model_class.from_pretrained(str(model_path), local_files_only=True)
    summary = fit_model(model, tokenizer, splits["train"], splits["validation"], output=output,
                        epochs=epochs, batch_size=batch_size, learning_rate=learning_rate, seed=seed,
                        device="cpu", max_input_tokens=max_input_tokens, max_output_tokens=max_output_tokens,
                        configuration=configuration, eval_every_epochs=eval_every_epochs,
                        validation_mode="known-rules")
    del model
    for role in ("best", "last"):
        write_catalogue(output / role, splits["train"])
    with (output / ".gitignore").open("x", encoding="utf-8") as stream:
        stream.write("/best/*.safetensors\n/best/*.bin\n/last/*.safetensors\n/last/*.bin\n")
    # Only selected weights are reloaded for the final, previously unused test.
    translator = KnownRuleTranslator(output / "best", torch_threads=threads)
    validation = evaluate_examples(splits["validation"], translator)
    test = evaluate_examples(splits["test"], translator)
    report = {"checkpoint": str(output / "best"), "best_epoch": summary["best_epoch"],
              "decoding": "known_rule_scoring", "candidate_targets": len(translator.results),
              "validation": validation, "test": test, "test_evaluated_after_selection": True,
              "limitations": manifest["limitations"], "human_reviewed": configuration["human_reviewed"]}
    write_json(output / "results.json", report)
    return {"checkpoint": report["checkpoint"], "best_epoch": report["best_epoch"],
            "validation": validation["metrics"], "test": test["metrics"], "limitations": report["limitations"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-every-epochs", type=int, default=4)
    parser.add_argument("--max-output-tokens", type=int, default=384)
    parser.add_argument("--allow-agent-labels", action="store_true")
    parser.add_argument("--allow-seed-data", action="store_true")
    args = vars(parser.parse_args(argv))
    args["model_path"] = args.pop("model")
    try:
        print(json.dumps(train_known(**args), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
