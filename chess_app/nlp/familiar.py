"""Local fine-tuning for new wording of the known starter rule catalogue.

This explicit experiment shares rule meanings across train/validation. It does
not change the primary family-held-out splitter or claim novel-rule evaluation.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
from importlib.metadata import version
import json
from pathlib import Path

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.catalogue import write_catalogue
from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, normalize_text, text_hash
from chess_app.nlp.dataset import validate_example
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.model import PROMPT_PREFIX, Seq2SeqTranslator, ml_dependencies
from chess_app.nlp.training import fit_model


VALIDATION_WORDING = {
    "self_pawn_captures": "Your pawns must never capture another unit.",
    "pawn_captures_only": "Non-pawn captures are forbidden for you.",
    "pieces_a_file": "You must keep your non-pawn pieces off the a-file when moving.",
    "queen_distance": "If any queen travels over one square in a move, you lose.",
    "piece_diagonals": "You may move your non-pawn pieces along diagonals only.",
    "king_castle_exception": "Moving either king is forbidden, with an exception for castling.",
    "odd_rank_capture": "Capturing onto an odd-numbered rank is forbidden for you.",
    "pacifist": "You are forbidden from giving check or making a capture.",
    "no_queen": "Your queen must remain unmoved.",
    "no_castling": "You are not permitted to castle.",
    "no_captures": "You are not permitted to capture another unit.",
    "opponent_pawn_captures": "Pawn captures are forbidden for your opponent.",
    "both_pawn_captures": "Neither side is permitted to capture using a pawn.",
    "no_pawn_or_rook": "You may move neither pawns nor rooks.",
    "opponent_no_check": "Your opponent is not permitted to give check.",
    "history": "After moving a piece, you must move that identical piece again.",
    "objective": "Save both of your bishops for the entire game.",
    "engine": "You lose when Stockfish says you made a blunder.",
    "unclear": "Play beautiful chess.",
    "unclear_safety": "Capture only when it is safe.",
    "unclear_reference": "That square is off limits for your next move.",
}


def familiar_rows() -> tuple[list[dict], list[dict]]:
    training = seed_examples()
    references = {row["group_id"]: row for row in training}
    validation = []
    for group, text in VALIDATION_WORDING.items():
        row = deepcopy(references[group])
        row.update(example_id="familiar-validation:" + group, text=text, text_sha256=text_hash(text))
        validate_example(row)
        validation.append(row)
    if {normalize_text(row["text"]) for row in training} & {normalize_text(row["text"]) for row in validation}:
        raise ValueError("Familiar validation wording overlaps training")
    return training, validation


def run(model_path: Path, output: Path, probes: Path, epochs: int = 20,
        learning_rate: float = .0003, threads: int = 4) -> dict:
    if output.exists():
        raise ValueError("Choose a new output directory")
    if epochs < 1 or threads < 1 or not 0 < learning_rate < float("inf"):
        raise ValueError("Epochs, threads, and learning rate must be finite and positive")
    training, validation = familiar_rows()
    test_rows = read_json(probes)["examples"]
    for row in test_rows:
        validate_example(row)
        row["diagnostic_role"] = "new_wording_familiar_family"
    selection_texts = {normalize_text(row["text"]) for row in training + validation}
    if any(normalize_text(row["text"]) in selection_texts for row in test_rows):
        raise ValueError("Frozen probe wording overlaps training or validation")
    torch, model_class, tokenizer_class = ml_dependencies()
    from transformers import set_seed
    set_seed(42)
    torch.set_num_threads(threads)
    new_directory(output)
    write_json(output / "train.json", training)
    write_json(output / "validation.json", validation)
    write_json(output / "test.json", test_rows)
    configuration = {
        "pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
        "experiment": "known_rule_wording_pilot", "pilot_only": True,
        "model_name": str(model_path), "prompt_prefix": PROMPT_PREFIX,
        "max_input_tokens": 256, "max_output_tokens": 128,
        "seed": 42, "epochs": epochs, "batch_size": 8, "learning_rate": learning_rate,
        "device": "cpu", "torch_threads": threads, "tokenizer_mode": "native", "eval_every_epochs": 5,
        "evaluation_role": "New wording for known starter meanings, not unseen-rule generalization. All original starter examples are training data here, including old pilot holdouts.",
        "provenance": "Developer seed/reference labels only; no human approvals",
        "probe_source": str(probes), "probe_source_sha256": text_hash(probes.read_text(encoding="utf-8")),
        "initial_checkpoint_configuration": read_json(model_path / "nlp_configuration.json")
        if (model_path / "nlp_configuration.json").is_file() else None,
        "split_hashes": {name: text_hash(json.dumps(rows, sort_keys=True, ensure_ascii=False))
                         for name, rows in (("train", training), ("validation", validation), ("test", test_rows))},
        "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
    }
    write_json(output / "configuration.json", configuration)
    tokenizer = tokenizer_class.from_pretrained(str(model_path), local_files_only=True)
    model = model_class.from_pretrained(str(model_path), local_files_only=True)
    summary = fit_model(model, tokenizer, training, validation, output=output, epochs=epochs,
                        batch_size=8, learning_rate=learning_rate, seed=42, device="cpu",
                        max_input_tokens=256, max_output_tokens=128, configuration=configuration,
                        eval_every_epochs=5)
    del model
    for role in ("best", "last"):
        write_catalogue(output / role, training)
    with (output / ".gitignore").open("x", encoding="utf-8") as stream:
        stream.write("/best/*.safetensors\n/best/*.bin\n/last/*.safetensors\n/last/*.bin\n")
    translator = Seq2SeqTranslator(output / "best", torch_threads=threads)
    report = {"checkpoint": str(output / "best"), "best_epoch": summary["best_epoch"],
              "training_fit": evaluate_examples(training, translator),
              "validation": evaluate_examples(validation, translator),
              "wording_test": evaluate_examples(test_rows, translator),
              "limitations": configuration["evaluation_role"]}
    write_json(output / "results.json", report)
    return {name: report[name]["metrics"] for name in ("training_fit", "validation", "wording_test")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--learning-rate", type=float, default=.0003)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args(argv)
    try:
        print(json.dumps(run(args.model, args.output, args.probes, args.epochs, args.learning_rate, args.threads), indent=2))
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
