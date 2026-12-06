"""Run and report the matched short natural-language adaptation experiment.

This driver intentionally leaves the general epoch-based trainer unchanged.  It
reuses registry composition (including holdout enforcement), tokenization,
checkpoint loading, constrained decoding, and evaluation from ``chess_app.nlp``.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from copy import deepcopy
import json
import math
from pathlib import Path
import random
from time import perf_counter

from chess_app.nlp.composition import compose_registry_datasets, resolve_nlp_dataset
from chess_app.nlp.contracts import TranslationResult, meaning_key, model_target
from chess_app.nlp.evaluation import evaluate_examples, summarize_details
from chess_app.nlp.io import write_json
from chess_app.nlp.model import ml_dependencies
from chess_app.nlp.training import (_LiveTranslator, git_provenance, make_batch,
                                    tokenize_examples, validation_token_loss)
from chess_app.registry.storage import load_registry


TRAIN_IDS = ("DS000009", "DS000010")
VALIDATION_IDS = ("DS000009", "DS000010", "core-nlp")
EVAL_UPDATES = (0, 100, 200, 300)
DEFAULT_CHECKPOINT = Path("runs/expanded-synthesis-base-native-30ep-v1/best")


def canonical_target(row: dict) -> str:
    return repr(meaning_key(TranslationResult.from_dict(row["target"])))


def target_balanced_draws(rows_by_dataset: dict[str, list[dict]], probabilities: dict[str, float],
                          count: int, seed: int) -> list[tuple[str, dict]]:
    """Choose dataset, canonical target, then wording, uniformly at each requested level."""
    if count < 0 or not rows_by_dataset:
        raise ValueError("A nonnegative draw count and nonempty datasets are required")
    if set(rows_by_dataset) != set(probabilities) or any(value < 0 for value in probabilities.values()):
        raise ValueError("Every dataset needs a nonnegative mixture probability")
    total = sum(probabilities.values())
    if not math.isclose(total, 1.0, abs_tol=1e-9):
        raise ValueError(f"Mixture probabilities must sum to one, got {total}")
    grouped = {}
    for dataset_id, rows in rows_by_dataset.items():
        targets = defaultdict(list)
        for row in rows:
            targets[canonical_target(row)].append(row)
        if not targets:
            raise ValueError(f"{dataset_id} has no eligible training targets")
        grouped[dataset_id] = {key: sorted(value, key=lambda row: row["example_id"])
                               for key, value in sorted(targets.items())}
    rng = random.Random(seed)
    dataset_ids = sorted(probabilities)
    weights = [probabilities[key] for key in dataset_ids]
    result = []
    for _ in range(count):
        dataset_id = rng.choices(dataset_ids, weights=weights, k=1)[0]
        target = rng.choice(list(grouped[dataset_id]))
        result.append((dataset_id, rng.choice(grouped[dataset_id][target])))
    return result


def _load_populations(registry_root: Path):
    composition, splits = compose_registry_datasets(
        registry_root, TRAIN_IDS, VALIDATION_IDS)
    snapshot = load_registry(registry_root)
    rows_by_dataset = {}
    for dataset_id in TRAIN_IDS:
        _, source_splits = resolve_nlp_dataset(snapshot, dataset_id)
        rows_by_dataset[dataset_id] = source_splits["train"]
    if {key: len(value) for key, value in rows_by_dataset.items()} != {"DS000009": 599, "DS000010": 1030}:
        raise ValueError("Pinned training population sizes changed")
    if {key: len(value) for key, value in composition["validation_membership"].items()} != {
            "DS000009": 67, "DS000010": 114, "core-nlp": 60}:
        raise ValueError("Pinned validation population sizes changed")
    return composition, splits, rows_by_dataset


def _metrics(base_metrics, details_list, rows, generations, val_loss):
    details = {row["example_id"]: row for row in details_list}
    by_target = defaultdict(list)
    for row in rows:
        by_target[canonical_target(row)].append(details[row["example_id"]])
    macro = sum(summarize_details(group)["canonical_match_rate"] for group in by_target.values()) / len(by_target)
    incomplete = sum(not generations[row["text"]].get("finished", True) for row in rows)
    truncated = sum(bool(generations[row["text"]].get("truncated", False)) for row in rows)
    result = dict(base_metrics)
    result.update({"teacher_forced_loss": val_loss,
                   "target_macro_canonical_match_rate": macro,
                   "incomplete_count": incomplete, "incomplete_rate": incomplete / len(rows),
                   "truncation_count": truncated, "truncation_rate": truncated / len(rows)})
    return result


def evaluate_checkpoint(model, tokenizer, torch, validation_rows, membership, *, batch_size,
                        device, max_input_tokens, max_output_tokens, update, output):
    model.eval()
    encoded = tokenize_examples(validation_rows, tokenizer, max_input_tokens, max_output_tokens)
    loss = validation_token_loss(model, encoded, tokenizer, torch, batch_size, device)
    translator = _LiveTranslator(model, tokenizer, torch, device, max_input_tokens,
                                 max_output_tokens, constrained=True)
    started = perf_counter()
    report = evaluate_examples(validation_rows, translator)
    by_id = {row["example_id"]: row for row in validation_rows}
    metrics = {}
    for dataset_id, ids in membership.items():
        rows = [by_id[example_id] for example_id in ids]
        subset = {row["example_id"] for row in rows}
        subset_details = [detail for detail in report["details"] if detail["example_id"] in subset]
        metrics[dataset_id] = _metrics(summarize_details(subset_details), subset_details, rows,
                                       translator.generations, loss)
    payload = {"update": update, "runtime_seconds": perf_counter() - started,
               "pooled_teacher_forced_loss": loss, "metrics": metrics,
               "details": report["details"], "raw_generations": translator.generations}
    write_json(output / f"evaluation-{update:03d}.json", payload)
    return payload


def _save_checkpoint(path, model, tokenizer, configuration, update):
    path.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path))
    write_json(path / "nlp_configuration.json", {**configuration, "checkpoint_update": update})


def _exposure(draws):
    by_dataset = Counter(dataset_id for dataset_id, _ in draws)
    targets = Counter((dataset_id, canonical_target(row)) for dataset_id, row in draws)
    examples = Counter((dataset_id, row["example_id"]) for dataset_id, row in draws)
    provenance = Counter((dataset_id, row.get("source_category") or row.get("provenance") or "unknown")
                         for dataset_id, row in draws)
    return {"total_wording_exposures": len(draws), "dataset_exposures": dict(sorted(by_dataset.items())),
            "unique_targets": len(targets), "target_exposures": {f"{d}|{t}": n for (d, t), n in targets.items()},
            "unique_examples": len(examples), "example_exposures": {f"{d}|{e}": n for (d, e), n in examples.items()},
            "provenance_exposures": {f"{d}|{p}": n for (d, p), n in provenance.items()}}


def run_arm(*, arm: str, probabilities: dict[str, float], output: Path, checkpoint: Path,
            registry_root: Path, seed: int = 20261204, updates: int = 300,
            batch_size: int = 4, learning_rate: float = 5e-5, device: str = "cuda",
            max_input_tokens: int = 256, max_output_tokens: int = 384, resume=False):
    torch, model_class, tokenizer_class = ml_dependencies()
    from transformers import set_seed
    set_seed(seed)
    composition, splits, rows_by_dataset = _load_populations(registry_root)
    draws = target_balanced_draws(rows_by_dataset, probabilities, updates * batch_size, seed)
    configuration = {"experiment": "natural-language-adaptation-v1", "arm": arm,
        "initial_checkpoint": str(checkpoint), "seed": seed, "optimizer": "AdamW",
        "fresh_optimizer": True, "learning_rate": learning_rate, "learning_rate_schedule": "constant",
        "updates": updates, "batch_size": batch_size, "sampling": "target-balanced",
        "dataset_probabilities": probabilities, "evaluation_updates": list(EVAL_UPDATES),
        "validation_decoding": "constrained-greedy", "device": device,
        "max_input_tokens": max_input_tokens, "max_output_tokens": max_output_tokens,
        "git": git_provenance(), "dataset_composition": composition}
    state_path = output / "training-state.pt"
    if resume:
        if state_path.exists():
            state = torch.load(state_path, map_location="cpu", weights_only=False)
            completed = int(state["completed_updates"])
            model = model_class.from_pretrained(output / f"checkpoint-{completed:03d}")
            tokenizer = tokenizer_class.from_pretrained(output / f"checkpoint-{completed:03d}")
        elif output.exists() and (output / "configuration.json").exists():
            # A failure during update-zero evaluation has not changed model or optimizer state.
            completed, state = 0, None
            model = model_class.from_pretrained(checkpoint, local_files_only=True)
            tokenizer = tokenizer_class.from_pretrained(checkpoint, local_files_only=True)
        else:
            raise ValueError("Resume requested but no experiment state is present")
    else:
        if output.exists():
            raise ValueError("Output already exists; use --resume or choose a new directory")
        output.mkdir(parents=True)
        model = model_class.from_pretrained(checkpoint, local_files_only=True)
        tokenizer = tokenizer_class.from_pretrained(checkpoint, local_files_only=True)
        completed, state = 0, None
        write_json(output / "configuration.json", configuration)
        write_json(output / "sampling-exposure.json", _exposure(draws))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    if state:
        optimizer.load_state_dict(state["optimizer"])
        random.setstate(state["python_random_state"])
        torch.set_rng_state(state["torch_rng_state"])
        if torch.cuda.is_available() and state.get("cuda_rng_state") is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng_state"])
    encoded = {row["example_id"]: data for row, data in zip(
        [row for dataset_id in TRAIN_IDS for row in rows_by_dataset[dataset_id]],
        tokenize_examples([row for dataset_id in TRAIN_IDS for row in rows_by_dataset[dataset_id]],
                          tokenizer, max_input_tokens, max_output_tokens))}
    history = [] if not state else state["history"]
    if completed == 0 and not (output / "evaluation-000.json").exists():
        evaluate_checkpoint(model, tokenizer, torch, splits["validation"], composition["validation_membership"],
                            batch_size=batch_size, device=device, max_input_tokens=max_input_tokens,
                            max_output_tokens=max_output_tokens, update=0, output=output)
    model.train()
    for update in range(completed + 1, updates + 1):
        batch_draws = draws[(update - 1) * batch_size:update * batch_size]
        batch = make_batch([encoded[row["example_id"]] for _, row in batch_draws],
                           tokenizer.pad_token_id, torch, device)
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        history.append({"update": update, "loss": float(loss.detach().cpu()),
                        "datasets": [dataset_id for dataset_id, _ in batch_draws],
                        "example_ids": [row["example_id"] for _, row in batch_draws]})
        if update in EVAL_UPDATES:
            checkpoint_dir = output / f"checkpoint-{update:03d}"
            _save_checkpoint(checkpoint_dir, model, tokenizer, configuration, update)
            torch.save({"completed_updates": update, "optimizer": optimizer.state_dict(), "history": history,
                        "python_random_state": random.getstate(), "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}, state_path)
            evaluation = evaluate_checkpoint(model, tokenizer, torch, splits["validation"],
                composition["validation_membership"], batch_size=batch_size, device=device,
                max_input_tokens=max_input_tokens, max_output_tokens=max_output_tokens,
                update=update, output=output)
            write_json(output / f"training-summary-{update:03d}.json", {"arm": arm, "completed_updates": update,
                "training_loss_mean": sum(item["loss"] for item in history) / len(history),
                "history": history, "latest_evaluation": deepcopy(evaluation["metrics"]),
                "test_evaluated": False})
            model.train()
    return {"arm": arm, "completed_updates": updates}


def _parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run-arm")
    run.add_argument("--arm", choices=("adaptation", "control"), required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    run.add_argument("--registry-root", type=Path, default=Path("data/registry"))
    run.add_argument("--seed", type=int, default=20261204)
    run.add_argument("--updates", type=int, default=300)
    run.add_argument("--batch-size", type=int, default=4)
    run.add_argument("--learning-rate", type=float, default=5e-5)
    run.add_argument("--device", default="cuda")
    run.add_argument("--resume", action="store_true")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    probabilities = ({"DS000009": 0.8, "DS000010": 0.2} if args.arm == "adaptation" else
                     {"DS000009": 599 / 1629, "DS000010": 1030 / 1629})
    run_arm(arm=args.arm, probabilities=probabilities, output=args.output,
            checkpoint=args.checkpoint, registry_root=args.registry_root, seed=args.seed,
            updates=args.updates, batch_size=args.batch_size, learning_rate=args.learning_rate,
            device=args.device, resume=args.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
