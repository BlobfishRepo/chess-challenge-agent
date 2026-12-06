"""Small supervised seq2seq training loop with generated validation metrics."""

from __future__ import annotations

from copy import deepcopy
from importlib.metadata import version
import math
from pathlib import Path
import platform
import random
import subprocess
from time import perf_counter

from chess_app.nlp.contracts import (GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult,
                                     meaning_key, model_target, parse_model_output)
from chess_app.nlp.dataset import load_prepared
from chess_app.nlp.evaluation import evaluate_examples, summarize_details
from chess_app.nlp.io import new_directory, write_json
from chess_app.nlp.model import (PROMPT_PREFIX, Seq2SeqTranslator, input_prompt, load_native_tokenizer,
                                ml_dependencies, parse_target_output)


def git_provenance():
    root = Path(__file__).resolve().parents[2]
    git = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    try:
        commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output([*git, "status", "--porcelain"], text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": bool(status.strip())}


def add_grammar_tokens(tokenizer) -> int:
    from chess_app.grammar.registry import FUNCTIONS, SYMBOL_TYPES
    from tokenizers import AddedToken
    vocabulary = sorted(set(FUNCTIONS) | set(SYMBOL_TYPES) |
        {"CHALLENGE", "FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN",
         "WITHIN", "WITHIN_AFTER", "EACH_BLOCK", "TRANSLATED", "AMBIGUOUS", "UNSUPPORTED"})
    # Single-letter symbols must not split ordinary words such as "The" or "ALLow".
    return tokenizer.add_tokens([AddedToken(token, single_word=True, normalized=False) for token in vocabulary])


def resize_grammar_embeddings(model, tokenizer_size: int) -> None:
    """Preserve the tying actually loaded from the pretrained checkpoint."""
    inputs = model.get_input_embeddings()
    if tokenizer_size <= inputs.num_embeddings:
        return
    output = model.get_output_embeddings()
    # FLAN checkpoints can declare tied weights yet store a distinct pretrained
    # projection. Transformers preserves it at load time, but resize reties
    # from the configuration unless we reconcile the flag first.
    if (getattr(model.config, "tie_word_embeddings", False) and output is not None
            and inputs.weight.data_ptr() != output.weight.data_ptr()):
        model.config.tie_word_embeddings = False
    model.resize_token_embeddings(tokenizer_size)


def tokenize_examples(rows, tokenizer, max_input_tokens: int, max_output_tokens: int,
                      target_representation="grammar") -> list[dict]:
    """Fail on unknown target tokens, lossy round trips, and length overflow."""
    encoded = []
    for row in rows:
        target = TranslationResult.from_dict(row["target"])
        input_ids = tokenizer(input_prompt(row["text"]), truncation=False)["input_ids"]
        output = model_target(target)
        if target_representation == "conservative-ir" and target.status == "translated":
            from chess_app.nlp.grounding_ir import encode
            output = "TRANSLATED " + encode(target.rules[0])
        labels = tokenizer(output, truncation=False)["input_ids"]
        if len(input_ids) > max_input_tokens or len(labels) > max_output_tokens:
            raise ValueError(f"Token limit exceeded for {row['example_id']}; no truncation is allowed")
        if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in labels:
            raise ValueError(f"Unknown target tokens for {row['example_id']}; use a lossless tokenizer")
        recovered = parse_target_output(tokenizer.decode(labels, skip_special_tokens=True), target_representation)
        if meaning_key(recovered) != meaning_key(target):
            raise ValueError(f"Lossy target-tokenizer round trip for {row['example_id']}")
        encoded.append({"input_ids": input_ids, "attention_mask": [1] * len(input_ids), "labels": labels})
    return encoded


def make_batch(items: list[dict], pad_id: int, torch, device: str) -> dict:
    max_input = max(len(item["input_ids"]) for item in items)
    max_output = max(len(item["labels"]) for item in items)
    return {key: torch.tensor([item[key] + [padding] * (length - len(item[key])) for item in items],
                              dtype=torch.long, device=device)
            for key, length, padding in (("input_ids", max_input, pad_id),
                                         ("attention_mask", max_input, 0), ("labels", max_output, -100))}


class _LiveTranslator(Seq2SeqTranslator):
    def __init__(self, model, tokenizer, torch, device, max_input_tokens, max_output_tokens, constrained=True):
        self.model, self.tokenizer, self.torch, self.device = model, tokenizer, torch, device
        self.max_input_tokens, self.max_output_tokens = max_input_tokens, max_output_tokens
        self.constrained_decoding = constrained
        self._prefix_constraint = None
        self.generations = {}

    def translate(self, text: str) -> TranslationResult:
        started = perf_counter()
        diagnostic = self.inspect(text)
        diagnostic["latency_seconds"] = perf_counter() - started
        self.generations[text] = diagnostic
        if diagnostic["validation_error"]:
            raise ValueError(diagnostic["validation_error"])
        return TranslationResult.from_dict(diagnostic["translation"])


def checkpoint_score(metrics: dict, validation_loss: float) -> tuple:
    """Balance allowed/forbidden moves and penalize accepting rejected requests."""
    balanced = metrics["macro_balanced_behavior_accuracy"] or 0
    false_acceptance = metrics["false_acceptance_rate"] or 0
    return (balanced * (1 - false_acceptance), balanced, metrics["status_accuracy"],
            metrics["canonical_match_rate"], -validation_loss)


def selection_score(metrics, by_dataset, loss, policy, dataset=None):
    selected = by_dataset[dataset] if dataset else metrics
    if policy == "legacy":
        return checkpoint_score(selected, loss)
    reports = list(by_dataset.values()) if policy == "macro-canonical" else [selected]
    return tuple(sum(report[key] for report in reports) / len(reports)
                 for key in ("canonical_match_rate", "status_accuracy")) + (-loss,)


def validation_token_loss(model, data: list[dict], tokenizer, torch, batch_size: int, device: str) -> float:
    total, tokens = 0.0, 0
    with torch.inference_mode():
        for start in range(0, len(data), batch_size):
            batch = make_batch(data[start:start + batch_size], tokenizer.pad_token_id, torch, device)
            count = int((batch["labels"] != -100).sum().item())
            loss = float(model(**batch).loss.detach().cpu())
            if not math.isfinite(loss):
                raise ValueError("Nonfinite validation loss")
            total += loss * count
            tokens += count
    return total / tokens


def _save_checkpoint(path, model, tokenizer, configuration, epoch, role):
    new_directory(path)
    model.save_pretrained(str(path))
    tokenizer.save_pretrained(str(path))
    write_json(path / "nlp_configuration.json", {**configuration, "checkpoint_epoch": epoch, "checkpoint_role": role})


def fit_model(model, tokenizer, train_rows, validation_rows, *, output: Path, epochs: int,
              batch_size: int, learning_rate: float, seed: int, device: str,
              max_input_tokens: int, max_output_tokens: int, configuration: dict,
              eval_every_epochs: int = 1, stop_on_perfect: bool = False,
              validation_mode: str = "generation", validation_membership=None,
              selection_policy="legacy", selection_dataset=None, constrained_validation=True,
              progress_every: int = 25, save_evaluation_checkpoints: bool = False) -> dict:
    """No test rows enter this function. Save the best epoch by generated validation score."""
    if progress_every < 0:
        raise ValueError("Progress interval cannot be negative")
    torch, _, _ = ml_dependencies()
    representation = configuration.get("target_representation", "grammar")
    train_data = tokenize_examples(train_rows, tokenizer, max_input_tokens, max_output_tokens, representation)
    validation_data = tokenize_examples(validation_rows, tokenizer, max_input_tokens, max_output_tokens, representation)
    if not train_data or not validation_data or eval_every_epochs < 1:
        raise ValueError("Nonempty training/evaluation data and a positive evaluation interval are required")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    best_score = None
    best_state = None
    best_epoch = None
    history = []
    rng = random.Random(seed)
    if validation_mode == "known-rules":
        from chess_app.nlp.catalogue import KnownRuleTranslator
        translator = KnownRuleTranslator.from_training(model, tokenizer, torch, device, max_input_tokens, max_output_tokens, train_rows)
    elif validation_mode == "generation":
        translator = _LiveTranslator(model, tokenizer, torch, device, max_input_tokens, max_output_tokens,
                                     constrained_validation)
        translator.target_representation = representation
    else:
        raise ValueError("Unknown validation decoding mode")
    for epoch in range(1, epochs + 1):
        epoch_started = perf_counter()
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        batch_count = math.ceil(len(train_data) / batch_size)
        if progress_every:
            print(f"epoch={epoch}/{epochs} phase=train batches={batch_count}", flush=True)
        model.train()
        order = list(range(len(train_data)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), batch_size):
            batch = make_batch([train_data[index] for index in order[start:start + batch_size]], tokenizer.pad_token_id, torch, device)
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch).loss
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
            if progress_every and len(losses) % progress_every == 0:
                print(f"epoch={epoch}/{epochs} phase=train batch={len(losses)}/{batch_count} "
                      f"elapsed={perf_counter() - epoch_started:.1f}s", flush=True)
        model.eval()
        if progress_every:
            print(f"epoch={epoch}/{epochs} phase=validation_loss "
                  f"training_elapsed={perf_counter() - epoch_started:.1f}s", flush=True)
        val_loss = validation_token_loss(model, validation_data, tokenizer, torch, batch_size, device)
        report, metrics, by_dataset = None, None, None
        translator.generations.clear()
        if epoch % eval_every_epochs == 0 or epoch == epochs:
            decoding_started = perf_counter()
            if progress_every:
                print(f"epoch={epoch}/{epochs} phase=validation_decode examples={len(validation_rows)} "
                      f"mode={validation_mode} constrained={constrained_validation}", flush=True)

            def log_example(index, row):
                if index == 1 or index % progress_every == 0 or index == len(validation_rows):
                    print(f"epoch={epoch}/{epochs} phase=validation_decode "
                          f"starting_example={index}/{len(validation_rows)} id={row['example_id']} "
                          f"elapsed={perf_counter() - decoding_started:.1f}s", flush=True)

            report = evaluate_examples(validation_rows, translator, progress=log_example if progress_every else None)
            metrics = report["metrics"]
            details = {row["example_id"]: row for row in report["details"]}
            by_dataset = {name: summarize_details([details[eid] for eid in ids])
                          for name, ids in (validation_membership or {}).items()}
            report["per_dataset"] = by_dataset
            score = selection_score(metrics, by_dataset, val_loss, selection_policy, selection_dataset)
            if best_score is None or score > best_score:
                best_score, best_epoch = score, epoch
                best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            if save_evaluation_checkpoints:
                _save_checkpoint(output / f"checkpoint-{epoch:03d}", model, tokenizer, configuration, epoch, "evaluation")
        history.append({"epoch": epoch, "training_loss": sum(losses) / len(losses),
                        "optimizer_updates": epoch * batch_count,
                        "runtime_seconds": perf_counter() - epoch_started,
                        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(device)
                        if str(device).startswith("cuda") else None,
                        "validation_loss": val_loss, "validation": metrics, "validation_by_dataset": by_dataset})
        diagnostic_key = "candidate_scoring" if validation_mode == "known-rules" else "raw_generations"
        write_json(output / f"epoch-{epoch:03d}.json", {"training": history[-1], "validation_report": report,
                   diagnostic_key: dict(translator.generations)})
        status = f"{metrics['status_accuracy']:.3f}" if metrics else "not-evaluated"
        print(f"epoch={epoch} loss={history[-1]['training_loss']:.4f} validation_loss={val_loss:.4f} validation_status={status}", flush=True)
        if stop_on_perfect and metrics and metrics["canonical_match_rate"] == 1:
            break
    _save_checkpoint(output / "last", model, tokenizer, configuration, epoch, "last")
    model.load_state_dict(best_state)
    _save_checkpoint(output / "best", model, tokenizer, configuration, best_epoch, "best")
    summary = {"best_epoch": best_epoch, "last_epoch": epoch,
               "validation_mode": validation_mode,
               "dataset_composition": deepcopy(configuration.get("dataset_composition")),
               "selection": ("validation macro balanced behavior times (1 - false acceptance), balanced behavior, status accuracy, canonical match, then lowest validation token loss"
                             if selection_policy == "legacy" else "canonical match, status accuracy, then lowest pooled validation token loss"),
               "selection_policy": selection_policy, "selection_dataset": selection_dataset,
               "evaluation_interval_epochs": eval_every_epochs, "history": history, "test_evaluated": False}
    write_json(output / "training_summary.json", summary)
    return summary


def train(dataset: Path | list[Path] | None, output: Path, *, model_name: str = "google/flan-t5-small", revision: str = "main",
          epochs: int = 10, batch_size: int = 4, learning_rate: float = 3e-4, seed: int = 0,
          device: str = "cpu", max_input_tokens: int = 256, max_output_tokens: int = 384,
          allow_seed_data: bool = False, local_files_only: bool = False, torch_threads: int = 1,
          tokenizer_mode: str = "native", eval_every_epochs: int = 1,
          allow_agent_labels: bool = False, validation_datasets: list[Path] | None = None,
          dataset_ids: list[str] | None = None, validation_dataset_ids: list[str] | None = None,
          registry_root: Path = Path("data/registry"), protected_holdouts=None,
          selection_policy="legacy", selection_dataset=None, unconstrained_validation=False,
          progress_every: int = 25, target_representation="grammar",
          save_evaluation_checkpoints: bool = False) -> dict:
    if target_representation not in {"grammar", "conservative-ir"}:
        raise ValueError("Unknown target representation")
    if target_representation == "conservative-ir" and (not unconstrained_validation or tokenizer_mode != "native"):
        raise ValueError("Conservative IR requires native tokenizer and unconstrained greedy validation")
    if tokenizer_mode not in {"native", "grammar"}:
        raise ValueError("tokenizer_mode must be native or grammar")
    if progress_every < 0:
        raise ValueError("Progress interval cannot be negative")
    if min(epochs, batch_size, max_input_tokens, max_output_tokens, torch_threads, eval_every_epochs) < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Training sizes must be positive and learning rate must be finite and positive")
    if output.exists():
        raise ValueError("Training output directory already exists; select a new path")
    dataset_paths = [] if dataset is None else ([dataset] if isinstance(dataset, Path) else [Path(path) for path in dataset])
    if validation_dataset_ids and not dataset_ids:
        raise ValueError("Registry validation IDs require registry training dataset IDs")
    if dataset_ids:
        if dataset_paths or validation_datasets: raise ValueError("Choose prepared dataset paths or registry dataset IDs, not both")
        from chess_app.nlp.composition import compose_registry_datasets
        composition, splits = compose_registry_datasets(registry_root, dataset_ids, validation_dataset_ids,
                                                         protected_holdouts=protected_holdouts or ())
        manifest = composition
    elif len(dataset_paths) == 1 and not validation_datasets:
        manifest, splits = load_prepared(dataset_paths[0])
        composition = None
        from chess_app.nlp.composition import protect_holdouts
        protect_holdouts(registry_root, [(dataset_paths[0], manifest, splits["train"])],
                         [(dataset_paths[0], manifest, splits["validation"])], protected_holdouts or ())
    elif dataset_paths:
        from chess_app.nlp.composition import compose_training_datasets
        composition, splits = compose_training_datasets(dataset_paths, validation_datasets, registry_root=registry_root,
                                                         protected_holdouts=protected_holdouts or ())
        manifest = composition
    else:
        raise ValueError("At least one dataset path or dataset ID is required")
    has_seeds = any(row["provenance"] == "developer_seed" for rows in splits.values() for row in rows)
    has_agent_labels = any(row["provenance"] == "agent_annotation"
                           or (row["provenance"] == "human_annotation" and row.get("human_reviewed") is not True)
                           for rows in splits.values() for row in rows)
    has_synthetic = any(row["provenance"] in {"deterministic_synthetic", "external_paraphrase"}
                        for rows in splits.values() for row in rows)
    if has_agent_labels and not allow_agent_labels:
        raise ValueError("AI-authored or unreviewed labels require --allow-agent-labels explicitly")
    if has_seeds and not allow_seed_data:
        raise ValueError("Developer seed data is a wiring pilot only. Pass --allow-seed-data explicitly for a pilot")
    if not any(row["target"]["status"] == "translated" for row in splits["train"]) or not any(row["target"]["status"] == "translated" for row in splits["validation"]):
        raise ValueError("Train and validation must both contain supported grammar examples")
    membership = (composition["validation_membership"] if composition else
                  {manifest.get("dataset_id") or str(dataset_paths[0]): [row["example_id"] for row in splits["validation"]]})
    if selection_policy not in {"legacy", "canonical", "macro-canonical"}:
        raise ValueError(f"Unknown checkpoint selection policy: {selection_policy}")
    if selection_dataset and (selection_dataset not in membership or selection_policy == "macro-canonical"):
        raise ValueError(f"Choose a validation dataset from {sorted(membership)} with legacy or canonical selection")
    torch, model_class, tokenizer_class = ml_dependencies()
    from transformers import set_seed
    torch.set_num_threads(torch_threads)
    set_seed(seed)
    # Downloads and library caches are confined to this new, explicit run directory.
    git = git_provenance()
    new_directory(output)
    cache = output / "model-cache"
    tokenizer = load_native_tokenizer(tokenizer_class, model_name, revision=revision, cache_dir=str(cache),
                                      local_files_only=local_files_only)
    model = model_class.from_pretrained(model_name, revision=revision, cache_dir=str(cache), local_files_only=local_files_only)
    # This full-parameter AdamW loop has no mixed-precision optimizer or scaler.
    # Safely promote an FP16/BF16 pretrained checkpoint before taking updates.
    model = model.float()
    added_tokens = add_grammar_tokens(tokenizer) if tokenizer_mode == "grammar" else 0
    if added_tokens:
        resize_grammar_embeddings(model, len(tokenizer))
    configuration = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                     "model_family": model.config.model_type,
                     "parameter_dtype": str(next(model.parameters()).dtype),
                     "model_name": model_name, "requested_revision": revision,
                     "resolved_revision": getattr(model.config, "_commit_hash", None),
                     "git": git, "tokenizer_class": type(tokenizer).__name__,
                     "tokenizer_size": len(tokenizer),
                     "tie_word_embeddings": getattr(model.config, "tie_word_embeddings", None),
                     "prompt_prefix": PROMPT_PREFIX, "max_input_tokens": max_input_tokens, "max_output_tokens": max_output_tokens,
                     "epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
                     "seed": seed, "device": device, "torch_threads": torch_threads,
                     "pilot_only": has_seeds or has_agent_labels or has_synthetic,
                     "agent_labels": has_agent_labels, "synthetic_data": has_synthetic,
                     "human_reviewed": not (has_seeds or has_agent_labels or has_synthetic),
                     "tokenizer_mode": tokenizer_mode, "added_tokens": added_tokens,
                     "target_representation": target_representation,
                     "eval_every_epochs": eval_every_epochs, "progress_every": progress_every,
                     "validation_decoding": {"constrained": not unconstrained_validation, "num_beams": 1, "do_sample": False},
                     "selection_policy": selection_policy, "selection_dataset": selection_dataset,
                     "protected_holdouts": protected_holdouts or [],
                     "example_ids": {split: [row["example_id"] for row in splits[split]] for split in ("train", "validation")},
                     "validation_membership": membership,
                     "python": platform.python_version(), "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers")},
                     "dataset_manifest": deepcopy(manifest),
                     "dataset_composition": deepcopy(composition)}
    write_json(output / "configuration.json", configuration)
    return fit_model(model, tokenizer, splits["train"], splits["validation"], output=output, epochs=epochs,
                     batch_size=batch_size, learning_rate=learning_rate, seed=seed, device=device,
                     max_input_tokens=max_input_tokens, max_output_tokens=max_output_tokens, configuration=configuration,
                     eval_every_epochs=eval_every_epochs, validation_membership=membership,
                     selection_policy=selection_policy, selection_dataset=selection_dataset,
                     constrained_validation=not unconstrained_validation, progress_every=progress_every,
                     save_evaluation_checkpoints=save_evaluation_checkpoints)
