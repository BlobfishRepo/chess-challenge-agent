"""Fine-tune an encoder and classification head directly on grammar meanings."""

from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
from importlib.metadata import version
import json
import math
from pathlib import Path
import random

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, meaning_key
from chess_app.nlp.dataset import load_wording_prepared
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.intent import INTENT_PREFIX, IntentTranslator, intent_prompt, pooled_logits
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.model import ml_dependencies
from chess_app.nlp.training import checkpoint_score


def _save(path, encoder, head, tokenizer, config, epoch, role):
    from safetensors.torch import save_file
    new_directory(path)
    encoder.save_pretrained(str(path / "encoder"))
    tokenizer.save_pretrained(str(path))
    save_file({key: value.detach().cpu().contiguous() for key, value in head.state_dict().items()}, str(path / "classifier.safetensors"))
    write_json(path / "intent_configuration.json", {**config, "checkpoint_epoch": epoch, "checkpoint_role": role})


def train_intent(dataset: Path, output: Path, model_path: Path, *, epochs: int = 24,
                 batch_size: int = 8, threads: int = 4, seed: int = 42,
                 encoder_learning_rate: float = .0001, head_learning_rate: float = .001,
                 allow_agent_labels: bool = False, allow_seed_data: bool = False) -> dict:
    if output.exists(): raise ValueError("Choose a new output directory")
    if min(epochs, batch_size, threads) < 1 or not all(math.isfinite(v) and v > 0 for v in (encoder_learning_rate, head_learning_rate)):
        raise ValueError("Training settings must be positive and finite")
    manifest, splits = load_wording_prepared(dataset)
    all_rows = [r for rows in splits.values() for r in rows]
    if any(r["provenance"] == "agent_annotation"
           or (r["provenance"] == "human_annotation" and r.get("human_reviewed") is not True)
           for r in all_rows) and not allow_agent_labels:
        raise ValueError("AI-authored or unreviewed labels require --allow-agent-labels")
    if any(r["provenance"] == "developer_seed" for r in all_rows) and not allow_seed_data:
        raise ValueError("Developer references require --allow-seed-data")
    targets_by_key = {}
    for row in splits["train"]:
        result = TranslationResult.from_dict(row["target"])
        if result.status != "translated":
            result = TranslationResult(result.status, reason=(
                "This restriction requires capabilities outside the current turn-local grammar."
                if result.status == "unsupported" else "Clarify the intended meaning or missing parameter before translating."))
        targets_by_key[meaning_key(result)] = result
    keys = sorted(targets_by_key)
    targets = [targets_by_key[key] for key in keys]
    if {target.status for target in targets} != {"translated", "ambiguous", "unsupported"}:
        raise ValueError("Intent training requires both rules and rejection classes")
    label_map = {key: index for index, key in enumerate(keys)}
    torch, _, tokenizer_class = ml_dependencies()
    from transformers import T5EncoderModel, set_seed
    set_seed(seed)
    torch.set_num_threads(threads)
    tokenizer = tokenizer_class.from_pretrained(str(model_path), local_files_only=True)
    encoder, loading = T5EncoderModel.from_pretrained(str(model_path), local_files_only=True, output_loading_info=True)
    if loading.get("missing_keys"):
        raise ValueError(f"Missing pretrained encoder weights: {loading['missing_keys']}")
    head = torch.nn.Linear(encoder.config.d_model, len(targets))
    encoded = []
    labels = []
    for row in splits["train"]:
        item = tokenizer(intent_prompt(row["text"]), truncation=False)
        if len(item["input_ids"]) > 256:
            raise ValueError("Input token limit exceeded; no truncation is allowed")
        encoded.append(item)
        labels.append(label_map[meaning_key(TranslationResult.from_dict(row["target"]))])
    counts = Counter(labels)
    classes_by_status = Counter(target.status for target in targets)
    weights = torch.tensor([len(labels) / (3 * classes_by_status[targets[i].status] * counts[i]) for i in range(len(targets))], dtype=torch.float32)
    optimizer = torch.optim.AdamW([{"params": encoder.parameters(), "lr": encoder_learning_rate},
                                  {"params": head.parameters(), "lr": head_learning_rate}])
    new_directory(output)
    config = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
              "model_type": "t5_encoder_intent", "prompt_prefix": INTENT_PREFIX, "max_input_tokens": 256,
              "targets": [r.to_dict() for r in targets], "base_model": str(model_path),
              "dataset": str(dataset), "dataset_manifest": manifest, "human_reviewed": False,
              "seed": seed, "epochs": epochs, "batch_size": batch_size, "threads": threads,
              "encoder_learning_rate": encoder_learning_rate, "head_learning_rate": head_learning_rate,
              "loss": "Cross entropy weighted equally across statuses, then equally across grammar classes within each status",
              "class_weights": weights.tolist(), "class_counts": dict(counts),
              # Transformers 5 may return a set here; persist deterministic JSON.
              "encoder_missing_keys": sorted(loading.get("missing_keys", [])),
              "encoder_source_configuration": read_json(model_path / "nlp_configuration.json")
              if (model_path / "nlp_configuration.json").is_file() else None,
              "packages": {name: version(name) for name in ("torch", "transformers", "tokenizers", "safetensors")}}
    write_json(output / "configuration.json", config)
    rng = random.Random(seed)
    best_score, best_state, best_epoch, stale = None, None, None, 0
    history = []

    class LiveIntent:
        def translate(self, text):
            batch = tokenizer(intent_prompt(text), return_tensors="pt", truncation=False)
            if batch["input_ids"].shape[-1] > 256:
                raise ValueError("Validation input too long")
            with torch.inference_mode():
                index = int(pooled_logits(encoder, head, torch, batch).argmax(dim=-1)[0])
            return targets[index]

    for epoch in range(1, epochs + 1):
        encoder.train()
        head.train()
        order = list(range(len(encoded)))
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            batch = tokenizer.pad([encoded[i] for i in indices], padding=True, return_tensors="pt")
            gold = torch.tensor([labels[i] for i in indices], dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(pooled_logits(encoder, head, torch, batch), gold, weight=weights)
            if not torch.isfinite(loss): raise ValueError("Nonfinite classification loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(encoder.parameters()) + list(head.parameters()), 1)
            optimizer.step()
            losses.append(float(loss.detach()))
        encoder.eval()
        head.eval()
        report, val_loss = None, None
        if epoch % 2 == 0 or epoch == epochs:
            report = evaluate_examples(splits["validation"], LiveIntent())
            total_loss = 0.0
            with torch.inference_mode():
                for row in splits["validation"]:
                    batch = tokenizer(intent_prompt(row["text"]), return_tensors="pt", truncation=False)
                    gold = torch.tensor([label_map[meaning_key(TranslationResult.from_dict(row["target"]))]])
                    total_loss += float(torch.nn.functional.cross_entropy(pooled_logits(encoder, head, torch, batch), gold))
            val_loss = total_loss / len(splits["validation"])
            score = checkpoint_score(report["metrics"], val_loss)
            if best_score is None or score > best_score:
                best_score, best_epoch, stale = score, epoch, 0
                best_state = (deepcopy(encoder.state_dict()), deepcopy(head.state_dict()))
            else:
                stale += 1
        record = {"epoch": epoch, "training_loss": sum(losses) / len(losses), "validation_loss": val_loss,
                  "validation": report["metrics"] if report else None}
        history.append(record)
        write_json(output / f"epoch-{epoch:03d}.json", {"training": record, "validation_report": report})
        status = f"{report['metrics']['canonical_match_rate']:.3f}" if report else "not-evaluated"
        print(f"epoch={epoch} classification_loss={record['training_loss']:.4f} validation_exact={status}", flush=True)
        if stale >= 5:
            break
    _save(output / "last", encoder, head, tokenizer, config, epoch, "last")
    encoder.load_state_dict(best_state[0])
    head.load_state_dict(best_state[1])
    _save(output / "best", encoder, head, tokenizer, config, best_epoch, "best")
    write_json(output / "training_summary.json", {"best_epoch": best_epoch, "last_epoch": epoch,
               "selection": "Validation balanced behavior and false acceptance, then status, canonical match, classification loss",
               "history": history, "test_used_for_selection": False})
    del encoder, head, optimizer, best_state
    with (output / ".gitignore").open("x", encoding="utf-8") as stream:
        stream.write("/best/encoder/*.safetensors\n/last/encoder/*.safetensors\n/best/classifier.safetensors\n/last/classifier.safetensors\n")
    translator = IntentTranslator(output / "best", torch_threads=threads)
    validation = evaluate_examples(splits["validation"], translator)
    test = evaluate_examples(splits["test"], translator)
    report = {"checkpoint": str(output / "best"), "best_epoch": best_epoch, "validation": validation, "test": test,
              "test_used_for_selection": False, "limitations": manifest["limitations"], "human_reviewed": False}
    write_json(output / "results.json", report)
    return {"checkpoint": report["checkpoint"], "validation": validation["metrics"], "test": test["metrics"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=24)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--encoder-learning-rate", type=float, default=.0001)
    parser.add_argument("--head-learning-rate", type=float, default=.001)
    parser.add_argument("--allow-agent-labels", action="store_true")
    parser.add_argument("--allow-seed-data", action="store_true")
    args = vars(parser.parse_args(argv))
    args["model_path"] = args.pop("model")
    try:
        print(json.dumps(train_intent(**args), indent=2))
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
