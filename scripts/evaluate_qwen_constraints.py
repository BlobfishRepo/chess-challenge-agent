"""Replay the Qwen pilot validation with completion-only grammar constraints."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, median, quantiles

from chess_app.nlp.causal import CausalTranslator
from chess_app.nlp.composition import compose_registry_datasets
from chess_app.nlp.contracts import TranslationResult, model_target
from chess_app.nlp.evaluation import evaluate_examples, summarize_details
from chess_app.nlp.io import read_json, write_json
from chess_app.registry.releases import _training_row
from chess_app.registry.storage import RegistryPaths, RegistrySnapshot, read_jsonl


def recorded_validation(run, config, membership, epochs):
    """Recover the selected examples from the original validation artifacts."""
    selected = {example_id for ids in membership.values() for example_id in ids}
    reference = None
    for epoch in epochs:
        details = read_json(run / f"epoch-{epoch:03d}.json")["validation_report"]["details"]
        rows = {}
        for row in details:
            example_id = row["example_id"]
            if example_id not in selected:
                continue
            if example_id in rows:
                raise ValueError(f"Duplicate validation example {example_id} at epoch {epoch}")
            rows[example_id] = {
                "example_id": example_id, "group_id": row["group_id"],
                "text": row["text"], "target": row["expected"],
                "fixtures": [{key: value for key, value in case.items()
                              if key not in {"correct", "predicted_violated"}}
                             for case in row["fixtures"]],
            }
        if set(rows) != selected or (reference is not None and reference != rows):
            raise ValueError(f"Recorded validation membership or labels differ at epoch {epoch}")
        reference = rows
    paths = RegistryPaths(Path(config.get("registry_path", "data/registry")))
    examples = {row["example_id"]: row for row in read_jsonl(paths.examples)
                if row["example_id"] in selected}

    def referenced(path, key):
        ids = {row[key] for row in examples.values()}
        return [row for row in read_jsonl(path) if row[key] in ids]

    snapshot = RegistrySnapshot(
        challenges=referenced(paths.challenges, "challenge_id"),
        text_variants=referenced(paths.text_variants, "text_variant_id"),
        annotations=referenced(paths.annotations, "annotation_id"),
    )
    validation_rows = []
    for example_id in sorted(selected):
        row = _training_row(snapshot, examples[example_id], allow_nlp_machine_checked=True)
        if any(row[key] != value for key, value in reference[example_id].items()):
            raise ValueError(f"Registry row differs from recorded validation example {example_id}")
        validation_rows.append(row)
    return validation_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--epochs", nargs="+", type=int, default=[5, 10])
    parser.add_argument("--population", nargs="+", help="Evaluate only these recorded validation populations")
    parser.add_argument("--output-dir", type=Path, help="Save new evaluation files separately from training")
    args = parser.parse_args()
    run_config = read_json(args.run / "configuration.json")
    config = run_config["dataset_composition"]
    membership = run_config.get("validation_generation_membership", config["validation_membership"])
    if args.population:
        if not set(args.population) <= membership.keys() or not args.output_dir:
            parser.error("--population requires recorded validation names and --output-dir")
        membership = {name: membership[name] for name in args.population}
        validation_rows = recorded_validation(args.run, config, membership, args.epochs)
        reference_rows = validation_rows
    else:
        train_ids = [source["dataset_id"] for source in config["training_sources"]]
        validation_ids = [source["dataset_id"] for source in config["validation_sources"]]
        composition, splits = compose_registry_datasets(
            Path(config.get("registry_path", "data/registry")), train_ids, validation_ids)
        for key in ("combined_train_sha256", "combined_validation_sha256", "validation_membership"):
            if composition[key] != config[key]:
                raise ValueError(f"Pilot dataset mismatch: {key}")
        generation_ids = {example_id for ids in membership.values() for example_id in ids}
        validation_rows = [row for row in splits["validation"] if row["example_id"] in generation_ids]
        reference_rows = splits["train"] + splits["validation"]
    output_dir = args.output_dir or args.run
    output_dir.mkdir(parents=True, exist_ok=True)
    for epoch in args.epochs:
        output = output_dir / f"constrained-{epoch:03d}.json"
        if output.exists():
            raise ValueError(f"Output already exists: {output}")
        old = read_json(args.run / f"epoch-{epoch:03d}.json")
        baseline = {row["example_id"]: row for row in old["validation_report"]["details"]}
        translator = CausalTranslator(args.run / f"checkpoint-{epoch:03d}", "cuda", constrained=True)
        torch = translator.torch
        constraint = translator.constraint
        targets = {model_target(TranslationResult.from_dict(row["target"])) for row in reference_rows}
        for target in sorted(targets):
            ids = translator.tokenizer(target, add_special_tokens=False)["input_ids"]
            prefix = ""
            constraint.reset()
            for token in ids:
                fragment = constraint.fragments[token]
                if any(not constraint.recognizer.status(prefix + fragment[:end])[0]
                       for end in range(1, len(fragment) + 1)):
                    raise ValueError(f"Reference continuation rejected: {prefix + fragment!r}")
                prefix += fragment
            if prefix != translator.tokenizer.decode(ids, skip_special_tokens=True):
                raise ValueError(f"Tokenizer fragment mismatch: {target}")
            constraint.recognizer.validate_complete(prefix)
        print(f"Epoch {epoch}: verified {len(targets)} distinct reference targets", flush=True)
        torch.cuda.reset_peak_memory_stats()
        report = evaluate_examples(validation_rows, translator, progress=lambda i, _: (
            print(f"Epoch {epoch}: example {i}/{len(validation_rows)}", flush=True)
            if i % 25 == 1 else None))
        details = {row["example_id"]: row for row in report["details"]}
        populations = {}
        for name, ids in {**membership, "combined": list(details)}.items():
            rows = [details[item] for item in ids]
            raw = [translator.generations[row["text"]] for row in rows]
            latencies = [item["latency_seconds"] for item in raw]
            transitions = Counter()
            targets = {}
            for row in rows:
                prior = baseline[row["example_id"]]
                def label(item):
                    if item["canonical_match"]:
                        return "exact"
                    return "executable_incorrect" if item["actual_status"] == "translated" else "invalid_or_rejected"
                transitions[f"{label(prior)} -> {label(row)}"] += 1
                targets.setdefault(tuple(row["expected"]["rules"]), []).append(row["canonical_match"])
            populations[name] = {**summarize_details(rows), "transitions": dict(transitions),
                "target_macro_exact": mean(map(mean, targets.values())),
                "truncations": sum(item["truncated"] for item in raw),
                "constraint_failures": sum(item.get("constraint_failure", False) for item in raw),
                "mean_tokens": mean(item["generated_tokens"] for item in raw),
                "latency_seconds": {"mean": mean(latencies), "median": median(latencies),
                                    "p95": (quantiles(latencies, n=100, method="inclusive")[94]
                                            if len(latencies) > 1 else latencies[0])}}
        write_json(output, {"epoch": epoch, "populations": populations, "validation_report": report,
                           "raw_generations": translator.generations,
                           "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                           "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
        print(f"Saved {output}", flush=True)
        del translator, constraint
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
