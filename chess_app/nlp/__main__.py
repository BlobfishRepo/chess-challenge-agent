"""Command line workflow for auditing, annotating, training, and testing translation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult, text_hash
from chess_app.nlp.dataset import (audit_sources, check_source_annotations, load_prepared,
                                   load_wording_prepared, make_queue, prepare_dataset, validate_example)
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.paths import ORIGINAL_CHALLENGES, REALISTIC_ANNOTATIONS
from chess_app.nlp.templates import TemplateTranslator


def _translator(args):
    if args.backend == "template":
        return TemplateTranslator()
    if args.backend == "openai":
        from chess_app.nlp.api import OpenAITranslator
        return OpenAITranslator(args.api_model, timeout=args.api_timeout)
    if args.checkpoint is None:
        raise ValueError("The seq2seq backend requires --checkpoint")
    if args.backend == "intent":
        from chess_app.nlp.intent import IntentTranslator
        return IntentTranslator(args.checkpoint, args.device, args.torch_threads)
    if args.backend == "known-rules":
        from chess_app.nlp.catalogue import KnownRuleTranslator
        return KnownRuleTranslator(args.checkpoint, args.device, args.torch_threads)
    from chess_app.nlp.model import Seq2SeqTranslator
    return Seq2SeqTranslator(args.checkpoint, args.device, args.torch_threads)


def _add_backend(parser):
    parser.add_argument("--backend", choices=("template", "seq2seq", "known-rules", "intent", "openai"), default="template")
    parser.add_argument("--api-model", default="", help="Available OpenAI model ID supporting Structured Outputs")
    parser.add_argument("--api-timeout", type=float, default=60, help="Timeout in seconds for each API request")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)


def _synthetic_rows(path: Path) -> list[dict]:
    if path.is_dir():
        examples = path / "examples.json"
        if examples.is_file(): return read_json(examples)
        rows = []
        for name in ("train", "validation", "test"):
            rows.extend(read_json(path / f"{name}.json"))
        return rows
    return read_json(path)


def approve_label(queue: Path, example_id: str, result_path: Path, reviewer: str,
                  group: str, fixtures: Path | None, previous: Path | None, sources: Path) -> list[dict]:
    pending = read_json(queue)
    if not isinstance(pending, list):
        raise ValueError("Review queue must be an array")
    matches = [row for row in pending if isinstance(row, dict) and row.get("example_id") == example_id]
    if len(matches) != 1:
        raise ValueError("Review queue must contain exactly one matching ID")
    row = {key: value for key, value in matches[0].items() if key != "candidate"}
    row.update(target=TranslationResult.from_dict(read_json(result_path)).to_dict(), review_status="approved",
               reviewer=reviewer, group_id=group, fixtures=read_json(fixtures) if fixtures else [])
    validate_example(row)
    check_source_annotations([row], sources)
    annotations = read_json(previous) if previous else []
    if not isinstance(annotations, list):
        raise ValueError("Previous annotations must be an array")
    for existing in annotations:
        validate_example(existing)
    return [existing for existing in annotations if existing["example_id"] != example_id] + [row]


def export_rules(result: TranslationResult, text: str, reviewer: str, path: Path) -> dict:
    if result.status != "translated" or result.assumptions:
        raise ValueError("Only translated rules with resolved assumptions can be exported")
    if not reviewer.strip() or not text.strip():
        raise ValueError("Export requires the reviewed source text and reviewer")
    # Both artifacts are new. Check both before writing either.
    metadata = path.with_name(path.name + ".json")
    if path.exists() or metadata.exists():
        raise ValueError("Export refuses to overwrite existing rules or metadata")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(result.grammar + "\n")
    record = {"grammar_version": GRAMMAR_VERSION, "source_text": text, "source_text_sha256": text_hash(text),
              "reviewer": reviewer, "translation": result.to_dict(),
              "note": "Reviewer attests semantic approval; successful compilation alone is not approval."}
    write_json(metadata, record)
    return {"rules_file": str(path), "metadata": str(metadata)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    audit = commands.add_parser("audit", help="Read-only audit of collected text and label availability")
    audit.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    audit.add_argument("--output", type=Path)
    queue = commands.add_parser("queue", help="Create a separate review queue; candidates remain unapproved")
    queue.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    queue.add_argument("--output", type=Path, required=True)
    label = commands.add_parser("label", help="Record a human-reviewed label in a NEW annotation file")
    label.add_argument("--queue", type=Path, required=True)
    label.add_argument("--id", required=True)
    label.add_argument("--result", type=Path, required=True)
    label.add_argument("--reviewer", required=True)
    label.add_argument("--group", required=True, help="Shared family ID for related examples/paraphrases")
    label.add_argument("--fixtures", type=Path)
    label.add_argument("--previous", type=Path)
    label.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    label.add_argument("--output", type=Path, required=True)
    prepare = commands.add_parser("prepare", help="Freeze checked labels into grouped train/validation/test splits")
    prepare.add_argument("--annotations", type=Path)
    prepare.add_argument("--sources", type=Path, default=ORIGINAL_CHALLENGES)
    prepare.add_argument("--include-seeds", action="store_true", help="Include developer reference data for a wiring pilot")
    prepare.add_argument("--seed", type=int, default=0)
    prepare.add_argument("--output", type=Path, required=True)
    translate = commands.add_parser("translate", help="Generate a checked candidate, without semantic approval")
    translate.add_argument("text")
    translate.add_argument("--output", type=Path)
    translate.add_argument("--show-raw", action="store_true", help="Include model response diagnostics and validation errors")
    _add_backend(translate)
    interactive = commands.add_parser("interactive", help="Load a local seq2seq checkpoint once and translate multiple sentences")
    interactive.add_argument("--checkpoint", type=Path, required=True)
    interactive.add_argument("--device", default="cpu")
    interactive.add_argument("--torch-threads", type=int, default=2)
    interactive.add_argument("--show-raw", action="store_true")
    interactive.add_argument("--backend", choices=("seq2seq", "known-rules", "intent"), default="seq2seq")
    evaluate = commands.add_parser("evaluate", help="Report status, syntax, and behavior metrics")
    evaluate.add_argument("--dataset", type=Path, help="A prepared dataset directory")
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    evaluate.add_argument("--seeds", action="store_true", help="Run developer wiring references without a dataset")
    evaluate.add_argument("--output", type=Path)
    _add_backend(evaluate)
    train = commands.add_parser("train", help="Fine-tune a local seq2seq model with optional ML dependencies")
    train.add_argument("--dataset", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--model", default="google/flan-t5-small")
    train.add_argument("--revision", default="main")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="cpu")
    train.add_argument("--torch-threads", type=int, default=1)
    train.add_argument("--tokenizer-mode", choices=("native", "grammar"), default="native")
    train.add_argument("--eval-every-epochs", type=int, default=1)
    train.add_argument("--max-input-tokens", type=int, default=256)
    train.add_argument("--max-output-tokens", type=int, default=384)
    train.add_argument("--allow-seed-data", action="store_true")
    train.add_argument("--allow-agent-labels", action="store_true", help="Explicitly use AI-authored labels without claiming human approval")
    train.add_argument("--local-files-only", action="store_true")
    export = commands.add_parser("export", help="Export a semantically reviewed candidate for --rules-file")
    export.add_argument("--result", type=Path, required=True)
    export.add_argument("--text", required=True)
    export.add_argument("--reviewer", required=True)
    export.add_argument("--output", type=Path, required=True)
    generate = commands.add_parser("generate-synthetic", help="Generate deterministic Grammar v1.1 synthetic examples")
    generate.add_argument("--config", type=Path)
    generate.add_argument("--count", type=int)
    generate.add_argument("--seed", type=int)
    generate.add_argument("--paraphrases-per-target", type=int)
    generate.add_argument("--max-expression-depth", type=int)
    generate.add_argument("--max-rule-count", type=int)
    generate.add_argument("--tiers", help="Comma-separated complexity tiers, e.g. 1,2,3,4")
    generate.add_argument("--rule-families", help="Comma-separated top-level rule names")
    generate.add_argument("--output", type=Path)
    generate.add_argument("--dry-run", action="store_true", help="Validate and preview without writing files")
    validate_data = commands.add_parser("validate-dataset", help="Validate generated examples and report coverage")
    validate_data.add_argument("--input", type=Path, required=True)
    validate_data.add_argument("--output", type=Path)
    split_data = commands.add_parser("split-dataset", help="Create controlled synthetic train/validation/test splits")
    split_data.add_argument("--input", type=Path, required=True)
    split_data.add_argument("--protocol", choices=("unseen-wording", "unseen-parameters", "unseen-combinations", "unseen-structures"), required=True)
    split_data.add_argument("--seed", type=int, default=2026)
    split_data.add_argument("--output", type=Path, required=True)
    data_report = commands.add_parser("dataset-report", help="Report coverage for generated examples")
    data_report.add_argument("--input", type=Path, required=True)
    data_report.add_argument("--output", type=Path)
    inspect_data = commands.add_parser("inspect-dataset", help="Print a deterministic sample of generated examples")
    inspect_data.add_argument("--input", type=Path, required=True)
    inspect_data.add_argument("--limit", type=int, default=5)
    annotate = commands.add_parser("annotate", help="Interactively review realistic Grammar v1.1 annotations")
    annotate.add_argument("--input", type=Path, default=REALISTIC_ANNOTATIONS)
    annotate.add_argument("--reviewer", required=True)
    annotate.add_argument("--status", choices=("translated", "unsupported", "ambiguous"))
    annotate.add_argument("--reviewed", choices=("yes", "no", "any"), default="any")
    annotate.add_argument("--id")
    annotate.add_argument("--source")
    annotate.add_argument("--unsupported", action="store_true")
    annotate.add_argument("--has-translation", action="store_true")
    annotate.add_argument("--requires-v1-1", action="store_true")
    annotate.add_argument("--session", type=Path)
    annotate.add_argument("--backup-dir", type=Path)
    annotate.add_argument("--editor")
    args = parser.parse_args(argv)
    try:
        if args.command == "generate-synthetic":
            from chess_app.nlp.synthetic import SyntheticConfig, generate_examples, coverage_report, write_generated_dataset
            raw = read_json(args.config) if args.config else {}
            if not isinstance(raw, dict): raise ValueError("Synthetic config must be a JSON object")
            overrides = {name: getattr(args, name) for name in ("count", "seed", "paraphrases_per_target",
                         "max_expression_depth", "max_rule_count") if getattr(args, name) is not None}
            if args.tiers: overrides["tiers"] = [int(value) for value in args.tiers.split(",")]
            if args.rule_families: overrides["rule_families"] = [value.strip().upper() for value in args.rule_families.split(",") if value.strip()]
            config = SyntheticConfig.from_dict({**raw, **overrides})
            if args.dry_run:
                rows, rejected = generate_examples(config)
                report = {"coverage": coverage_report(rows, rejected),
                          "sample": [{"text": row["text"], "grammar": row["target"]["rules"][0]} for row in rows[:5]]}
            else:
                if args.output is None: raise ValueError("--output is required unless --dry-run is used")
                report = write_generated_dataset(args.output, config)
        elif args.command == "validate-dataset":
            from chess_app.nlp.synthetic import validate_synthetic_rows
            report = validate_synthetic_rows(_synthetic_rows(args.input))
            if args.output: write_json(args.output, report)
        elif args.command == "split-dataset":
            from chess_app.nlp.synthetic import write_splits
            report = write_splits(_synthetic_rows(args.input), args.output, args.protocol, args.seed)
        elif args.command == "dataset-report":
            from chess_app.nlp.synthetic import coverage_report, validate_synthetic_rows
            rows = _synthetic_rows(args.input); validate_synthetic_rows(rows)
            report = coverage_report(rows)
            if args.output: write_json(args.output, report)
        elif args.command == "inspect-dataset":
            rows = _synthetic_rows(args.input)
            if args.limit < 1: raise ValueError("--limit must be positive")
            report = [{"example_id": row["example_id"], "tier": row.get("generation", {}).get("complexity_tier"),
                       "text": row["text"], "grammar": TranslationResult.from_dict(row["target"]).grammar,
                       "validation": row.get("validation")} for row in sorted(rows, key=lambda item: item["example_id"])[:args.limit]]
        elif args.command == "annotate":
            from chess_app.nlp.annotation_cli import filter_annotations, load_annotations, run_session
            rows = load_annotations(args.input)
            reviewed = None if args.reviewed == "any" else args.reviewed == "yes"
            indices = filter_annotations(rows, status=args.status, reviewed=reviewed,
                         challenge_id=args.id, source=args.source, unsupported=args.unsupported,
                         has_translation=args.has_translation, requires_v1_1=args.requires_v1_1)
            session = args.session or args.input.with_name(args.input.stem + ".annotation-session.json")
            run_session(args.input, args.reviewer, indices, session_path=session,
                        backup_dir=args.backup_dir, editor=args.editor)
            return 0
        elif args.command == "audit":
            report = audit_sources(args.sources)
            if args.output:
                write_json(args.output, report)
        elif args.command == "queue":
            rows = make_queue(args.sources)
            write_json(args.output, rows)
            report = {"pending_labels": len(rows), "output": str(args.output)}
        elif args.command == "label":
            rows = approve_label(args.queue, args.id, args.result, args.reviewer, args.group,
                                 args.fixtures, args.previous, args.sources)
            write_json(args.output, rows)
            report = {"annotations": len(rows), "output": str(args.output)}
        elif args.command == "prepare":
            rows = read_json(args.annotations) if args.annotations else []
            if not isinstance(rows, list):
                raise ValueError("Annotations must be an array")
            if args.include_seeds:
                rows = rows + seed_examples()
            report = prepare_dataset(rows, args.output, args.seed, args.sources)
        elif args.command == "translate":
            if args.output and args.output.exists():
                raise ValueError("Translation output already exists")
            if args.show_raw and args.backend == "template":
                raise ValueError("--show-raw requires a model backend")
            translator = _translator(args)
            report = translator.inspect(args.text) if args.show_raw else translator.translate(args.text).to_dict()
            if args.output:
                write_json(args.output, report)
        elif args.command == "interactive":
            translator = _translator(args)
            print(f"Local checkpoint loaded ({args.backend}). Candidates require meaning review. Blank input exits.")
            while True:
                try:
                    text = input("Challenge: ")
                except (EOFError, KeyboardInterrupt):
                    print()
                    break
                if not text.strip():
                    break
                try:
                    candidate = translator.inspect(text) if args.show_raw else translator.translate(text).to_dict()
                except ValueError as error:
                    candidate = {"error": str(error)}
                print(json.dumps(candidate, indent=2, ensure_ascii=False))
            return 0
        elif args.command == "evaluate":
            if args.seeds == bool(args.dataset):
                raise ValueError("Choose exactly one of --seeds or --dataset")
            if args.output and args.output.exists():
                raise ValueError("Evaluation output already exists")
            dataset_protocol = None
            if args.seeds:
                rows = seed_examples()
            else:
                dataset_protocol = read_json(args.dataset / "manifest.json").get("protocol")
                loader = load_wording_prepared if dataset_protocol == "known_meaning_wording_v1" else load_prepared
                rows = loader(args.dataset)[1][args.split]
            evaluation = evaluate_examples(rows, _translator(args))
            evaluation["split"] = "developer_seeds" if args.seeds else args.split
            evaluation["backend"] = args.backend
            evaluation["dataset"] = str(args.dataset) if args.dataset else None
            evaluation["dataset_protocol"] = dataset_protocol
            if args.backend == "openai":
                from chess_app.nlp.api import PROMPT_VERSION
                evaluation["api_model"] = args.api_model
                evaluation["prompt_version"] = PROMPT_VERSION
            if args.output:
                write_json(args.output, evaluation)
            report = {"metrics": evaluation["metrics"], "limitations": evaluation["limitations"]}
        elif args.command == "train":
            from chess_app.nlp.training import train as train_model
            options = vars(args).copy()
            options.pop("command")
            options["model_name"] = options.pop("model")
            report = train_model(**options)
        else:
            result = TranslationResult.from_dict(read_json(args.result))
            report = export_rules(result, args.text, args.reviewer, args.output)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
