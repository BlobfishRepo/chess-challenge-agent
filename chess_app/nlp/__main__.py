"""Model translation, training, evaluation, and grammar-first synthesis."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from chess_app.nlp.benchmark import seed_examples
from chess_app.nlp.contracts import TranslationResult
from chess_app.nlp.dataset import load_prepared, load_wording_prepared
from chess_app.nlp.evaluation import evaluate_examples
from chess_app.nlp.io import read_json, write_json
from chess_app.nlp.templates import TemplateTranslator


def _translator(args):
    beam_width = getattr(args, "beam_width", 1)
    candidate_count = getattr(args, "candidate_count", 1)
    if args.backend != "seq2seq" and (beam_width != 1 or candidate_count != 1):
        raise ValueError("Beam options require the seq2seq backend")
    if args.backend == "template":
        return TemplateTranslator()
    if args.backend == "openai":
        from chess_app.nlp.api import OpenAITranslator
        return OpenAITranslator(args.api_model, timeout=args.api_timeout)
    if args.checkpoint is None:
        raise ValueError("The model backend requires --checkpoint")
    if args.backend == "causal":
        from chess_app.nlp.causal import CausalTranslator
        return CausalTranslator(args.checkpoint, args.device, args.torch_threads,
                                constrained=not args.unconstrained_decoding)
    if args.backend == "intent":
        from chess_app.nlp.intent import IntentTranslator
        return IntentTranslator(args.checkpoint, args.device, args.torch_threads)
    if args.backend == "known-rules":
        from chess_app.nlp.catalogue import KnownRuleTranslator
        return KnownRuleTranslator(args.checkpoint, args.device, args.torch_threads)
    from chess_app.nlp.model import Seq2SeqTranslator
    return Seq2SeqTranslator(args.checkpoint, args.device, args.torch_threads,
                             constrained_decoding=not getattr(args, "unconstrained_decoding", False),
                             beam_width=beam_width, candidate_count=candidate_count)


def _add_beam_options(parser):
    parser.add_argument("--beam-width", type=int, default=1)
    parser.add_argument("--candidate-count", type=int, default=1,
                        help="Ranked hypotheses to retain, up to the beam width")


def _add_backend(parser):
    parser.add_argument("--backend", choices=("template", "seq2seq", "causal", "known-rules", "intent", "openai"), default="template")
    parser.add_argument("--api-model", default="", help="Available OpenAI model ID supporting Structured Outputs")
    parser.add_argument("--api-timeout", type=float, default=60, help="Timeout in seconds for each API request")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--unconstrained-decoding", action="store_true",
                        help="Disable Grammar v1.1 token constraints and use baseline model generation")
    _add_beam_options(parser)


def _synthetic_rows(path: Path) -> list[dict]:
    if path.is_dir():
        examples = path / "examples.json"
        if examples.is_file(): return read_json(examples)
        rows = []
        for name in ("train", "validation", "test"):
            rows.extend(read_json(path / f"{name}.json"))
        return rows
    return read_json(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    translate = commands.add_parser("translate", help="Translate one challenge with a selected backend")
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
    interactive.add_argument("--unconstrained-decoding", action="store_true",
                             help="Disable Grammar v1.1 token constraints and use baseline model generation")
    _add_beam_options(interactive)
    evaluate = commands.add_parser("evaluate", help="Report status, syntax, and behavior metrics")
    evaluate.add_argument("--dataset", type=Path, help="A prepared dataset directory")
    evaluate.add_argument("--dataset-id", help="A published release ID or the evaluation-only core-nlp projection")
    evaluate.add_argument("--registry-root", type=Path, default=Path("data/registry"))
    evaluate.add_argument("--split", choices=("train", "validation", "test"), default="validation")
    evaluate.add_argument("--seeds", action="store_true", help="Run developer wiring references without a dataset")
    evaluate.add_argument("--output", type=Path)
    _add_backend(evaluate)
    evaluate_collection_cmd = commands.add_parser("evaluate-collection", help="Evaluate a checkpoint against an immutable Baseline/Target collection")
    evaluate_collection_cmd.add_argument("--registry", type=Path, default=Path("data/registry"))
    evaluate_collection_cmd.add_argument("--collection", required=True)
    evaluate_collection_cmd.add_argument("--checkpoint", type=Path, required=True)
    evaluate_collection_cmd.add_argument("--device", default="cpu")
    evaluate_collection_cmd.add_argument("--unconstrained-decoding", action="store_true")
    evaluate_collection_cmd.add_argument("--output", type=Path)
    train = commands.add_parser("train", help="Fine-tune a local seq2seq model with optional ML dependencies")
    train.add_argument("--dataset", type=Path, action="append",
                       help="Prepared training dataset; repeat to compose an unweighted union")
    train.add_argument("--validation-dataset", type=Path, action="append", dest="validation_datasets",
                       help="Separate checkpoint-selection source; repeat to compose validation")
    train.add_argument("--dataset-id", action="append", dest="dataset_ids",
                       help="Published training release ID; repeat to compose directly from the registry")
    train.add_argument("--validation-dataset-id", action="append", dest="validation_dataset_ids",
                       help="Published release used only for checkpoint selection")
    train.add_argument("--registry-root", type=Path, default=Path("data/registry"))
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--model", default="google/flan-t5-small")
    train.add_argument("--architecture", choices=("seq2seq", "causal"), default="seq2seq")
    train.add_argument("--revision", default="main")
    train.add_argument("--epochs", type=int, default=10)
    train.add_argument("--save-evaluation-checkpoints", action="store_true")
    train.add_argument("--target-representation", choices=("grammar", "conservative-ir"), default="grammar")
    train.add_argument("--batch-size", type=int, default=4)
    train.add_argument("--gradient-accumulation-steps", type=int, default=1)
    train.add_argument("--learning-rate", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=0)
    train.add_argument("--device", default="cpu")
    train.add_argument("--torch-threads", type=int, default=1)
    train.add_argument("--tokenizer-mode", choices=("native", "grammar"), default="native")
    train.add_argument("--eval-every-epochs", type=int, default=1)
    train.add_argument("--progress-every", type=int, default=25,
                       help="Log every N training batches and validation starts; 0 hides extra progress")
    train.add_argument("--max-input-tokens", type=int, default=256)
    train.add_argument("--max-output-tokens", type=int, default=384)
    train.add_argument("--allow-seed-data", action="store_true")
    train.add_argument("--allow-agent-labels", action="store_true", help="Explicitly use AI-authored labels without claiming human approval")
    train.add_argument("--local-files-only", action="store_true")
    train.add_argument("--protect-holdout", dest="protected_holdouts", action="append", metavar="DATASET_ID[:SPLIT]")
    train.add_argument("--selection-policy", choices=("legacy", "canonical", "macro-canonical"), default="legacy")
    train.add_argument("--selection-dataset", help="Validation dataset ID or prepared dataset path")
    train.add_argument("--unconstrained-validation", action="store_true", help="Replay historical greedy validation without grammar constraints")
    train.add_argument("--warmup-ratio", type=float, default=0.03)
    train.add_argument("--lora-rank", type=int, default=16)
    train.add_argument("--lora-alpha", type=int, default=32)
    train.add_argument("--lora-dropout", type=float, default=0.05)
    train.add_argument("--gradient-checkpointing", action="store_true")
    train.add_argument("--smoke-generation-per-dataset", type=int,
                       help="In one-epoch causal smoke runs, limit generated validation predictions per population")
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
    data_report = commands.add_parser("dataset-report", help="Report coverage for generated examples")
    data_report.add_argument("--input", type=Path, required=True)
    data_report.add_argument("--output", type=Path)
    inspect_data = commands.add_parser("inspect-dataset", help="Print a deterministic sample of generated examples")
    inspect_data.add_argument("--input", type=Path, required=True)
    inspect_data.add_argument("--limit", type=int, default=5)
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
        elif args.command == "translate":
            if args.output and args.output.exists():
                raise ValueError("Translation output already exists")
            if args.show_raw and args.backend == "template":
                raise ValueError("--show-raw requires a model backend")
            translator = _translator(args)
            report = translator.inspect(args.text) if args.show_raw or args.candidate_count > 1 else translator.translate(args.text).to_dict()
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
                    candidate = translator.inspect(text) if args.show_raw or args.candidate_count > 1 else translator.translate(text).to_dict()
                except ValueError as error:
                    candidate = {"error": str(error)}
                print(json.dumps(candidate, indent=2, ensure_ascii=False))
            return 0
        elif args.command == "evaluate-collection":
            if args.output and args.output.exists(): raise ValueError("Evaluation output already exists")
            from chess_app.nlp.collection_evaluation import evaluate_collection
            evaluation = evaluate_collection(args.registry, args.collection, args.checkpoint,
                                             device=args.device, constrained=not args.unconstrained_decoding)
            if args.output: write_json(args.output, evaluation)
            report = {"collection": evaluation["collection"], "decoder_mode": evaluation["decoder_mode"],
                      "metrics": evaluation["metrics"], "output": str(args.output) if args.output else None}
        elif args.command == "evaluate":
            if sum(map(bool, (args.seeds, args.dataset, args.dataset_id))) != 1:
                raise ValueError("Choose exactly one of --seeds, --dataset, or --dataset-id")
            if args.output and args.output.exists():
                raise ValueError("Evaluation output already exists")
            dataset_protocol = None
            if args.seeds:
                rows = seed_examples()
            elif args.dataset_id:
                from chess_app.nlp.composition import resolve_nlp_dataset
                from chess_app.registry.storage import load_registry
                manifest, splits = resolve_nlp_dataset(load_registry(args.registry_root), args.dataset_id)
                rows = splits[args.split]
                if not rows:
                    raise ValueError(f"{args.dataset_id} has no {args.split} examples")
            else:
                dataset_protocol = read_json(args.dataset / "manifest.json").get("protocol")
                loader = load_wording_prepared if dataset_protocol == "known_meaning_wording_v1" else load_prepared
                rows = loader(args.dataset)[1][args.split]
            translator = _translator(args)
            if args.beam_width > 1:
                from chess_app.nlp.beam_evaluation import evaluate_ranked
                evaluation = evaluate_ranked(translator, rows, width=args.beam_width, count=args.candidate_count)
            else:
                evaluation = evaluate_examples(rows, translator)
            evaluation["split"] = "developer_seeds" if args.seeds else args.split
            evaluation["backend"] = args.backend
            evaluation["dataset"] = str(args.dataset) if args.dataset else None
            if args.dataset_id:
                evaluation["dataset_id"] = args.dataset_id
                evaluation["dataset_manifest_hash"] = manifest["registry_manifest_hash"]
                if "projection" in manifest:
                    evaluation["dataset_projection"] = manifest["projection"]
            evaluation["dataset_protocol"] = dataset_protocol
            if args.backend == "openai":
                from chess_app.nlp.api import PROMPT_VERSION
                evaluation["api_model"] = args.api_model
                evaluation["prompt_version"] = PROMPT_VERSION
            if args.output:
                write_json(args.output, evaluation)
            report = {"metrics": evaluation["metrics"], "limitations": evaluation["limitations"]}
        elif args.command == "train":
            options = vars(args).copy()
            options.pop("command")
            options["model_name"] = options.pop("model")
            architecture = options.pop("architecture")
            if architecture == "causal":
                from chess_app.nlp.causal import train_causal as train_model
            else:
                from chess_app.nlp.training import train as train_model
                for name in ("gradient_accumulation_steps", "warmup_ratio", "lora_rank", "lora_alpha",
                             "lora_dropout", "gradient_checkpointing", "smoke_generation_per_dataset"):
                    options.pop(name)
            report = train_model(**options)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
