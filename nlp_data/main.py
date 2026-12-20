#!/usr/bin/env python3
"""Minimal registry-based NLP data pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path: sys.path.insert(0, str(REPOSITORY_ROOT))

from chess_app.nlp.io import read_json, write_json  # noqa: E402
from chess_app.nlp.deterministic import (FAMILIES, SCOPES, generate, validate_batch,
                                        export_paraphrases, import_paraphrases as import_deterministic_paraphrases, registry_rows)  # noqa: E402
from chess_app.registry.approvals import approve_annotations  # noqa: E402
from chess_app.registry.bulk import import_annotations, import_paraphrases, load_batch  # noqa: E402
from chess_app.registry.datasets import create_dataset_release, register_dataset  # noqa: E402
from chess_app.registry.releases import write_dataset_reference  # noqa: E402
from chess_app.registry.review_export import build_annotation_review_export  # noqa: E402
from chess_app.registry.storage import RegistryPaths, load_registry  # noqa: E402
from chess_app.registry.synthetic import ingest_synthetic_rows, plan_human_seeded_rows  # noqa: E402
from chess_app.registry.validation import validate_registry  # noqa: E402
from nlp_data.interactive import run_interactive  # noqa: E402

REGISTRY_ROOT = REPOSITORY_ROOT / "data" / "registry"


def _path(value: Path) -> Path:
    return value if value.is_absolute() else REPOSITORY_ROOT / value


def _print(value: object) -> None:
    print(json.dumps(value, indent=2, ensure_ascii=False))


def _batch(command: str, path: Path, batch_id: str, apply: bool) -> tuple[dict, int]:
    snapshot = load_registry(REGISTRY_ROOT); rows = load_batch(_path(path))
    operation = import_annotations if command == "import-translations" else import_paraphrases
    _, report = operation(snapshot, rows, batch_id=batch_id)
    if apply and not report["invalid_count"]:
        _, report = operation(snapshot, rows, batch_id=batch_id, apply=True, registry_root=REGISTRY_ROOT)
    report["mode"] = "applied" if apply and not report["invalid_count"] else "dry_run"
    if apply and report["invalid_count"]: report["apply_error"] = "No rows applied; fix all invalid rows and retry."
    return report, 2 if report["invalid_count"] else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command")
    commands.add_parser("interactive", help="Open the interactive NLP registry menu")
    for name, help_text in (("import-translations", "Validate/import ChatGPT grammar translations"),
                            ("import-paraphrases", "Validate/import external paraphrases")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("path", type=Path); command.add_argument("--batch-id", required=True)
        command.add_argument("--apply", action="store_true", help="Write only when every row is valid")
    synthetic = commands.add_parser("ingest-synthetic", help="Validate/import existing grammar-first synthetic rows")
    synthetic.add_argument("path", type=Path); synthetic.add_argument("--run-id", required=True)
    synthetic.add_argument("--apply", action="store_true")
    seeded = commands.add_parser("seed-synthetic", help="Select safe existing-recipe output for translated annotations")
    seeded.add_argument("path", type=Path, help="Existing synthesizer examples.json")
    seeded.add_argument("--annotations", required=True, help="Comma-separated AN IDs")
    seeded.add_argument("--run-id", required=True); seeded.add_argument("--apply", action="store_true")
    release = commands.add_parser("create-release", help="Create a positive translated-only ID release")
    release.add_argument("--seed", type=int, default=2026); release.add_argument("--output", type=Path)
    release.add_argument("--split-strategy", choices=("grouped_by_root_challenge", "grouped_by_root_and_grammar"), default="grouped_by_root_challenge")
    release.add_argument("--apply", action="store_true", help="Register release and write manifest-only reference")
    commands.add_parser("validate", help="Validate registry integrity")
    export = commands.add_parser("export-review", help="Export active translations for human review")
    export.add_argument("--output", type=Path, required=True)
    template = commands.add_parser("export-approval-template", help="Create hash-bound approval rows for selected annotations")
    template.add_argument("--annotations", required=True, help="Comma-separated annotation IDs")
    template.add_argument("--output", type=Path, required=True)
    approve = commands.add_parser("approve-annotations", help="Validate/apply an explicit approval manifest")
    approve.add_argument("path", type=Path); approve.add_argument("--batch-id", required=True)
    approve.add_argument("--apply", action="store_true", help="Write only when every approval is valid")
    generate_cmd = commands.add_parser("generate-deterministic", help="Preview or save conservative deterministic proposals")
    generate_cmd.add_argument("--count", type=int, default=100); generate_cmd.add_argument("--seed", type=int, default=2026)
    generate_cmd.add_argument("--families", default=",".join(FAMILIES)); generate_cmd.add_argument("--scopes", default=",".join(SCOPES))
    generate_cmd.add_argument("--per-family", type=int, default=100); generate_cmd.add_argument("--per-source", type=int, default=10)
    generate_cmd.add_argument("--per-grammar", type=int, default=1); generate_cmd.add_argument("--variants", action="store_true")
    generate_cmd.add_argument("--compose", action="store_true"); generate_cmd.add_argument("--output", type=Path)
    generate_cmd.add_argument("--profile-plan", choices=("generic-core", "expanded"))
    generate_cmd.add_argument("--profile-config", type=Path, help="Expanded profile tier and quota configuration")
    generate_cmd.add_argument("--profile-inventory", type=Path)
    generate_cmd.add_argument("--profile-tokenizer", type=Path)
    generate_cmd.add_argument("--profile-run-id")
    generate_cmd.add_argument("--apply", action="store_true", help="Write the proposal batch to a new output file")
    for name in ("validate-deterministic", "summarize-deterministic"):
        command = commands.add_parser(name); command.add_argument("path", type=Path)
    paraphrase_export = commands.add_parser("export-deterministic-paraphrases")
    paraphrase_export.add_argument("path", type=Path); paraphrase_export.add_argument("--count", type=int, default=3)
    paraphrase_export.add_argument("--output", type=Path); paraphrase_export.add_argument("--apply", action="store_true")
    paraphrase_import = commands.add_parser("import-deterministic-paraphrases")
    paraphrase_import.add_argument("path", type=Path); paraphrase_import.add_argument("export", type=Path)
    paraphrase_import.add_argument("response", type=Path); paraphrase_import.add_argument("--output", type=Path)
    paraphrase_import.add_argument("--apply", action="store_true")
    stage = commands.add_parser("ingest-deterministic", help="Preview or import proposals for human review")
    stage.add_argument("path", type=Path); stage.add_argument("--run-id", required=True); stage.add_argument("--apply", action="store_true")
    merge = commands.add_parser("merge-deterministic", help="Combine source proposals and pending paraphrases")
    merge.add_argument("path", type=Path); merge.add_argument("paraphrases", type=Path)
    merge.add_argument("--output", type=Path); merge.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.command in {None, "interactive"}:
            return run_interactive(registry_root=REGISTRY_ROOT, repository_root=REPOSITORY_ROOT,
                                   batch_operation=_batch)
        if args.command in {"import-translations", "import-paraphrases"}:
            report, code = _batch(args.command, args.path, args.batch_id, args.apply); _print(report); return code
        snapshot = load_registry(REGISTRY_ROOT)
        if args.command == "merge-deterministic":
            source = read_json(_path(args.path)); additions = read_json(_path(args.paraphrases))
            validate_batch(source); validate_batch(additions)
            by_id = {row["example_id"]: row for row in source["examples"]}
            for row in additions["examples"]:
                parent = by_id.get(row.get("parent_example_id"))
                if (not parent or row.get("grammar") != parent["grammar"]
                        or row.get("source") != parent.get("source")):
                    raise ValueError("Paraphrase does not match a source proposal")
            merged = {"schema": "deterministic-batch-v1", "examples": source["examples"] + additions["examples"],
                      "report": {"source_examples": len(source["examples"]), "paraphrases": len(additions["examples"])}}
            validate_batch(merged)
            if args.apply:
                if args.output is None: raise ValueError("--output is required with --apply")
                output = _path(args.output)
                if output.exists(): raise ValueError(f"Output already exists: {output}")
                write_json(output, merged)
            _print(merged); return 0
        if args.command == "ingest-deterministic":
            rows = registry_rows(read_json(_path(args.path)))
            _, report = ingest_synthetic_rows(snapshot, rows, run_id=args.run_id, apply=args.apply,
                                              registry_root=REGISTRY_ROOT if args.apply else None)
            _print({"mode": "applied" if args.apply else "dry_run", **report}); return 0
        if args.command in {"generate-deterministic", "export-deterministic-paraphrases", "import-deterministic-paraphrases"}:
            if args.command == "generate-deterministic":
                if args.profile_plan:
                    from tokenizers import Tokenizer
                    from chess_app.nlp.deterministic import generate_generic_core
                    from chess_app.nlp.training import add_grammar_tokens

                    if not (args.profile_inventory and args.profile_tokenizer and args.profile_run_id):
                        raise ValueError("Profile generation requires an inventory, tokenizer and run ID")
                    if args.variants or args.compose:
                        raise ValueError("Named profiles specify their own variants and compositions")
                    tokenizer = str(_path(args.profile_tokenizer))
                    native = Tokenizer.from_file(tokenizer)
                    aware = Tokenizer.from_file(tokenizer)
                    add_grammar_tokens(aware)
                    inventory = read_json(_path(args.profile_inventory))
                    if args.profile_plan == "expanded":
                        from chess_app.nlp.expanded_profiles import generate_expanded
                        if args.profile_config is None:
                            raise ValueError("Expanded profiles require --profile-config")
                        result = generate_expanded(
                            snapshot, inventory, native, aware, seed=args.seed, run_id=args.profile_run_id,
                            config=read_json(_path(args.profile_config)))
                    else:
                        result, rejected = generate_generic_core(
                            snapshot, inventory, native, aware,
                            seed=args.seed, run_id=args.profile_run_id)
                        result["rejected"] = rejected
                else:
                    result = generate(snapshot, count=args.count, seed=args.seed, families=tuple(args.families.split(",")),
                                      scopes=tuple(args.scopes.split(",")), per_family=args.per_family, per_source=args.per_source,
                                      per_grammar=args.per_grammar, variants=args.variants, compose=args.compose)
            elif args.command == "export-deterministic-paraphrases":
                result = export_paraphrases(read_json(_path(args.path)), args.count)
            else:
                result = import_deterministic_paraphrases(read_json(_path(args.path)), read_json(_path(args.export)), read_json(_path(args.response)), snapshot=snapshot)
            if args.apply:
                if args.output is None: raise ValueError("--output is required with --apply")
                output = _path(args.output)
                if output.exists(): raise ValueError(f"Output already exists: {output}")
                write_json(output, result)
            _print(result); return 0
        if args.command in {"validate-deterministic", "summarize-deterministic"}:
            batch = read_json(_path(args.path)); report = validate_batch(batch)
            if args.command == "summarize-deterministic": report["coverage"] = batch.get("report", {})
            _print(report); return 0
        if args.command == "validate":
            report = validate_registry(snapshot, REPOSITORY_ROOT); _print(report); return 0 if report["valid"] else 2
        if args.command == "export-review":
            output = _path(args.output)
            if output.exists(): raise ValueError(f"Output already exists: {output}")
            artifact = build_annotation_review_export(snapshot); write_json(output, artifact)
            _print({"mode": "created", "output": str(output), **artifact["counts"]}); return 0
        if args.command == "export-approval-template":
            from chess_app.registry.review_export import build_approval_template
            output = _path(args.output)
            if output.exists(): raise ValueError(f"Output already exists: {output}")
            ids = [value.strip().upper() for value in args.annotations.split(",") if value.strip()]
            artifact = build_approval_template(snapshot, ids); write_json(output, artifact)
            _print({"mode": "created", "output": str(output), "count": artifact["count"]}); return 0
        if args.command == "approve-annotations":
            rows = load_batch(_path(args.path))
            _, report = approve_annotations(snapshot, rows, batch_id=args.batch_id)
            if args.apply and not report["invalid_count"]:
                _, report = approve_annotations(snapshot, rows, batch_id=args.batch_id, apply=True,
                                                  registry_root=REGISTRY_ROOT)
            report["mode"] = "applied" if args.apply and not report["invalid_count"] else "dry_run"
            if args.apply and report["invalid_count"]:
                report["apply_error"] = "No approvals applied; fix all invalid rows and retry."
            _print(report); return 2 if report["invalid_count"] else 0
        if args.command in {"ingest-synthetic", "seed-synthetic"}:
            rows = read_json(_path(args.path))
            support = None
            if args.command == "seed-synthetic":
                ids = [value.strip().upper() for value in args.annotations.split(",") if value.strip()]
                rows, support = plan_human_seeded_rows(snapshot, rows, ids)
            _, report = ingest_synthetic_rows(snapshot, rows, run_id=args.run_id)
            if args.apply and rows:
                _, report = ingest_synthetic_rows(snapshot, rows, run_id=args.run_id,
                                                  apply=True, registry_root=REGISTRY_ROOT)
            _print({"mode": "applied" if args.apply and rows else "dry_run", "support": support, **report})
            return 0
        release = create_dataset_release(snapshot, seed=args.seed, split_strategy=args.split_strategy,
                                         generation_config={"source": "central_registry", "positive_only": True})
        report = {"mode": "dry_run", "dataset_id": release["dataset_id"],
                  "examples": len(release["examples"]), "manifest_hash": release["manifest_hash"]}
        if args.apply:
            if args.output is None: raise ValueError("--output is required with --apply")
            if _path(args.output).exists(): raise ValueError(f"Output already exists: {_path(args.output)}")
            register_dataset(snapshot, release, RegistryPaths(REGISTRY_ROOT).datasets)
            manifest = write_dataset_reference(_path(args.output), REGISTRY_ROOT, release["dataset_id"], REPOSITORY_ROOT)
            report.update(mode="applied", output=str(_path(args.output)), splits=manifest["splits"])
        _print(report); return 0
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as error:
        print(f"[ERROR] {error}", file=sys.stderr); return 2


if __name__ == "__main__": raise SystemExit(main())
