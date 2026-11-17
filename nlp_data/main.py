#!/usr/bin/env python3
"""Minimal registry-based NLP data pipeline."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path: sys.path.insert(0, str(REPOSITORY_ROOT))

from chess_app.nlp.io import read_json  # noqa: E402
from chess_app.registry.bulk import import_annotations, import_paraphrases, load_batch  # noqa: E402
from chess_app.registry.datasets import create_dataset_release, register_dataset  # noqa: E402
from chess_app.registry.releases import write_dataset_reference  # noqa: E402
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
    release.add_argument("--apply", action="store_true", help="Register release and write manifest-only reference")
    commands.add_parser("validate", help="Validate registry integrity")
    args = parser.parse_args(argv)
    try:
        if args.command in {None, "interactive"}:
            return run_interactive(registry_root=REGISTRY_ROOT, repository_root=REPOSITORY_ROOT,
                                   batch_operation=_batch)
        if args.command in {"import-translations", "import-paraphrases"}:
            report, code = _batch(args.command, args.path, args.batch_id, args.apply); _print(report); return code
        snapshot = load_registry(REGISTRY_ROOT)
        if args.command == "validate":
            report = validate_registry(snapshot, REPOSITORY_ROOT); _print(report); return 0 if report["valid"] else 2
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
        release = create_dataset_release(snapshot, seed=args.seed,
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
