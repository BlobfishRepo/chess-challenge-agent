#!/usr/bin/env python3
"""Export the canonical challenge dataset to a Google Sheets worksheet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.google_sheets_export import (  # noqa: E402
    SheetsExportError,
    export_challenges_to_sheets,
    load_export_config,
)
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replace a Google worksheet from data/challenges.json.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/challenges.json"),
        help="Canonical challenge dataset (default: data/challenges.json)",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Local config JSON (default: data_collection/google_sheets.local.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_export_config(args.config)
        summary = export_challenges_to_sheets(args.input, config)
    except (DataFormatError, SheetsExportError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2
    print(
        f"{success('[OK]')} Exported {summary.records_exported} challenge records to worksheet "
        f"{summary.worksheet_title!r}."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
