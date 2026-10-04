#!/usr/bin/env python3
"""Import text files containing YouTube URLs into data/sources.json."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.source_import import export_known_video_ids, import_source_files  # noqa: E402
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Import collected YouTube URLs from .txt files.")
    parser.add_argument(
        "--inbox",
        type=Path,
        default=Path("data_collection/inbox"),
        help="Inbox directory (default: data_collection/inbox)",
    )
    parser.add_argument(
        "--known-output",
        type=Path,
        default=Path("data_collection/known_videos.txt"),
        help="Extension synchronization file (default: data_collection/known_videos.txt)",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("data/sources.json"),
        help="Source dataset (default: data/sources.json)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = import_source_files(args.inbox, args.sources)
        known_summary = export_known_video_ids(args.sources, args.known_output)
    except (DataFormatError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2
    print(
        f"{success('[OK]')} Summary: "
        f"files={summary.files_discovered}, imported={summary.files_imported}, "
        f"discovered={summary.sources_discovered}, added={summary.added}, "
        f"duplicates={summary.duplicates}, failed_files={summary.failed_files}"
    )
    print(f"{success('[OK]')} Exported {known_summary.exported} known video IDs to {known_summary.output_path}.")
    return 1 if summary.failed_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
