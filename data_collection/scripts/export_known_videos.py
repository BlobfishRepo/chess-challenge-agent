#!/usr/bin/env python3
"""Generate a deterministic video-ID file for extension synchronization."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.source_import import export_known_video_ids  # noqa: E402
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Export known source video IDs for the extension.")
    parser.add_argument("--sources", type=Path, default=Path("data/sources.json"))
    parser.add_argument("--output", type=Path, default=Path("data_collection/known_videos.txt"))
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = export_known_video_ids(args.sources, args.output)
    except (DataFormatError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2
    print(f"{success('[OK]')} Exported {summary.exported} known video IDs to {summary.output_path}.")
    return 1 if summary.malformed else 0


if __name__ == "__main__":
    raise SystemExit(main())
