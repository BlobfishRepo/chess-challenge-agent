#!/usr/bin/env python3
"""Acquire raw transcripts for pending YouTube source records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# Permit direct execution from the repository root without installing this code.
REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.transcript_pipeline.backends import (  # noqa: E402
    TranscriptAcquisitionError,
    YouTubeCaptionBackend,
)
from data_collection.transcript_pipeline.pipeline import process_sources  # noqa: E402
from data_collection.transcript_pipeline.storage import DataFormatError  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Acquire the opening transcript for pending YouTube source records."
    )
    parser.add_argument("--input", type=Path, required=True, help="Source JSON from the browser extension")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/raw_transcripts.json"),
        help="Raw transcript store (default: data/raw_transcripts.json)",
    )
    parser.add_argument(
        "--seconds", type=float, default=60.0, help="Opening time range to retain (default: 60)"
    )
    parser.add_argument(
        "--reprocess", action="store_true", help="Replace existing transcript records instead of skipping them"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seconds <= 0:
        print("error: --seconds must be greater than zero", file=sys.stderr)
        return 2

    try:
        backend = YouTubeCaptionBackend()
        summary = process_sources(
            args.input,
            args.output,
            backend,
            limit_seconds=args.seconds,
            reprocess=args.reprocess,
        )
    except (DataFormatError, TranscriptAcquisitionError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(
        "Summary: "
        f"processed={summary.processed}, skipped={summary.skipped}, "
        f"excluded={summary.excluded}, failed={summary.failed}, malformed={summary.malformed}"
    )
    return 1 if summary.failed or summary.malformed else 0


if __name__ == "__main__":
    raise SystemExit(main())
