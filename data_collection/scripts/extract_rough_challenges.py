#!/usr/bin/env python3
"""Create rough challenge records from timestamped raw transcripts."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.transcript_pipeline.rough_challenges import (  # noqa: E402
    extract_rough_challenges,
)
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Mechanically concatenate raw transcript segments into rough challenge records."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_transcripts.json"),
        help="Phase 2 raw transcript JSON (default: data/raw_transcripts.json)",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("data/sources.json"),
        help="Source status JSON (default: data/sources.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/challenges.json"),
        help="Challenge dataset (default: data/challenges.json)",
    )
    parser.add_argument(
        "--reprocess",
        action="store_true",
        help="Refresh roughText for existing source records without changing their IDs",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = extract_rough_challenges(
            args.input,
            args.sources,
            args.output,
            reprocess=args.reprocess,
        )
    except (DataFormatError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2

    print(
        f"{success('[OK]')} Summary: "
        f"created={summary.created}, updated={summary.updated}, skipped={summary.skipped}, "
        f"excluded={summary.excluded}, malformed={summary.malformed}"
    )
    return 1 if summary.malformed else 0


if __name__ == "__main__":
    raise SystemExit(main())
