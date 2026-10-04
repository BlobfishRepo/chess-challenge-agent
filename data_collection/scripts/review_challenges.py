#!/usr/bin/env python3
"""Interactively clean and classify pending challenge records."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.challenge_review import review_pending_challenges  # noqa: E402
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Review and clean pending challenge records.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/challenges.json"),
        help="Challenge dataset (default: data/challenges.json)",
    )
    parser.add_argument(
        "--sources",
        type=Path,
        default=Path("data/sources.json"),
        help="Source dataset updated when a challenge is removed (default: data/sources.json)",
    )
    parser.add_argument("--width", type=int, default=88, help="Rough-text wrap width (default: 88)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        summary = review_pending_challenges(
            args.input, source_path=args.sources, width=max(args.width, 20)
        )
    except (DataFormatError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2
    print(
        f"{success('[OK]')} Summary: "
        f"included={summary.included}, excluded={summary.excluded}, "
        f"pending={summary.pending}, removed={summary.removed}, malformed={summary.malformed}"
    )
    return 1 if summary.malformed else 0


if __name__ == "__main__":
    raise SystemExit(main())
