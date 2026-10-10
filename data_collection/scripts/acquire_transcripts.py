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

from data_collection.pipeline.transcript_pipeline.backends import (  # noqa: E402
    AudioWhisperBackend,
    TranscriptAcquisitionError,
    YouTubeCaptionBackend,
)
from data_collection.pipeline.transcript_pipeline.pipeline import process_source_cycles  # noqa: E402
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.settings import SettingsError, load_settings  # noqa: E402
from data_collection.terminal import error as error_text, success  # noqa: E402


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
        "--seconds", type=float, default=20.0,
        help="Opening acquisition window in seconds (default: 20)"
    )
    parser.add_argument(
        "--reprocess", action="store_true", help="Replace existing transcript records instead of skipping them"
    )
    parser.add_argument("--all-segments", action="store_true", help="Keep all segments in the acquisition window")
    parser.add_argument("--min-delay", type=float, default=5.0, help="Minimum delay between video requests (default: 5)")
    parser.add_argument("--max-delay", type=float, default=10.0, help="Maximum delay between video requests (default: 10)")
    parser.add_argument("--max-requests", type=int, default=None, help="Override the configured per-cycle video limit")
    parser.add_argument("--no-stt-fallback", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--captions-only", action="store_true", help="Explicitly use captions instead of Whisper")
    parser.add_argument("--whisper-model", default="base.en", help="faster-whisper model (default: base.en)")
    parser.add_argument("--whisper-device", default="cpu", help="Whisper device (default: cpu)")
    parser.add_argument("--whisper-compute-type", default="int8", help="Whisper compute type (default: int8)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.seconds <= 0:
        print(error_text("[ERROR] --seconds must be greater than zero", stream=sys.stderr), file=sys.stderr)
        return 2
    if args.min_delay < 0 or args.max_delay < args.min_delay or (args.max_requests is not None and args.max_requests <= 0):
        print(error_text("[ERROR] delays must be non-negative, max-delay >= min-delay, and max-requests > 0", stream=sys.stderr), file=sys.stderr)
        return 2

    try:
        settings = load_settings()
        backend = YouTubeCaptionBackend()
        stt_backend = None if args.no_stt_fallback or args.captions_only else AudioWhisperBackend(
            model_size=args.whisper_model,
            device=args.whisper_device,
            compute_type=args.whisper_compute_type,
        )
        summary = process_source_cycles(
            args.input,
            args.output,
            backend,
            local_stt_backend=stt_backend,
            limit_seconds=args.seconds,
            first_segment_only=not args.all_segments,
            reprocess=args.reprocess,
            min_delay_seconds=args.min_delay,
            max_delay_seconds=args.max_delay,
            max_caption_requests=args.max_requests or settings.maxVideosPerTranscriptRun,
            cycles=settings.transcriptAcquisitionCycles,
            allow_captions=args.captions_only or settings.youtubeCaptionFallback,
        )
    except (DataFormatError, SettingsError, TranscriptAcquisitionError, OSError) as error:
        print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)
        return 2

    print(
        f"{success('[OK]')} Summary: "
        f"processed={summary.processed}, skipped={summary.skipped}, "
        f"excluded={summary.excluded}, failed={summary.failed}, malformed={summary.malformed}"
        f", caption_requests={summary.caption_requests}, blocked={summary.blocked}"
    )
    return 1 if summary.failed or summary.malformed else 0


if __name__ == "__main__":
    raise SystemExit(main())
