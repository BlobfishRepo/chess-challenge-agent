"""Targeted editing and transcript regeneration for one challenge."""

from __future__ import annotations

import re
import textwrap
from pathlib import Path
from typing import Any, Callable

from .challenge_review import VALID_REVIEW_STATUSES
from .transcript_pipeline.backends import AudioWhisperBackend, YouTubeCaptionBackend
from .transcript_pipeline.pipeline import (
    DEFAULT_INITIAL_WINDOW_SECONDS,
    DEFAULT_WHISPER_SEGMENT_LIMIT,
    build_transcript_record,
    select_transcript_segments,
)
from .transcript_pipeline.rough_challenges import build_rough_text
from .transcript_pipeline.storage import (
    DataFormatError,
    atomic_write_json,
    load_source_document,
    load_transcript_document,
    normalize_source,
    read_json,
    upsert_transcript,
    video_id_from_url,
)
from ..terminal import error as error_text, heading, muted, success, warning

CHALLENGE_ID_PATTERN = re.compile(r"^CH\d{6,}$")


def load_challenge_context(challenge_path: Path, source_path: Path, transcript_path: Path,
                           challenge_id: str) -> tuple[list[Any], dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    if not CHALLENGE_ID_PATTERN.fullmatch(challenge_id):
        raise DataFormatError("challenge ID must look like CH000013")
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    challenge = next((item for item in challenges if isinstance(item, dict)
                      and item.get("challengeId") == challenge_id), None)
    if challenge is None:
        raise DataFormatError(f"challenge not found: {challenge_id}")
    video_id = challenge.get("sourceVideoId")
    if not isinstance(video_id, str):
        video_id = video_id_from_url(challenge.get("sourceUrl", ""))
    sources = load_source_document(source_path)
    source = None
    for raw_source in sources.records:
        normalized, problem = normalize_source(raw_source)
        if problem is None and normalized is not None and normalized["videoId"] == video_id:
            source = normalized
            break
    if source is None:
        raise DataFormatError(f"no source record found for {challenge_id}")
    transcripts = load_transcript_document(transcript_path)
    transcript = next((item for item in transcripts["transcripts"] if isinstance(item, dict)
                       and item.get("videoId") == video_id), None)
    return challenges, challenge, source, transcript


def update_challenge_fields(challenge_path: Path, challenge_id: str, **changes: Any) -> dict[str, Any]:
    """Update only explicitly supplied human-review fields."""
    allowed = {"challengeText", "reviewStatus", "isValidated"}
    if set(changes) - allowed:
        raise ValueError("only challengeText, reviewStatus, and isValidated may be edited")
    if "reviewStatus" in changes and changes["reviewStatus"] not in VALID_REVIEW_STATUSES:
        raise ValueError("reviewStatus must be pending, included, or excluded")
    if "challengeText" in changes and changes["challengeText"] is not None and not isinstance(changes["challengeText"], str):
        raise ValueError("challengeText must be text or null")
    if "isValidated" in changes and not isinstance(changes["isValidated"], bool):
        raise ValueError("isValidated must be true or false")
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    challenge = next((item for item in challenges if isinstance(item, dict)
                      and item.get("challengeId") == challenge_id), None)
    if challenge is None:
        raise DataFormatError(f"challenge not found: {challenge_id}")
    challenge.update(changes)
    atomic_write_json(challenge_path, challenges)
    return challenge


def regenerate_challenge_transcript(
    challenge_path: Path, source_path: Path, transcript_path: Path, challenge_id: str, *,
    method: str, first_segment_only: bool,
    whisper_backend: Any | None = None, caption_backend: Any | None = None,
) -> dict[str, Any]:
    """Force one acquisition and replace stored data only after it succeeds."""
    challenges, challenge, source, _old = load_challenge_context(
        challenge_path, source_path, transcript_path, challenge_id)
    seconds = DEFAULT_INITIAL_WINDOW_SECONDS if first_segment_only else 60.0
    if method == "whisper":
        backend = whisper_backend or AudioWhisperBackend()
        result = backend.transcribe(source, seconds)
    elif method == "captions":
        backend = caption_backend or YouTubeCaptionBackend()
        result = backend.fetch(source, seconds)
    else:
        raise ValueError("method must be whisper or captions")
    result = select_transcript_segments(
        result,
        first_segment_only=first_segment_only,
        segment_limit=DEFAULT_WHISPER_SEGMENT_LIMIT if method == "whisper" else 1,
    )
    rough_text, warnings = build_rough_text(result.segments)
    if rough_text is None:
        raise DataFormatError("regenerated transcript has no usable rough text: " + "; ".join(warnings))

    source_document = load_source_document(source_path)
    source_name = (source_document.document.get("source")
                   if isinstance(source_document.document, dict) else None)
    transcript = build_transcript_record(source, result, acquisition_seconds=seconds,
                                         source_name=source_name)
    transcripts = load_transcript_document(transcript_path)
    upsert_transcript(transcripts, transcript)
    atomic_write_json(transcript_path, transcripts)
    # A new transcript invalidates the previous extraction/review. Keep the
    # stable identity and source metadata, but require a fresh human edit.
    challenge["roughText"] = rough_text
    challenge["challengeText"] = None
    challenge["reviewStatus"] = "pending"
    challenge["isValidated"] = False
    atomic_write_json(challenge_path, challenges)
    return transcript


def regenerate_rough_text(challenge_path: Path, transcript_path: Path, challenge_id: str) -> str:
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    challenge = next((item for item in challenges if isinstance(item, dict)
                      and item.get("challengeId") == challenge_id), None)
    if challenge is None:
        raise DataFormatError(f"challenge not found: {challenge_id}")
    video_id = challenge.get("sourceVideoId") or video_id_from_url(challenge.get("sourceUrl", ""))
    transcripts = load_transcript_document(transcript_path)
    transcript = next((item for item in transcripts["transcripts"] if isinstance(item, dict)
                       and item.get("videoId") == video_id), None)
    if transcript is None:
        raise DataFormatError(f"no transcript found for {challenge_id}")
    rough_text, warnings = build_rough_text(transcript.get("segments"))
    if rough_text is None:
        raise DataFormatError("transcript has no usable rough text: " + "; ".join(warnings))
    challenge["roughText"] = rough_text
    atomic_write_json(challenge_path, challenges)
    return rough_text


def edit_challenge(challenge_path: Path, source_path: Path, transcript_path: Path, *,
                   input_func: Callable[[str], str] = input, report: Any = print) -> None:
    """Run the targeted editor. Every successful mutation is saved immediately."""
    challenge_id = input_func("Challenge ID (for example CH000013): ").strip().upper()
    try:
        _challenges, challenge, _source, transcript = load_challenge_context(
            challenge_path, source_path, transcript_path, challenge_id)
    except DataFormatError as error:
        report(error_text(f"[ERROR] {error}"))
        return
    while True:
        report("")
        report(heading(f"Challenge: {challenge_id}"))
        report(f"Status: {challenge.get('reviewStatus', 'pending')}")
        report(f"Validated: {str(bool(challenge.get('isValidated'))).lower()}")
        report(f"Source: {challenge.get('source') or '(unknown)'}")
        report(muted(f"URL: {challenge.get('sourceUrl') or '(unknown)'}"))
        report("\nRough text:\n" + textwrap.fill(str(challenge.get("roughText") or "(none)"), 88))
        report("\nChallenge text:\n" + textwrap.fill(str(challenge.get("challengeText") or "(none)"), 88))
        report("\n1. Edit challenge text\n2. Change review status\n3. Change validated status\n"
               "4. Regenerate transcript with Whisper\n5. Regenerate transcript with YouTube captions\n"
               "6. Regenerate rough text from current transcript\n7. Back")
        choice = input_func("Select an operation: ").strip()
        try:
            if choice == "1":
                value = input_func("Challenge text (blank clears it): ").strip() or None
                challenge = update_challenge_fields(challenge_path, challenge_id, challengeText=value)
            elif choice == "2":
                value = input_func("Review status (pending/included/excluded): ").strip().lower()
                challenge = update_challenge_fields(challenge_path, challenge_id, reviewStatus=value)
            elif choice == "3":
                value = input_func("Validated? (y/n): ").strip().lower()
                if value not in {"y", "yes", "n", "no"}:
                    raise ValueError("enter y or n")
                challenge = update_challenge_fields(challenge_path, challenge_id,
                                                    isValidated=value in {"y", "yes"})
            elif choice in {"4", "5"}:
                context = input_func("Context (Enter/1=first segment, 2=first 60 seconds): ").strip()
                if context not in {"", "1", "2"}:
                    raise ValueError("enter 1 or 2")
                regenerate_challenge_transcript(
                    challenge_path, source_path, transcript_path, challenge_id,
                    method="whisper" if choice == "4" else "captions",
                    first_segment_only=context != "2")
                _items, challenge, _source, transcript = load_challenge_context(
                    challenge_path, source_path, transcript_path, challenge_id)
            elif choice == "6":
                regenerate_rough_text(challenge_path, transcript_path, challenge_id)
                _items, challenge, _source, transcript = load_challenge_context(
                    challenge_path, source_path, transcript_path, challenge_id)
            elif choice == "7":
                return
            else:
                report(warning("Please enter a number from 1 to 7."))
                continue
            report(f"{success('[OK]')} Saved {challenge_id}.")
        except (DataFormatError, ValueError, OSError, RuntimeError) as error:
            report(error_text(f"[ERROR] {error}"))
