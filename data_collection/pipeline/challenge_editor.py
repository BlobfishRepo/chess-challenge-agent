"""Targeted editing and transcript regeneration for one challenge."""

from __future__ import annotations

import os
import re
import shutil
import textwrap
import webbrowser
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
from ..terminal import error as error_text, heading, muted, primary, success, warning

CHALLENGE_ID_PATTERN = re.compile(r"^CH\d{6,}$")


def open_source_video(source_url: str, *, report: Any = print,
                      browser_module: Any = webbrowser) -> bool:
    """Print a source URL and open it in Chrome, falling back to the default browser."""
    report(f"Source URL: {source_url}")
    for browser_name in ("google-chrome", "chrome"):
        try:
            chrome = browser_module.get(browser_name)
            if chrome.open(source_url, new=2):
                return True
        except (browser_module.Error, OSError):
            continue
    chrome_executable = _find_chrome_executable()
    if chrome_executable is not None:
        try:
            if browser_module.BackgroundBrowser(str(chrome_executable)).open(source_url, new=2):
                return True
        except (browser_module.Error, OSError):
            pass
    try:
        opened = bool(browser_module.open(source_url, new=2))
    except (browser_module.Error, OSError):
        opened = False
    if not opened:
        report(warning("Browser launch failed; copy the source URL shown above."))
    return opened


def _find_chrome_executable() -> Path | None:
    for executable_name in ("google-chrome", "google-chrome-stable", "chrome", "chrome.exe"):
        executable = shutil.which(executable_name)
        if executable:
            return Path(executable)
    for environment_name in ("LOCALAPPDATA", "PROGRAMFILES", "PROGRAMFILES(X86)"):
        root = os.environ.get(environment_name)
        if root:
            candidate = Path(root) / "Google" / "Chrome" / "Application" / "chrome.exe"
            if candidate.is_file():
                return candidate
    return None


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
    allowed = {"challengeText", "reviewStatus", "isValidated", "needsOversight", "aiCleanupProposal"}
    if set(changes) - allowed:
        raise ValueError("only supported challenge review fields may be edited")
    if "reviewStatus" in changes and changes["reviewStatus"] not in VALID_REVIEW_STATUSES:
        raise ValueError("reviewStatus must be pending, included, or excluded")
    if "challengeText" in changes and changes["challengeText"] is not None and not isinstance(changes["challengeText"], str):
        raise ValueError("challengeText must be text or null")
    if "isValidated" in changes and not isinstance(changes["isValidated"], bool):
        raise ValueError("isValidated must be true or false")
    if "needsOversight" in changes and not isinstance(changes["needsOversight"], bool):
        raise ValueError("needsOversight must be true or false")
    if "aiCleanupProposal" in changes and changes["aiCleanupProposal"] is not None:
        raise ValueError("aiCleanupProposal may only be cleared by the review workflow")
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
    # Transcript repair must not overwrite human review decisions.
    challenge["roughText"] = rough_text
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
        report(f"Needs oversight: {str(bool(challenge.get('needsOversight', False))).lower()}")
        report(f"Source: {challenge.get('source') or '(unknown)'}")
        report(muted(f"URL: {challenge.get('sourceUrl') or '(unknown)'}"))
        report("\nRough text:\n" + textwrap.fill(str(challenge.get("roughText") or "(none)"), 88))
        report("\nChallenge text:\n" + textwrap.fill(str(challenge.get("challengeText") or "(none)"), 88))
        report("\n1. Edit challenge text\n2. Change review status\n"
               "3. Change needs-oversight status\n4. Back")
        choice = input_func("Select an operation: ").strip()
        try:
            if choice == "1":
                value = input_func("Challenge text (blank clears it): ").strip() or None
                challenge = update_challenge_fields(challenge_path, challenge_id, challengeText=value)
            elif choice == "2":
                value = input_func("Review status (pending/included/excluded): ").strip().lower()
                challenge = update_challenge_fields(challenge_path, challenge_id, reviewStatus=value)
            elif choice == "3":
                value = input_func("Needs oversight? (y/n): ").strip().lower()
                if value not in {"y", "yes", "n", "no"}:
                    raise ValueError("enter y or n")
                challenge = update_challenge_fields(challenge_path, challenge_id,
                                                    needsOversight=value in {"y", "yes"})
            elif choice == "4":
                return
            else:
                report(warning("Please enter a number from 1 to 4."))
                continue
            report(f"{success('[OK]')} Saved {challenge_id}.")
        except (DataFormatError, ValueError, OSError, RuntimeError) as error:
            report(error_text(f"[ERROR] {error}"))


def review_oversight_challenges(
    challenge_path: Path, source_path: Path, transcript_path: Path, *,
    input_func: Callable[[str], str] = input, report: Any = print,
    whisper_backend: Any | None = None, caption_backend: Any | None = None,
) -> int:
    """Review every flagged challenge, including already validated records."""
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    flagged = [item for item in challenges if isinstance(item, dict) and (
        item.get("needsOversight") is True
        or (isinstance(item.get("aiCleanupProposal"), dict)
            and item["aiCleanupProposal"].get("decision") == "oversight"))]
    if not flagged:
        report(f"{success('[OK]')} No challenges need oversight.")
        return 0
    completed = 0
    for position, challenge in enumerate(flagged, start=1):
        challenge_id = challenge.get("challengeId")
        if not isinstance(challenge_id, str):
            report(f"{warning('[WARN]')} Flagged record {position} has no challenge ID; skipped.")
            continue
        while True:
            report("")
            report(heading(f"Oversight [{position}/{len(flagged)}] {challenge_id}"))
            report(f"Source URL: {challenge.get('sourceUrl') or '(unknown)'}")
            report(f"Review status: {challenge.get('reviewStatus', 'pending')}")
            report("\nCurrent transcript / rough text:\n" + textwrap.fill(
                str(challenge.get("roughText") or "(none)"), 88))
            report("\nCleaned challenge text:\n" + textwrap.fill(
                str(challenge.get("challengeText") or "(none)"), 88))
            proposal = challenge.get("aiCleanupProposal")
            if isinstance(proposal, dict) and proposal.get("decision") == "oversight":
                report("\nImported proposed cleaned challenge text:\n" + textwrap.fill(
                    str(proposal.get("proposedText") or "(blank)"), 88))
                report("Imported oversight reason: " + str(proposal.get("reason") or "(none)"))
            report("\n" + primary("1. Regenerate first 60 seconds with Whisper") +
                   "\n" + primary("2. Edit challenge text and review status") +
                   "\n3. Regenerate first 60 seconds with YouTube captions\n" +
                   "4. Open source video in browser\n" +
                   primary("5. Mark oversight resolved and continue (Enter)") +
                   "\n6. Keep flagged and continue\n7. Quit")
            choice = input_func("Select an operation: ").strip()
            if choice == "":
                choice = "5"
            try:
                if choice in {"1", "3"}:
                    regenerate_challenge_transcript(
                        challenge_path, source_path, transcript_path, challenge_id,
                        method="whisper" if choice == "1" else "captions",
                        first_segment_only=False,
                        whisper_backend=whisper_backend, caption_backend=caption_backend)
                    _items, challenge, _source, _transcript = load_challenge_context(
                        challenge_path, source_path, transcript_path, challenge_id)
                    report(f"{success('[OK]')} Transcript and rough text updated; human review fields preserved.")
                elif choice == "2":
                    cleaned_text = input_func("Cleaned challenge text: ").strip()
                    status = _prompt_oversight_review_status(input_func, report)
                    if status is None:
                        continue
                    if status == "included" and not cleaned_text:
                        report(warning("Included challenges require non-blank cleaned text; no changes were saved."))
                        continue
                    changes = {
                        "challengeText": cleaned_text or None,
                        "reviewStatus": status,
                        "isValidated": status == "included" or (status == "excluded" and bool(cleaned_text)),
                    }
                    if isinstance(challenge.get("aiCleanupProposal"), dict):
                        changes["aiCleanupProposal"] = None
                    challenge = update_challenge_fields(challenge_path, challenge_id, **changes)
                elif choice == "4":
                    source_url = challenge.get("sourceUrl")
                    if not isinstance(source_url, str) or not source_url.strip():
                        report(warning("This challenge has no source URL to open."))
                    else:
                        open_source_video(source_url, report=report)
                elif choice == "5":
                    changes = {"needsOversight": False}
                    proposal = challenge.get("aiCleanupProposal")
                    if isinstance(proposal, dict) and proposal.get("decision") == "oversight":
                        # Resolving an imported oversight proposal keeps its text
                        # as an unvalidated draft and consumes the proposal.
                        if not challenge.get("challengeText"):
                            changes["challengeText"] = str(proposal.get("proposedText") or "").strip() or None
                        changes["aiCleanupProposal"] = None
                    update_challenge_fields(challenge_path, challenge_id, **changes)
                    completed += 1
                    break
                elif choice == "6":
                    completed += 1
                    break
                elif choice == "7":
                    report("Oversight review stopped. Previously completed changes are saved.")
                    return completed
                else:
                    report(warning("Choose an available operation from the menu."))
            except (DataFormatError, ValueError, OSError, RuntimeError) as error:
                report(error_text(f"[ERROR] {error}"))
    return completed


def _prompt_oversight_review_status(input_func: Callable[[str], str], report: Any) -> str | None:
    choices = {"1": "included", "2": "excluded", "3": "pending"}
    while True:
        try:
            value = input_func(
                "Review status (Enter/1=included, 2=excluded, 3=pending, q=cancel): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if value in {"q", ":quit"}:
            return None
        if value == "":
            return "included"
        if value in choices:
            return choices[value]
        report(warning("Press Enter for included, or enter 1, 2, 3, or q."))
