"""Resumable source-to-raw-transcript processing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import random
import time

from .backends import LocalSpeechToTextBackend, TranscriptAcquisitionError, TranscriptResult, YouTubeBlockedError
from .storage import atomic_write_json, load_source_document, load_transcript_document, normalize_source, upsert_transcript
from .rough_challenges import build_rough_text
from ...terminal import error as error_text, muted, success, warning

DEFAULT_INITIAL_WINDOW_SECONDS = 20.0
DEFAULT_WHISPER_SEGMENT_LIMIT = 3


@dataclass
class ProcessingSummary:
    processed: int = 0
    skipped: int = 0
    excluded: int = 0
    failed: int = 0
    malformed: int = 0
    caption_requests: int = 0
    whisper_requests: int = 0
    request_limit_reached: bool = False
    blocked: bool = False
    http_403: bool = False

    def add(self, other: "ProcessingSummary") -> None:
        for field in ("processed", "skipped", "excluded", "failed", "malformed",
                      "caption_requests", "whisper_requests"):
            setattr(self, field, getattr(self, field) + getattr(other, field))
        self.request_limit_reached = other.request_limit_reached
        self.blocked = other.blocked
        self.http_403 = other.http_403


def process_source_cycles(*args: Any, cycles: int = -1,
                          blocked_retry_delay_seconds: float = 30.0,
                          cycle_sleep: Any = time.sleep, report: Any = print,
                          **kwargs: Any) -> ProcessingSummary:
    """Run acquisition passes, retrying one HTTP 403 after a short cooldown."""
    total = ProcessingSummary()
    completed_cycles = 0
    retried_http_403 = False
    while cycles == -1 or completed_cycles < cycles:
        summary = process_sources(*args, report=report, **kwargs)
        total.add(summary)
        if summary.blocked:
            if summary.http_403 and not retried_http_403:
                retried_http_403 = True
                report(warning(
                    f"[WARN] HTTP 403 received; waiting {blocked_retry_delay_seconds:g} seconds before one retry."
                ))
                cycle_sleep(blocked_retry_delay_seconds)
                continue
            break
        retried_http_403 = False
        completed_cycles += 1
        if cycles == -1 and summary.processed == 0:
            break
    return total


def select_transcript_segments(result: TranscriptResult, *, first_segment_only: bool,
                               segment_limit: int = 1) -> TranscriptResult:
    """Remove empty segments and optionally retain a limited meaningful prefix."""
    segments = [segment for segment in result.segments if isinstance(segment, dict)
                and isinstance(segment.get("text"), str) and segment["text"].strip()
                and build_rough_text([segment])[0] is not None]
    if first_segment_only:
        segments = segments[:segment_limit]
    if not segments:
        raise TranscriptAcquisitionError("transcript contained no meaningful segments", kind="transcript_empty")
    return TranscriptResult(result.method, segments, result.language, result.language_code, result.is_generated)


def build_transcript_record(source: dict[str, Any], result: TranscriptResult, *,
                            acquisition_seconds: float, source_name: str | None = None) -> dict[str, Any]:
    """Build the shared raw-transcript schema from a successful acquisition."""
    starts = [float(segment.get("startSeconds", 0.0)) for segment in result.segments]
    ends = [float(segment.get("startSeconds", 0.0)) + max(0.0, float(segment.get("durationSeconds", 0.0)))
            for segment in result.segments]
    transcript: dict[str, Any] = {
        "videoId": source["videoId"], "url": source["url"], "method": result.method,
        "timeRange": {"startSeconds": min(starts), "endSeconds": max(ends)},
        "acquisitionWindow": {"startSeconds": 0.0, "endSeconds": acquisition_seconds},
        "segments": result.segments, "acquiredAt": _now(),
    }
    if source_name:
        transcript["source"] = source_name
    if result.language is not None:
        transcript["language"] = result.language
    if result.language_code is not None:
        transcript["languageCode"] = result.language_code
    if result.is_generated is not None:
        transcript["isGenerated"] = result.is_generated
    return transcript


def acquire_transcript(source: dict[str, Any], *, caption_backend: Any,
                       whisper_backend: LocalSpeechToTextBackend | None,
                       limit_seconds: float, first_segment_only: bool,
                       allow_whisper: bool = True, allow_captions: bool = True,
                       report: Any = print) -> tuple[TranscriptResult, str]:
    """Acquire one transcript, preferring Whisper and falling back to captions."""
    whisper_error: TranscriptAcquisitionError | None = None
    if allow_whisper and whisper_backend is not None:
        try:
            result = whisper_backend.transcribe(source, limit_seconds)
            return select_transcript_segments(
                result,
                first_segment_only=first_segment_only,
                segment_limit=DEFAULT_WHISPER_SEGMENT_LIMIT,
            ), "whisper"
        except YouTubeBlockedError as error:
            error.backend = "whisper"
            raise
        except TranscriptAcquisitionError as error:
            whisper_error = error
            suffix = "; trying YouTube captions" if allow_captions else ""
            report(f"{warning('[WARN]')} {source['videoId']} — Whisper unavailable ({error.kind}){suffix}")
        except Exception as error:
            whisper_error = TranscriptAcquisitionError(
                " ".join(str(error).split())[:500] or type(error).__name__,
                kind="speech_to_text_error",
            )
            suffix = "; trying YouTube captions" if allow_captions else ""
            report(f"{warning('[WARN]')} {source['videoId']} — Whisper failed{suffix}")
    if allow_captions:
        try:
            result = caption_backend.fetch(source, limit_seconds)
        except YouTubeBlockedError as error:
            error.backend = "captions"
            raise
        return select_transcript_segments(result, first_segment_only=first_segment_only), "captions"
    if whisper_error is not None:
        raise whisper_error
    raise TranscriptAcquisitionError("no transcript backend is enabled", kind="configuration")


def process_sources(input_path: Path, output_path: Path, caption_backend: Any, *,
                    local_stt_backend: LocalSpeechToTextBackend | None = None,
                    limit_seconds: float = DEFAULT_INITIAL_WINDOW_SECONDS,
                    first_segment_only: bool = True, reprocess: bool = False,
                    min_delay_seconds: float = 5.0, max_delay_seconds: float = 10.0,
                    max_caption_requests: int | None = 25, sleep: Any = time.sleep,
                    allow_captions: bool = False,
                    random_uniform: Any = random.uniform, report: Any = print) -> ProcessingSummary:
    sources = load_source_document(input_path)
    transcripts = load_transcript_document(output_path)
    existing_ids = {item.get("videoId") for item in transcripts["transcripts"]
                    if isinstance(item, dict) and item.get("videoId")}
    summary = ProcessingSummary()
    made_network_request = False
    videos_attempted = 0
    whisper_blocked = False

    for index, raw_record in enumerate(sources.records):
        source, problem = normalize_source(raw_record)
        if problem:
            summary.malformed += 1
            report(f"{warning('[WARN]')} record {index}: malformed: {problem}")
            continue
        assert source is not None
        video_id = source["videoId"]
        if source["status"] == "excluded":
            summary.excluded += 1
            report(f"{warning('[SKIP]')} {video_id} — excluded")
            continue
        if not reprocess and video_id in existing_ids:
            source["status"] = "processed"
            source.pop("lastError", None)
            summary.skipped += 1
            report(f"{warning('[SKIP]')} {video_id} — already processed")
            atomic_write_json(input_path, sources.document)
            continue
        if max_caption_requests is not None and videos_attempted >= max_caption_requests:
            summary.request_limit_reached = True
            report(f"{warning('[WARN]')} Per-run video limit ({max_caption_requests}) reached; remaining sources were left pending.")
            break
        if made_network_request and max_delay_seconds > 0:
            delay = random_uniform(min_delay_seconds, max_delay_seconds)
            report(muted(f"Waiting {delay:.1f}s before the next video request."))
            sleep(delay)
        videos_attempted += 1
        made_network_request = True
        if not whisper_blocked and local_stt_backend is not None:
            summary.whisper_requests += 1
        try:
            try:
                result, used = acquire_transcript(
                    source, caption_backend=caption_backend, whisper_backend=local_stt_backend,
                    limit_seconds=limit_seconds, first_segment_only=first_segment_only,
                    allow_whisper=not whisper_blocked, allow_captions=allow_captions,
                    report=report)
            except YouTubeBlockedError as blocked_error:
                if "403" in str(blocked_error).lower():
                    raise blocked_error
                # Audio and caption endpoints can be blocked independently. Probe
                # captions once, then avoid audio for the remainder of this run.
                if (allow_captions and getattr(blocked_error, "backend", None) == "whisper"
                        and local_stt_backend is not None and not whisper_blocked):
                    whisper_blocked = True
                    report(f"{warning('[WARN]')} {video_id} — audio access appears blocked; trying captions once")
                    summary.caption_requests += 1
                    result = select_transcript_segments(caption_backend.fetch(source, limit_seconds),
                                                        first_segment_only=first_segment_only)
                    used = "captions"
                else:
                    raise blocked_error
            else:
                if used == "captions":
                    summary.caption_requests += 1
        except YouTubeBlockedError as error:
            _record_failure(source, error)
            summary.failed += 1
            summary.blocked = True
            summary.http_403 = "403" in str(error).lower()
            atomic_write_json(input_path, sources.document)
            report(f"{error_text('[ERROR]')} YouTube appears to have blocked this IP; stopping this run.")
            break
        except TranscriptAcquisitionError as error:
            _record_failure(source, error)
            summary.failed += 1
            report(f"{warning('[WARN]')} {video_id} — {error.kind}: {error}")
            atomic_write_json(input_path, sources.document)
            continue
        except Exception as error:
            wrapped = TranscriptAcquisitionError(" ".join(str(error).split())[:500] or type(error).__name__)
            _record_failure(source, wrapped)
            summary.failed += 1
            report(f"{warning('[WARN]')} {video_id} — transient: {wrapped}")
            atomic_write_json(input_path, sources.document)
            continue

        source_name = sources.document.get("source") if isinstance(sources.document, dict) else None
        transcript = build_transcript_record(source, result, acquisition_seconds=limit_seconds,
                                             source_name=source_name)
        upsert_transcript(transcripts, transcript)
        atomic_write_json(output_path, transcripts)
        existing_ids.add(video_id)
        source["status"] = "processed"
        source["processedAt"] = transcript["acquiredAt"]
        source.pop("lastError", None)
        atomic_write_json(input_path, sources.document)
        summary.processed += 1
        method_label = "Whisper" if result.method == "audio_whisper" else "YouTube captions"
        report(f"{success('[OK]')} {video_id} — {method_label}")
    return summary


def _record_failure(source: dict[str, Any], error: TranscriptAcquisitionError) -> None:
    source["status"] = "pending"
    source["lastError"] = {"kind": error.kind, "message": str(error), "at": _now()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
