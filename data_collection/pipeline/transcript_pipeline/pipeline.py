"""Resumable source-to-raw-transcript processing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
import random
import time

from .backends import (
    CaptionsUnavailableError,
    LocalSpeechToTextBackend,
    TranscriptAcquisitionError,
    YouTubeBlockedError,
)
from .storage import (
    atomic_write_json,
    load_source_document,
    load_transcript_document,
    normalize_source,
    upsert_transcript,
)
from ...terminal import error as error_text, muted, success, warning


@dataclass
class ProcessingSummary:
    processed: int = 0
    skipped: int = 0
    excluded: int = 0
    failed: int = 0
    malformed: int = 0
    caption_requests: int = 0
    request_limit_reached: bool = False
    blocked: bool = False


def process_sources(
    input_path: Path,
    output_path: Path,
    caption_backend: Any,
    *,
    local_stt_backend: LocalSpeechToTextBackend | None = None,
    limit_seconds: float = 60.0,
    reprocess: bool = False,
    min_delay_seconds: float = 5.0,
    max_delay_seconds: float = 10.0,
    max_caption_requests: int | None = 25,
    sleep: Any = time.sleep,
    random_uniform: Any = random.uniform,
    report: Any = print,
) -> ProcessingSummary:
    sources = load_source_document(input_path)
    transcripts = load_transcript_document(output_path)
    existing_ids = {
        item.get("videoId")
        for item in transcripts["transcripts"]
        if isinstance(item, dict) and item.get("videoId")
    }
    summary = ProcessingSummary()
    made_network_request = False
    videos_attempted = 0
    captions_blocked = False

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
            report(
                f"{warning('[WARN]')} Caption request limit ({max_caption_requests}) reached; "
                "remaining sources were left pending."
            )
            break

        if made_network_request and max_delay_seconds > 0:
            delay = random_uniform(min_delay_seconds, max_delay_seconds)
            report(muted(f"Waiting {delay:.1f}s before the next caption request."))
            sleep(delay)

        videos_attempted += 1
        made_network_request = True
        probing_audio_after_block = False
        try:
            if captions_blocked:
                if local_stt_backend is None:
                    raise YouTubeBlockedError("caption access is blocked and audio fallback is disabled")
                result = local_stt_backend.transcribe(source, limit_seconds)
            else:
                try:
                    summary.caption_requests += 1
                    result = caption_backend.fetch(source, limit_seconds)
                except CaptionsUnavailableError as caption_error:
                    if local_stt_backend is None:
                        raise caption_error
                    report(f"{warning('[WARN]')} {video_id} — captions unavailable; trying audio fallback")
                    result = local_stt_backend.transcribe(source, limit_seconds)
                except YouTubeBlockedError:
                    if local_stt_backend is None:
                        raise
                    captions_blocked = True
                    probing_audio_after_block = True
                    report(
                        f"{warning('[WARN]')} Caption access appears blocked; trying one audio probe."
                    )
                    result = local_stt_backend.transcribe(source, limit_seconds)
                except TranscriptAcquisitionError as caption_error:
                    if caption_error.kind != "caption_error" or local_stt_backend is None:
                        raise
                    report(f"{warning('[WARN]')} {video_id} — caption request failed; trying audio fallback")
                    result = local_stt_backend.transcribe(source, limit_seconds)
        except YouTubeBlockedError as error:
            _record_failure(source, error)
            summary.failed += 1
            summary.blocked = True
            atomic_write_json(input_path, sources.document)
            report(f"{error_text('[ERROR]')} YouTube audio access is also blocked; stopping this run.")
            break
        except TranscriptAcquisitionError as error:
            _record_failure(source, error)
            summary.failed += 1
            report(f"{warning('[WARN]')} {video_id} — {error.kind}: {error}")
            atomic_write_json(input_path, sources.document)
            if probing_audio_after_block:
                summary.blocked = True
                report(f"{error_text('[ERROR]')} Audio probe failed after caption blocking; stopping this run.")
                break
            continue
        except Exception as error:
            wrapped = TranscriptAcquisitionError(" ".join(str(error).split())[:500] or type(error).__name__)
            _record_failure(source, wrapped)
            summary.failed += 1
            report(f"{warning('[WARN]')} {video_id} — transient: {wrapped}")
            atomic_write_json(input_path, sources.document)
            continue

        acquired_at = _now()
        transcript = {
            "videoId": video_id,
            "url": source["url"],
            "method": result.method,
            "timeRange": {"startSeconds": 0.0, "endSeconds": limit_seconds},
            "segments": result.segments,
            "acquiredAt": acquired_at,
        }
        if isinstance(sources.document, dict) and sources.document.get("source"):
            transcript["source"] = sources.document["source"]
        if result.language is not None:
            transcript["language"] = result.language
        if result.language_code is not None:
            transcript["languageCode"] = result.language_code
        if result.is_generated is not None:
            transcript["isGenerated"] = result.is_generated

        upsert_transcript(transcripts, transcript)
        atomic_write_json(output_path, transcripts)
        existing_ids.add(video_id)
        source["status"] = "processed"
        source["processedAt"] = acquired_at
        source.pop("lastError", None)
        atomic_write_json(input_path, sources.document)
        summary.processed += 1
        method_label = "Whisper fallback" if result.method == "audio_whisper" else "YouTube captions"
        report(f"{success('[OK]')} {video_id} — {method_label}")

    return summary


def _record_failure(source: dict[str, Any], error: TranscriptAcquisitionError) -> None:
    source["status"] = "pending"
    source["lastError"] = {"kind": error.kind, "message": str(error), "at": _now()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
