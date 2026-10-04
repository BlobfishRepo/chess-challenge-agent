"""Resumable source-to-raw-transcript processing."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .backends import (
    CaptionsUnavailableError,
    LocalSpeechToTextBackend,
    TranscriptAcquisitionError,
    UnconfiguredLocalSpeechToTextBackend,
)
from .storage import (
    atomic_write_json,
    load_source_document,
    load_transcript_document,
    normalize_source,
    upsert_transcript,
)


@dataclass
class ProcessingSummary:
    processed: int = 0
    skipped: int = 0
    excluded: int = 0
    failed: int = 0
    malformed: int = 0


def process_sources(
    input_path: Path,
    output_path: Path,
    caption_backend: Any,
    *,
    local_stt_backend: LocalSpeechToTextBackend | None = None,
    limit_seconds: float = 60.0,
    reprocess: bool = False,
    report: Any = print,
) -> ProcessingSummary:
    sources = load_source_document(input_path)
    transcripts = load_transcript_document(output_path)
    existing_ids = {
        item.get("videoId")
        for item in transcripts["transcripts"]
        if isinstance(item, dict) and item.get("videoId")
    }
    fallback = local_stt_backend or UnconfiguredLocalSpeechToTextBackend()
    summary = ProcessingSummary()

    for index, raw_record in enumerate(sources.records):
        source, problem = normalize_source(raw_record)
        if problem:
            summary.malformed += 1
            report(f"record {index}: malformed: {problem}")
            continue
        assert source is not None
        video_id = source["videoId"]

        if source["status"] == "excluded":
            summary.excluded += 1
            report(f"{video_id}: excluded")
            continue
        if not reprocess and video_id in existing_ids:
            source["status"] = "processed"
            source.pop("lastError", None)
            summary.skipped += 1
            report(f"{video_id}: already processed")
            atomic_write_json(input_path, sources.document)
            continue

        try:
            result = caption_backend.fetch(source, limit_seconds)
        except CaptionsUnavailableError:
            try:
                result = fallback.transcribe(source, limit_seconds)
            except TranscriptAcquisitionError as error:
                _record_failure(source, error)
                summary.failed += 1
                report(f"{video_id}: {error.kind}: {error}")
                atomic_write_json(input_path, sources.document)
                continue
            except Exception as error:
                wrapped = TranscriptAcquisitionError(
                    " ".join(str(error).split())[:500] or type(error).__name__,
                    kind="fallback_error",
                )
                _record_failure(source, wrapped)
                summary.failed += 1
                report(f"{video_id}: {wrapped.kind}: {wrapped}")
                atomic_write_json(input_path, sources.document)
                continue
        except TranscriptAcquisitionError as error:
            _record_failure(source, error)
            summary.failed += 1
            report(f"{video_id}: {error.kind}: {error}")
            atomic_write_json(input_path, sources.document)
            continue
        except Exception as error:
            wrapped = TranscriptAcquisitionError(" ".join(str(error).split())[:500] or type(error).__name__)
            _record_failure(source, wrapped)
            summary.failed += 1
            report(f"{video_id}: transient: {wrapped}")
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
        report(f"{video_id}: processed via {result.method}")

    return summary


def _record_failure(source: dict[str, Any], error: TranscriptAcquisitionError) -> None:
    source["status"] = "pending"
    source["lastError"] = {"kind": error.kind, "message": str(error), "at": _now()}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
