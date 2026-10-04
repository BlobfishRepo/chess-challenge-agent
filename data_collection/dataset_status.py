"""Read-only dataset progress and consistency reporting."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .transcript_pipeline.storage import DataFormatError, read_json
from .terminal import error, heading, success, warning


@dataclass(frozen=True)
class DatasetStatus:
    sources: int
    transcripts_processed: int
    transcripts_remaining: int
    transcript_methods: dict[str, int] = field(default_factory=dict)
    challenges: int = 0
    validated: int = 0
    not_validated: int = 0
    review_statuses: dict[str, int] = field(default_factory=dict)
    consistency_issues: dict[str, int] = field(default_factory=dict)

    @property
    def issue_count(self) -> int:
        return sum(self.consistency_issues.values())


def calculate_dataset_status(
    sources_path: Path,
    transcripts_path: Path,
    challenges_path: Path,
) -> DatasetStatus:
    source_document = read_json(sources_path)
    transcript_document = read_json(transcripts_path)
    challenges = read_json(challenges_path)

    sources = (
        source_document.get("videos")
        if isinstance(source_document, dict)
        else source_document
    )
    if not isinstance(sources, list):
        raise DataFormatError("source JSON must contain a 'videos' array or be a list")
    if not isinstance(transcript_document, dict) or not isinstance(
        transcript_document.get("transcripts"), list
    ):
        raise DataFormatError("transcript JSON must contain a 'transcripts' array")
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list")

    source_ids = [item.get("videoId") for item in sources if isinstance(item, dict) and item.get("videoId")]
    transcript_records = [item for item in transcript_document["transcripts"] if isinstance(item, dict)]
    transcript_ids = {
        item.get("videoId")
        for item in transcript_records
        if item.get("videoId") and isinstance(item.get("segments"), list) and item["segments"]
    }
    challenge_records = [item for item in challenges if isinstance(item, dict)]
    challenge_source_ids = {
        item.get("sourceVideoId")
        for item in challenge_records
        if item.get("sourceVideoId")
    }
    challenge_ids = [item.get("challengeId") for item in challenge_records if item.get("challengeId")]

    method_counts: Counter[str] = Counter()
    for item in transcript_records:
        if item.get("videoId") not in transcript_ids:
            continue
        method = str(item.get("method") or "unknown")
        if method.startswith("youtube_"):
            method_counts["YouTube captions"] += 1
        elif method == "audio_whisper" or "whisper" in method or "stt" in method:
            method_counts["Audio/STT"] += 1
        else:
            method_counts[method] += 1

    review_counts: Counter[str] = Counter()
    for item in challenges:
        status = item.get("reviewStatus", "pending") if isinstance(item, dict) else "pending"
        review_counts[status if status in {"included", "excluded", "pending"} else "pending"] += 1
    source_id_set = set(source_ids)
    issues = {
        "transcript_without_challenge": len((transcript_ids & source_id_set) - challenge_source_ids),
        "challenge_without_source": sum(
            not isinstance(item, dict)
            or not item.get("sourceVideoId")
            or item.get("sourceVideoId") not in source_id_set
            for item in challenges
        ),
        "duplicate_source_video_ids": _duplicate_count(source_ids),
        "duplicate_challenge_ids": _duplicate_count(challenge_ids),
    }
    processed = sum(video_id in transcript_ids for video_id in source_ids)
    return DatasetStatus(
        sources=len(sources),
        transcripts_processed=processed,
        transcripts_remaining=max(0, len(sources) - processed),
        transcript_methods=dict(method_counts),
        challenges=len(challenges),
        validated=sum(item.get("isValidated") is True for item in challenge_records),
        not_validated=len(challenges) - sum(item.get("isValidated") is True for item in challenge_records),
        review_statuses={name: review_counts[name] for name in ("included", "excluded", "pending")},
        consistency_issues=issues,
    )


def format_dataset_status(status: DatasetStatus) -> str:
    included = f"{status.review_statuses.get('included', 0):>6}"
    pending = f"{status.review_statuses.get('pending', 0):>6}"
    lines = [heading("Dataset Status"), "=" * 34, f"Sources:                    {status.sources:>6}", "", heading("Transcripts")]
    lines.extend(
        [
            f"  Processed:                {success(f'{status.transcripts_processed:>6}')}",
            f"  Remaining:                {warning(f'{status.transcripts_remaining:>6}')}",
        ]
    )
    preferred = ["YouTube captions", "Audio/STT"]
    for label in preferred + sorted(set(status.transcript_methods) - set(preferred)):
        lines.append(f"  {label + ':':<26}{status.transcript_methods.get(label, 0):>6}")
    lines.extend(
        [
            "",
            heading("Challenges"),
            f"  Generated:                {success(f'{status.challenges:>6}')}",
            f"  Validated:                {success(f'{status.validated:>6}')}",
            f"  Not validated:            {warning(f'{status.not_validated:>6}')}",
            "",
            heading("Review"),
            f"  Included:                 {success(included)}",
            f"  Excluded:                 {status.review_statuses.get('excluded', 0):>6}",
            f"  Pending:                  {warning(pending)}",
            "",
            f"Consistency issues:         {(success if status.issue_count == 0 else error)(f'{status.issue_count:>6}')}",
        ]
    )
    for label, count in status.consistency_issues.items():
        if count:
            lines.append(f"  {label.replace('_', ' ')}: {count}")
    lines.append("=" * 34)
    return "\n".join(lines)


def _duplicate_count(values: list[Any]) -> int:
    return sum(count - 1 for count in Counter(values).values() if count > 1)
