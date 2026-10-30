"""Mechanical conversion of raw transcript segments into rough challenge text."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .storage import (
    DataFormatError,
    VIDEO_ID_PATTERN,
    atomic_write_json,
    load_source_document,
    normalize_source,
    read_json,
    video_id_from_url,
)
from ...terminal import success, warning

CHALLENGE_ID_PATTERN = re.compile(r"^CH(\d{6,})$")
WHITESPACE_PATTERN = re.compile(r"\s+")
CAPTION_MARKER_PATTERN = re.compile(
    r"^\s*[\[(]\s*(?:music|applause|laughter|laughs|cheering|silence|inaudible)\s*[\])]\s*$",
    re.IGNORECASE,
)


@dataclass
class ExtractionSummary:
    created: int = 0
    updated: int = 0
    skipped: int = 0
    excluded: int = 0
    malformed: int = 0


def build_rough_text(segments: Any) -> tuple[str | None, list[str]]:
    """Join valid caption text using only non-semantic cleanup."""
    if not isinstance(segments, list):
        return None, ["segments is not a list"]

    fragments: list[str] = []
    warnings: list[str] = []
    for index, segment in enumerate(segments):
        if not isinstance(segment, dict):
            warnings.append(f"segment {index} is not an object")
            continue
        text = segment.get("text")
        if not isinstance(text, str):
            warnings.append(f"segment {index} has no string text")
            continue
        text = WHITESPACE_PATTERN.sub(" ", text).strip()
        if not text or CAPTION_MARKER_PATTERN.fullmatch(text):
            continue
        fragments.append(text)

    rough_text = WHITESPACE_PATTERN.sub(" ", " ".join(fragments)).strip()
    if not rough_text:
        warnings.append("transcript has no usable spoken text")
        return None, warnings
    return rough_text, warnings


def extract_rough_challenges(
    transcript_path: Path,
    source_path: Path,
    challenge_path: Path,
    *,
    reprocess: bool = False,
    report: Any = print,
) -> ExtractionSummary:
    """Create rough challenge records without modifying transcripts or sources."""
    transcript_document = read_json(transcript_path)
    if not isinstance(transcript_document, dict) or not isinstance(
        transcript_document.get("transcripts"), list
    ):
        raise DataFormatError("raw transcript JSON must contain a 'transcripts' array")

    source_document = load_source_document(source_path)
    excluded_ids: set[str] = set()
    source_names: dict[str, str] = {}
    default_source = (
        source_document.document.get("source")
        if isinstance(source_document.document, dict)
        else None
    )
    for index, raw_source in enumerate(source_document.records):
        source, problem = normalize_source(raw_source)
        if problem:
            report(f"{warning('[WARN]')} source record {index}: malformed: {problem}")
            continue
        assert source is not None
        if source["status"] == "excluded":
            excluded_ids.add(source["videoId"])
        if isinstance(source.get("source"), str):
            source_names[source["videoId"]] = source["source"]

    challenges = read_json(challenge_path) if challenge_path.exists() else []
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")

    existing_by_video: dict[str, dict[str, Any]] = {}
    highest_id = 0
    for index, challenge in enumerate(challenges):
        if not isinstance(challenge, dict):
            report(f"{warning('[WARN]')} challenge record {index}: malformed: record is not an object")
            continue
        challenge_id = challenge.get("challengeId")
        if isinstance(challenge_id, str) and (match := CHALLENGE_ID_PATTERN.fullmatch(challenge_id)):
            highest_id = max(highest_id, int(match.group(1)))
        video_id = challenge.get("sourceVideoId")
        if not video_id and isinstance(challenge.get("sourceUrl"), str):
            video_id = video_id_from_url(challenge["sourceUrl"])
        if isinstance(video_id, str) and video_id not in existing_by_video:
            existing_by_video[video_id] = challenge

    # Once initialized, the central registry owns the global CH namespace.
    # Reserve all registry roots so collection cannot reuse an ID allocated to a
    # manual, synthetic, or historical challenge.
    registry_path = challenge_path.parent / "registry" / "challenges.jsonl"
    if registry_path.is_file():
        for line_number, line in enumerate(registry_path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip(): continue
            try: registry_row = json.loads(line)
            except json.JSONDecodeError as error:
                raise DataFormatError(f"invalid registry JSONL at line {line_number}: {error}") from error
            registry_id = registry_row.get("challenge_id") if isinstance(registry_row, dict) else None
            if isinstance(registry_id, str) and (match := CHALLENGE_ID_PATTERN.fullmatch(registry_id)):
                highest_id = max(highest_id, int(match.group(1)))

    summary = ExtractionSummary()
    seen_transcripts: set[str] = set()
    changed = False

    for index, transcript in enumerate(transcript_document["transcripts"]):
        if not isinstance(transcript, dict):
            summary.malformed += 1
            report(f"{warning('[WARN]')} transcript record {index}: malformed: record is not an object")
            continue
        video_id = transcript.get("videoId")
        source_url = transcript.get("url")
        if not isinstance(video_id, str) and isinstance(source_url, str):
            video_id = video_id_from_url(source_url)
        if not isinstance(video_id, str) or not VIDEO_ID_PATTERN.fullmatch(video_id):
            summary.malformed += 1
            report(f"{warning('[WARN]')} transcript record {index}: malformed: missing or invalid videoId/watch URL")
            continue
        if video_id in seen_transcripts:
            summary.malformed += 1
            report(f"{warning('[SKIP]')} {video_id} — duplicate raw transcript record")
            continue
        seen_transcripts.add(video_id)

        if video_id in excluded_ids:
            summary.excluded += 1
            report(f"{warning('[SKIP]')} {video_id} — excluded")
            continue

        existing = existing_by_video.get(video_id)
        if existing is not None and not reprocess:
            summary.skipped += 1
            report(f"{warning('[SKIP]')} {video_id} — challenge already exists")
            continue

        rough_text, warnings = build_rough_text(transcript.get("segments"))
        for warning_message in warnings:
            report(f"{warning('[WARN]')} {video_id} — {warning_message}")
        if rough_text is None:
            summary.malformed += 1
            continue

        canonical_url = f"https://www.youtube.com/watch?v={video_id}"
        source_name = transcript.get("source") or source_names.get(video_id) or default_source
        if existing is not None:
            existing["roughText"] = rough_text
            existing["sourceUrl"] = canonical_url
            existing["sourceVideoId"] = video_id
            if source_name:
                existing["source"] = source_name
            summary.updated += 1
            changed = True
            report(f"{success('[OK]')} {video_id} — rough text updated in {existing.get('challengeId', 'existing record')}")
            continue

        highest_id += 1
        challenge = {
            "challengeId": f"CH{highest_id:06d}",
            "roughText": rough_text,
            "challengeText": None,
            "source": source_name,
            "sourceUrl": canonical_url,
            "sourceVideoId": video_id,
            "reviewStatus": "pending",
            "isValidated": False,
            "needsOversight": False,
        }
        challenges.append(challenge)
        existing_by_video[video_id] = challenge
        summary.created += 1
        changed = True
        report(f"{success('[OK]')} {video_id} — created {challenge['challengeId']}")

    if changed:
        atomic_write_json(challenge_path, challenges)
    return summary
