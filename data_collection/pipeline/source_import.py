"""Import newline-oriented YouTube URLs or video IDs into the source dataset."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .transcript_pipeline.storage import (
    VIDEO_ID_PATTERN,
    atomic_write_json,
    atomic_write_text,
    load_source_document,
    normalize_source,
    video_id_from_url,
)
from ..terminal import success, warning

URL_PATTERN = re.compile(r"https?://[^\s<>\"']+", re.IGNORECASE)
BARE_ID_PATTERN = re.compile(r"^\s*([A-Za-z0-9_-]{11})\s*$", re.MULTILINE)


@dataclass
class ImportSummary:
    files_discovered: int = 0
    files_imported: int = 0
    sources_discovered: int = 0
    added: int = 0
    duplicates: int = 0
    failed_files: int = 0


@dataclass
class KnownVideoExportSummary:
    exported: int
    malformed: int
    output_path: Path


def extract_video_ids(text: str) -> list[str]:
    """Extract IDs in encounter order without double-counting IDs inside URLs."""
    found: list[tuple[int, str]] = []
    remaining = list(text)
    for match in URL_PATTERN.finditer(text):
        candidate = match.group(0).rstrip(".,;:!?)]}")
        video_id = video_id_from_url(candidate)
        if isinstance(video_id, str) and VIDEO_ID_PATTERN.fullmatch(video_id):
            found.append((match.start(), video_id))
        for index in range(match.start(), match.end()):
            remaining[index] = " "

    remainder = "".join(remaining)
    found.extend((match.start(), match.group(1)) for match in BARE_ID_PATTERN.finditer(remainder))
    found.sort(key=lambda item: item[0])
    return [video_id for _, video_id in found]


def import_source_files(
    inbox_path: Path,
    source_path: Path,
    *,
    report: Any = print,
) -> ImportSummary:
    summary = ImportSummary()
    inbox_path.mkdir(parents=True, exist_ok=True)
    files = sorted(path for path in inbox_path.iterdir() if path.is_file() and path.suffix.lower() == ".txt")
    summary.files_discovered = len(files)
    if not files:
        report(f"{warning('[SKIP]')} No .txt files found in {inbox_path}.")
        return summary

    sources = load_source_document(source_path)
    known_ids: set[str] = set()
    for index, raw_source in enumerate(sources.records):
        source, problem = normalize_source(dict(raw_source) if isinstance(raw_source, dict) else raw_source)
        if problem:
            report(f"{warning('[WARN]')} source record {index}: {problem}")
            continue
        assert source is not None
        known_ids.add(source["videoId"])

    for path in files:
        try:
            text = path.read_text(encoding="utf-8-sig")
            video_ids = extract_video_ids(text)
            if not video_ids:
                summary.failed_files += 1
                report(f"{warning('[WARN]')} {path.name}: no valid YouTube URLs or video IDs; file retained")
                continue

            file_added = 0
            file_duplicates = 0
            summary.sources_discovered += len(video_ids)
            new_records: list[dict[str, Any]] = []
            new_ids: list[str] = []
            file_known_ids = set(known_ids)
            for video_id in video_ids:
                if video_id in file_known_ids:
                    file_duplicates += 1
                    continue
                new_records.append(
                    {
                        "videoId": video_id,
                        "url": f"https://www.youtube.com/watch?v={video_id}",
                        "status": "pending",
                        "importedAt": _now(),
                    }
                )
                new_ids.append(video_id)
                file_known_ids.add(video_id)
                file_added += 1

            # Persist before deletion even when every entry was a duplicate.
            sources.records.extend(new_records)
            try:
                atomic_write_json(source_path, sources.document)
            except BaseException:
                if new_records:
                    del sources.records[-len(new_records) :]
                raise
            known_ids.update(new_ids)
            summary.added += file_added
            summary.duplicates += file_duplicates
            try:
                path.unlink()
            except OSError as error:
                summary.failed_files += 1
                report(
                    f"{warning('[WARN]')} {path.name}: sources saved, but imported file could not be deleted and was retained: {error}"
                )
            else:
                summary.files_imported += 1
                report(
                    f"{success('[OK]')} {path.name}: discovered={len(video_ids)}, added={file_added}, "
                    f"duplicates={file_duplicates}; imported file deleted"
                )
        except (OSError, UnicodeError, ValueError) as error:
            summary.failed_files += 1
            report(f"{warning('[WARN]')} {path.name}: import failed; file retained: {error}")

    return summary


def export_known_video_ids(
    source_path: Path,
    output_path: Path,
    *,
    report: Any = print,
) -> KnownVideoExportSummary:
    sources = load_source_document(source_path)
    video_ids: set[str] = set()
    malformed = 0
    for index, raw_source in enumerate(sources.records):
        source, problem = normalize_source(dict(raw_source) if isinstance(raw_source, dict) else raw_source)
        if problem:
            malformed += 1
            report(f"{warning('[WARN]')} source record {index}: {problem}")
            continue
        assert source is not None
        video_ids.add(source["videoId"])

    ordered_ids = sorted(video_ids)
    contents = "".join(f"{video_id}\n" for video_id in ordered_ids)
    atomic_write_text(output_path, contents)
    return KnownVideoExportSummary(len(ordered_ids), malformed, output_path)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
