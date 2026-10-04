"""Parsing and atomic JSON persistence."""

from __future__ import annotations

import json
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
VALID_STATUSES = {"pending", "processed", "excluded"}


class DataFormatError(ValueError):
    pass


@dataclass
class SourceDocument:
    document: Any
    records: list[Any]


def load_source_document(path: Path) -> SourceDocument:
    document = read_json(path)
    if isinstance(document, dict) and isinstance(document.get("videos"), list):
        return SourceDocument(document, document["videos"])
    if isinstance(document, list):
        return SourceDocument(document, document)
    raise DataFormatError("source JSON must be an extension export with a 'videos' array or a list of records")


def normalize_source(record: Any) -> tuple[dict[str, Any] | None, str | None]:
    if not isinstance(record, dict):
        return None, "record is not a JSON object"

    video_id = record.get("videoId")
    if not video_id and isinstance(record.get("url"), str):
        video_id = video_id_from_url(record["url"])
    if not isinstance(video_id, str) or not VIDEO_ID_PATTERN.fullmatch(video_id):
        return None, "record has no valid 11-character YouTube videoId or watch URL"

    status = record.get("status", "pending")
    if status not in VALID_STATUSES:
        return None, f"record has invalid status {status!r}"

    record["videoId"] = video_id
    record["url"] = f"https://www.youtube.com/watch?v={video_id}"
    record.setdefault("status", "pending")
    return record, None


def video_id_from_url(value: str) -> str | None:
    try:
        parsed = urlparse(value)
    except ValueError:
        return None
    host = parsed.hostname or ""
    if host in {"youtube.com", "www.youtube.com", "m.youtube.com"} and parsed.path == "/watch":
        return parse_qs(parsed.query).get("v", [None])[0]
    if host == "youtu.be":
        return parsed.path.lstrip("/").split("/", 1)[0] or None
    return None


def load_transcript_document(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schemaVersion": 1, "transcripts": []}
    document = read_json(path)
    if not isinstance(document, dict) or not isinstance(document.get("transcripts"), list):
        raise DataFormatError("transcript JSON must contain a 'transcripts' array")
    return document


def upsert_transcript(document: dict[str, Any], transcript: dict[str, Any]) -> None:
    records = document["transcripts"]
    for index, existing in enumerate(records):
        if isinstance(existing, dict) and existing.get("videoId") == transcript["videoId"]:
            records[index] = transcript
            return
    records.append(transcript)


def read_json(path: Path) -> Any:
    try:
        with path.open("r", encoding="utf-8-sig") as handle:
            return json.load(handle)
    except FileNotFoundError as error:
        raise DataFormatError(f"file not found: {path}") from error
    except json.JSONDecodeError as error:
        raise DataFormatError(f"invalid JSON in {path}: {error}") from error


def atomic_write_json(path: Path, document: Any) -> None:
    atomic_write_text(path, json.dumps(document, ensure_ascii=False, indent=2) + "\n")


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try:
            os.unlink(temporary_name)
        except FileNotFoundError:
            pass
        raise
