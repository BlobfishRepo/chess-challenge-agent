"""Transcript acquisition for collected YouTube sources."""

from .backends import (
    CaptionsUnavailableError,
    LocalSpeechToTextBackend,
    TranscriptAcquisitionError,
    TranscriptResult,
    YouTubeCaptionBackend,
)
from .pipeline import ProcessingSummary, process_sources

__all__ = [
    "CaptionsUnavailableError",
    "LocalSpeechToTextBackend",
    "ProcessingSummary",
    "TranscriptAcquisitionError",
    "TranscriptResult",
    "YouTubeCaptionBackend",
    "process_sources",
]

