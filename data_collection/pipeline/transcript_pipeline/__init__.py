"""Transcript acquisition for collected YouTube sources."""

from .backends import (
    AudioWhisperBackend,
    CaptionsUnavailableError,
    LocalSpeechToTextBackend,
    TranscriptAcquisitionError,
    TranscriptResult,
    YouTubeCaptionBackend,
)
from .pipeline import ProcessingSummary, process_sources
from .rough_challenges import ExtractionSummary, build_rough_text, extract_rough_challenges

__all__ = [
    "AudioWhisperBackend",
    "CaptionsUnavailableError",
    "ExtractionSummary",
    "LocalSpeechToTextBackend",
    "ProcessingSummary",
    "TranscriptAcquisitionError",
    "TranscriptResult",
    "YouTubeCaptionBackend",
    "build_rough_text",
    "extract_rough_challenges",
    "process_sources",
]
