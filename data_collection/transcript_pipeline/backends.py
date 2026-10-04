"""Replaceable transcript acquisition backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol


@dataclass(frozen=True)
class TranscriptResult:
    method: str
    segments: list[dict[str, Any]]
    language: str | None = None
    language_code: str | None = None
    is_generated: bool | None = None


class TranscriptAcquisitionError(RuntimeError):
    """An expected acquisition failure suitable for recording on a source."""

    def __init__(self, message: str, *, kind: str = "transient") -> None:
        super().__init__(message)
        self.kind = kind


class CaptionsUnavailableError(TranscriptAcquisitionError):
    def __init__(self, message: str) -> None:
        super().__init__(message, kind="captions_unavailable")


class LocalSpeechToTextBackend(Protocol):
    """Interface for a future backend that transcribes locally available audio.

    Implementations are responsible for acquiring/extracting audio and should
    return timestamped segments in the same shape as TranscriptResult.
    """

    def transcribe(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        ...


class UnconfiguredLocalSpeechToTextBackend:
    def transcribe(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        raise TranscriptAcquisitionError(
            "captions are unavailable and no local speech-to-text backend is configured",
            kind="fallback_unconfigured",
        )


class YouTubeCaptionBackend:
    """Caption adapter; all third-party API details are contained here."""

    _NO_CAPTION_ERRORS = {"NoTranscriptFound", "TranscriptsDisabled"}
    _VIDEO_ERRORS = {
        "AgeRestricted",
        "InvalidVideoId",
        "VideoUnavailable",
        "VideoUnplayable",
    }
    _TRANSIENT_ERRORS = {
        "CouldNotRetrieveTranscript",
        "FailedToCreateConsentCookie",
        "IpBlocked",
        "RequestBlocked",
        "TooManyRequests",
        "YouTubeRequestFailed",
    }

    def __init__(self, api: Any | None = None) -> None:
        if api is None:
            try:
                from youtube_transcript_api import YouTubeTranscriptApi
            except ImportError as error:
                raise TranscriptAcquisitionError(
                    "youtube-transcript-api is not installed; run pip install -r data_collection/requirements.txt",
                    kind="dependency_missing",
                ) from error
            api = YouTubeTranscriptApi()
        self._api = api

    def fetch(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        video_id = source["videoId"]
        try:
            available = list(self._api.list(video_id))
            if not available:
                raise CaptionsUnavailableError("video has no caption tracks")
            # Prefer English, then manual captions, while still accepting any
            # caption language rather than unnecessarily falling back to STT.
            selected = min(
                available,
                key=lambda track: (
                    not str(track.language_code).lower().startswith("en"),
                    bool(track.is_generated),
                ),
            )
            fetched = selected.fetch()
        except CaptionsUnavailableError:
            raise
        except Exception as error:  # The dependency has a versioned exception hierarchy.
            name = type(error).__name__
            message = _compact_error(error)
            if name in self._NO_CAPTION_ERRORS:
                raise CaptionsUnavailableError(message) from error
            if name in self._VIDEO_ERRORS:
                raise TranscriptAcquisitionError(message, kind="video_unavailable") from error
            kind = "transient" if name in self._TRANSIENT_ERRORS else "caption_error"
            raise TranscriptAcquisitionError(message, kind=kind) from error

        segments = []
        for snippet in fetched:
            start = float(snippet.start)
            if start >= limit_seconds:
                break
            text = str(snippet.text).strip()
            if text:
                segments.append(
                    {"startSeconds": start, "durationSeconds": float(snippet.duration), "text": text}
                )

        if not segments:
            raise CaptionsUnavailableError("caption track contains no spoken segments in the requested time range")

        return TranscriptResult(
            method="youtube_auto_captions" if fetched.is_generated else "youtube_manual_captions",
            segments=segments,
            language=fetched.language,
            language_code=fetched.language_code,
            is_generated=bool(fetched.is_generated),
        )


def _compact_error(error: Exception) -> str:
    message = " ".join(str(error).split())
    return message[:500] or type(error).__name__
