"""Replaceable transcript acquisition backends."""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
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


class YouTubeBlockedError(TranscriptAcquisitionError):
    """A run-wide YouTube/IP block; no more YouTube requests should be made."""

    def __init__(self, message: str) -> None:
        super().__init__(message, kind="ip_blocked")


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


class AudioWhisperBackend:
    """Download a short audio section with yt-dlp and transcribe it locally."""

    def __init__(
        self,
        *,
        model_size: str = "base.en",
        device: str = "auto",
        compute_type: str = "int8",
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: Any | None = None

    def transcribe(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        try:
            from yt_dlp import YoutubeDL
            from yt_dlp.utils import download_range_func
        except ImportError as error:
            raise TranscriptAcquisitionError(
                "audio fallback requires yt-dlp; install data_collection/requirements-stt.txt",
                kind="dependency_missing",
            ) from error

        with tempfile.TemporaryDirectory(prefix="chess-challenge-audio-") as directory:
            output_template = str(Path(directory) / "audio.%(ext)s")
            options = {
                "format": "bestaudio/best",
                "outtmpl": output_template,
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
                "retries": 1,
                "fragment_retries": 1,
                "extractor_retries": 1,
                "download_ranges": download_range_func(None, [(0.0, float(limit_seconds))]),
                "force_keyframes_at_cuts": True,
                "postprocessors": [
                    {"key": "FFmpegExtractAudio", "preferredcodec": "wav"}
                ],
            }
            try:
                with YoutubeDL(options) as downloader:
                    downloader.download([source["url"]])
            except Exception as error:
                message = _compact_error(error)
                if _looks_like_youtube_block(error):
                    raise YouTubeBlockedError(message) from error
                raise TranscriptAcquisitionError(message, kind="audio_download_error") from error

            audio_files = list(Path(directory).glob("*.wav"))
            if not audio_files:
                raise TranscriptAcquisitionError(
                    "yt-dlp did not produce the expected WAV audio file",
                    kind="audio_download_error",
                )
            model = self._load_model()
            try:
                segments_iter, info = model.transcribe(
                    str(audio_files[0]),
                    language="en",
                    vad_filter=True,
                )
                segments = [
                    {
                        "startSeconds": float(segment.start),
                        "durationSeconds": max(0.0, float(segment.end) - float(segment.start)),
                        "text": str(segment.text).strip(),
                    }
                    for segment in segments_iter
                    if float(segment.start) < limit_seconds and str(segment.text).strip()
                ]
            except Exception as error:
                raise TranscriptAcquisitionError(
                    _compact_error(error), kind="speech_to_text_error"
                ) from error
            if not segments:
                raise TranscriptAcquisitionError(
                    "Whisper found no spoken segments in the requested time range",
                    kind="speech_to_text_empty",
                )
            language = getattr(info, "language", None) or "en"
            return TranscriptResult(
                method="audio_whisper",
                segments=segments,
                language="English" if language == "en" else language,
                language_code=language,
                is_generated=True,
            )

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise TranscriptAcquisitionError(
                    "audio fallback requires faster-whisper; install data_collection/requirements-stt.txt",
                    kind="dependency_missing",
                ) from error
            self._model = WhisperModel(
                self.model_size,
                device=self.device,
                compute_type=self.compute_type,
                download_root=os.environ.get("CHESS_WHISPER_MODEL_DIR"),
            )
        return self._model


class YouTubeCaptionBackend:
    """Caption adapter; all third-party API details are contained here."""

    _NO_CAPTION_ERRORS = {"NoTranscriptFound", "TranscriptsDisabled"}
    _VIDEO_ERRORS = {
        "AgeRestricted",
        "InvalidVideoId",
        "VideoUnavailable",
        "VideoUnplayable",
    }
    _BLOCK_ERRORS = {"IpBlocked", "RequestBlocked", "TooManyRequests"}
    _TRANSIENT_ERRORS = {
        "CouldNotRetrieveTranscript",
        "FailedToCreateConsentCookie",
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
            if name in self._BLOCK_ERRORS or _looks_like_youtube_block(error):
                raise YouTubeBlockedError(message) from error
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


def _looks_like_youtube_block(error: Exception) -> bool:
    name = type(error).__name__.lower()
    message = str(error).lower()
    signals = (
        "requestblocked",
        "ipblocked",
        "too many requests",
        "http error 429",
        "status code 429",
        "http error 403",
        "confirm you're not a bot",
        "sign in to confirm you’re not a bot",
        "sign in to confirm you're not a bot",
    )
    return "blocked" in name or any(signal in message for signal in signals)
