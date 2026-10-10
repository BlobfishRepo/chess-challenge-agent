"""Replaceable transcript acquisition backends."""

from __future__ import annotations

import os
import shutil
import subprocess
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
    def transcribe(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        ...


class AudioWhisperBackend:
    """Acquire a short audio section with yt-dlp and transcribe it locally."""

    _DOWNLOAD_SECONDS = 30.0

    def __init__(self, *, model_size: str = "base.en", device: str = "cpu", compute_type: str = "int8") -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model: Any | None = None

    def transcribe(self, source: dict[str, Any], limit_seconds: float) -> TranscriptResult:
        try:
            import imageio_ffmpeg
            from yt_dlp import YoutubeDL
            from yt_dlp.utils import download_range_func
        except ImportError as error:
            raise TranscriptAcquisitionError(
                "audio fallback dependencies are missing; install data_collection/requirements-stt.txt",
                kind="dependency_missing",
            ) from error

        with tempfile.TemporaryDirectory(prefix="chess-challenge-audio-") as directory:
            ffmpeg_alias = Path(directory) / "ffmpeg.exe"
            ffmpeg_source = Path(imageio_ffmpeg.get_ffmpeg_exe())
            try:
                os.link(ffmpeg_source, ffmpeg_alias)
            except OSError:
                shutil.copy2(ffmpeg_source, ffmpeg_alias)
            options = {
                "format": "bestaudio/best",
                "outtmpl": str(Path(directory) / "audio.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
                "noprogress": True,
                "noplaylist": True,
                "retries": 1,
                "fragment_retries": 1,
                "extractor_retries": 1,
                "ffmpeg_location": directory,
                # Request the section through yt-dlp's ranged FFmpeg downloader.
                # Actual transferred bytes still depend on the remote protocol.
                "download_ranges": download_range_func(
                    None, [(0.0, self._DOWNLOAD_SECONDS)]
                ),
            }
            original_path = os.environ.get("PATH", "")
            os.environ["PATH"] = f"{directory}{os.pathsep}{original_path}"
            try:
                with YoutubeDL(options) as downloader:
                    downloader.download([source["url"]])
            except Exception as error:
                message = _compact_error(error)
                if _looks_like_youtube_block(error):
                    raise YouTubeBlockedError(message) from error
                raise TranscriptAcquisitionError(message, kind="audio_download_error") from error
            finally:
                os.environ["PATH"] = original_path

            downloaded = [
                path for path in Path(directory).glob("audio.*")
                if path.suffix not in {".part", ".ytdl"}
            ]
            if not downloaded:
                raise TranscriptAcquisitionError("yt-dlp did not produce audio", kind="audio_download_error")
            wav_path = Path(directory) / "opening.wav"
            conversion = subprocess.run(
                [
                    str(ffmpeg_alias), "-y", "-loglevel", "error",
                    "-i", str(downloaded[0]), "-t",
                    str(min(float(limit_seconds), self._DOWNLOAD_SECONDS)),
                    "-vn", "-ac", "1", "-ar", "16000", str(wav_path),
                ],
                capture_output=True,
                text=True,
            )
            if conversion.returncode != 0 or not wav_path.exists():
                detail = conversion.stderr.strip()
                message = f"FFmpeg exited with code {conversion.returncode}"
                if detail:
                    message += f": {detail}"
                raise TranscriptAcquisitionError(
                    _compact_error(RuntimeError(message)), kind="audio_conversion_error"
                )
            try:
                segments_iter, info = self._load_model().transcribe(
                    str(wav_path), language="en", vad_filter=True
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
            except TranscriptAcquisitionError:
                raise
            except Exception as error:
                raise TranscriptAcquisitionError(_compact_error(error), kind="speech_to_text_error") from error
            if not segments:
                raise TranscriptAcquisitionError("Whisper found no speech", kind="speech_to_text_empty")
            language = getattr(info, "language", None) or "en"
            return TranscriptResult("audio_whisper", segments, "English", language, True)

    def _load_model(self) -> Any:
        if self._model is None:
            try:
                from faster_whisper import WhisperModel
            except ImportError as error:
                raise TranscriptAcquisitionError(
                    "faster-whisper is missing; install data_collection/requirements-stt.txt",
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
            # available caption language.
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
