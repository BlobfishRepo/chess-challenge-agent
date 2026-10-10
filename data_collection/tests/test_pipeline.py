from __future__ import annotations

import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

from data_collection.pipeline.transcript_pipeline.backends import (
    CaptionsUnavailableError,
    TranscriptAcquisitionError,
    TranscriptResult,
    YouTubeBlockedError,
)
from data_collection.pipeline.transcript_pipeline.pipeline import ProcessingSummary, process_source_cycles, process_sources


class FakeCaptionBackend:
    def __init__(self) -> None:
        self.calls = 0

    def fetch(self, source, limit_seconds):
        self.calls += 1
        return TranscriptResult(
            method="test_captions",
            language="English",
            language_code="en",
            is_generated=False,
            segments=[{"startSeconds": 0.5, "durationSeconds": 1.0, "text": "hello"}],
        )


class PipelineTests(unittest.TestCase):
    def test_cycles_retry_one_http_403_after_thirty_seconds(self) -> None:
        attempts = [
            ProcessingSummary(failed=1, blocked=True, http_403=True),
            ProcessingSummary(processed=1),
        ]
        delays = []
        with patch(
            "data_collection.pipeline.transcript_pipeline.pipeline.process_sources",
            side_effect=attempts,
        ) as process:
            summary = process_source_cycles(
                Path("sources.json"), Path("transcripts.json"), object(),
                cycles=1, cycle_sleep=delays.append, report=lambda _message: None,
            )
        self.assertEqual(process.call_count, 2)
        self.assertEqual(delays, [30.0])
        self.assertEqual(summary.processed, 1)
        self.assertFalse(summary.blocked)

    def test_cycles_halt_after_second_http_403(self) -> None:
        blocked = ProcessingSummary(failed=1, blocked=True, http_403=True)
        delays = []
        with patch(
            "data_collection.pipeline.transcript_pipeline.pipeline.process_sources",
            side_effect=[blocked, blocked],
        ) as process:
            summary = process_source_cycles(
                Path("sources.json"), Path("transcripts.json"), object(),
                cycles=-1, cycle_sleep=delays.append, report=lambda _message: None,
            )
        self.assertEqual(process.call_count, 2)
        self.assertEqual(delays, [30.0])
        self.assertTrue(summary.blocked)

    def test_unlimited_cycles_stop_when_no_progress_is_made(self) -> None:
        with patch(
            "data_collection.pipeline.transcript_pipeline.pipeline.process_sources",
            side_effect=[ProcessingSummary(processed=2), ProcessingSummary(failed=1)],
        ) as process:
            process_source_cycles(
                Path("sources.json"), Path("transcripts.json"), object(),
                cycles=-1, report=lambda _message: None,
            )
        self.assertEqual(process.call_count, 2)

    def test_captions_are_disabled_by_default(self) -> None:
        class FailedStt:
            def transcribe(self, source, limit_seconds):
                raise TranscriptAcquisitionError("failed", kind="test")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk"}]))
            captions = FakeCaptionBackend()
            summary = process_sources(
                sources, output, captions, local_stt_backend=FailedStt(),
                report=lambda _message: None)
            self.assertEqual(summary.processed, 0)
            self.assertEqual(captions.calls, 0)

    def test_processing_is_resumable_idempotent_and_skips_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "source": "Chess Simp",
                        "videos": [
                            {"videoId": "abcdefghijk", "url": "https://youtu.be/abcdefghijk"},
                            {"videoId": "lmnopqrstuv", "status": "excluded"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            backend = FakeCaptionBackend()

            first = process_sources(sources, output, backend, allow_captions=True, report=lambda _message: None)
            second = process_sources(sources, output, backend, allow_captions=True, report=lambda _message: None)

            self.assertEqual(first.processed, 1)
            self.assertEqual(first.excluded, 1)
            self.assertEqual(second.skipped, 1)
            self.assertEqual(second.excluded, 1)
            self.assertEqual(backend.calls, 1)
            source_data = json.loads(sources.read_text(encoding="utf-8"))
            self.assertEqual(source_data["videos"][0]["status"], "processed")
            self.assertEqual(source_data["videos"][1]["status"], "excluded")
            transcripts = json.loads(output.read_text(encoding="utf-8"))["transcripts"]
            self.assertEqual(len(transcripts), 1)
            self.assertEqual(transcripts[0]["timeRange"]["endSeconds"], 1.5)
            self.assertEqual(transcripts[0]["acquisitionWindow"]["endSeconds"], 20.0)

    def test_reprocess_replaces_existing_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk", "status": "processed"}]))
            output.write_text(json.dumps({"schemaVersion": 1, "transcripts": [{"videoId": "abcdefghijk"}]}))
            backend = FakeCaptionBackend()
            summary = process_sources(sources, output, backend, reprocess=True,
                                      allow_captions=True, report=lambda _message: None)
            self.assertEqual(summary.processed, 1)
            self.assertEqual(backend.calls, 1)
            self.assertEqual(len(json.loads(output.read_text())["transcripts"]), 1)

    def test_request_limit_and_delay_apply_only_to_new_caption_requests(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([
                {"videoId": "abcdefghijk"},
                {"videoId": "lmnopqrstuv"},
                {"videoId": "zyxwvutsrqp"},
            ]))
            delays = []
            backend = FakeCaptionBackend()
            summary = process_sources(
                sources, output, backend,
                max_caption_requests=2,
                min_delay_seconds=5,
                max_delay_seconds=10,
                random_uniform=lambda low, high: 7.5,
                sleep=delays.append,
                allow_captions=True,
                report=lambda _message: None,
            )
            self.assertEqual(summary.processed, 2)
            self.assertEqual(summary.caption_requests, 2)
            self.assertTrue(summary.request_limit_reached)
            self.assertEqual(delays, [7.5])

    def test_ip_block_stops_run_without_requesting_remaining_sources(self) -> None:
        class BlockedBackend(FakeCaptionBackend):
            def fetch(self, source, limit_seconds):
                self.calls += 1
                raise YouTubeBlockedError("blocked")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([
                {"videoId": "abcdefghijk"}, {"videoId": "lmnopqrstuv"}
            ]))
            backend = BlockedBackend()
            summary = process_sources(
                sources, output, backend, allow_captions=True,
                sleep=lambda _delay: None, report=lambda _message: None
            )
            self.assertTrue(summary.blocked)
            self.assertEqual(backend.calls, 1)
            records = json.loads(sources.read_text())
            self.assertEqual(records[0]["lastError"]["kind"], "ip_blocked")
            self.assertNotIn("lastError", records[1])

    def test_whisper_is_preferred_and_first_three_meaningful_segments_are_stored(self) -> None:
        class MissingCaptions(FakeCaptionBackend):
            def fetch(self, source, limit_seconds):
                self.calls += 1
                raise CaptionsUnavailableError("none")

        class FakeStt:
            def transcribe(self, source, limit_seconds):
                return TranscriptResult(
                    method="audio_whisper",
                    segments=[
                        {"startSeconds": 0.0, "durationSeconds": 1.0, "text": ""},
                        {"startSeconds": 1.0, "durationSeconds": 2.0, "text": "challenge"},
                        {"startSeconds": 3.0, "durationSeconds": 2.0, "text": "commentary"},
                        {"startSeconds": 5.0, "durationSeconds": 2.0, "text": "continuation"},
                        {"startSeconds": 7.0, "durationSeconds": 2.0, "text": "not retained"},
                    ],
                )

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk"}]))
            summary = process_sources(
                sources, output, MissingCaptions(), local_stt_backend=FakeStt(),
                allow_captions=True, report=lambda _message: None,
            )
            record = json.loads(output.read_text())["transcripts"][0]
            self.assertEqual(summary.processed, 1)
            self.assertEqual(record["method"], "audio_whisper")
            self.assertEqual(
                [item["text"] for item in record["segments"]],
                ["challenge", "commentary", "continuation"],
            )
            self.assertEqual(summary.caption_requests, 0)

    def test_whisper_failure_falls_back_to_first_caption_segment(self) -> None:
        class FailedStt:
            def transcribe(self, source, limit_seconds):
                raise TranscriptAcquisitionError("model unavailable", kind="dependency_missing")

        class Captions(FakeCaptionBackend):
            def fetch(self, source, limit_seconds):
                self.calls += 1
                return TranscriptResult("youtube_auto_captions", [
                    {"startSeconds": 0.0, "durationSeconds": 1.0, "text": "first caption"},
                    {"startSeconds": 1.0, "durationSeconds": 1.0, "text": "second caption"},
                ])

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk"}]))
            summary = process_sources(
                sources, output, Captions(), local_stt_backend=FailedStt(),
                allow_captions=True, report=lambda _message: None,
            )
            record = json.loads(output.read_text())["transcripts"][0]
            self.assertEqual(summary.processed, 1)
            self.assertEqual(record["method"], "youtube_auto_captions")
            self.assertEqual([item["text"] for item in record["segments"]], ["first caption"])

    def test_audio_block_probes_captions_once_then_uses_captions_only(self) -> None:
        class BlockedStt:
            def __init__(self):
                self.calls = 0

            def transcribe(self, source, limit_seconds):
                self.calls += 1
                raise YouTubeBlockedError("audio endpoint blocked")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([
                {"videoId": "abcdefghijk"}, {"videoId": "lmnopqrstuv"}
            ]))
            captions = FakeCaptionBackend()
            stt = BlockedStt()
            summary = process_sources(
                sources, output, captions, local_stt_backend=stt,
                allow_captions=True, sleep=lambda _delay: None,
                report=lambda _message: None,
            )
            self.assertEqual(summary.processed, 2)
            self.assertEqual(captions.calls, 2)
            self.assertEqual(stt.calls, 1)
            self.assertFalse(summary.blocked)

    def test_audio_http_403_is_exposed_for_delayed_retry_before_caption_fallback(self) -> None:
        class BlockedStt:
            def transcribe(self, source, limit_seconds):
                raise YouTubeBlockedError("HTTP Error 403: Forbidden")

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk"}]))
            captions = FakeCaptionBackend()
            summary = process_sources(
                sources, output, captions, local_stt_backend=BlockedStt(),
                allow_captions=True, report=lambda _message: None,
            )
            self.assertTrue(summary.blocked)
            self.assertTrue(summary.http_403)
            self.assertEqual(captions.calls, 0)


if __name__ == "__main__":
    unittest.main()
