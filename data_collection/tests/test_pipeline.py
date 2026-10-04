from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.transcript_pipeline.backends import TranscriptResult
from data_collection.transcript_pipeline.pipeline import process_sources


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

            first = process_sources(sources, output, backend, report=lambda _message: None)
            second = process_sources(sources, output, backend, report=lambda _message: None)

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
            self.assertEqual(transcripts[0]["timeRange"]["endSeconds"], 60.0)

    def test_reprocess_replaces_existing_record(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "transcripts.json"
            sources.write_text(json.dumps([{"videoId": "abcdefghijk", "status": "processed"}]))
            output.write_text(json.dumps({"schemaVersion": 1, "transcripts": [{"videoId": "abcdefghijk"}]}))
            backend = FakeCaptionBackend()
            summary = process_sources(sources, output, backend, reprocess=True, report=lambda _message: None)
            self.assertEqual(summary.processed, 1)
            self.assertEqual(backend.calls, 1)
            self.assertEqual(len(json.loads(output.read_text())["transcripts"]), 1)


if __name__ == "__main__":
    unittest.main()
