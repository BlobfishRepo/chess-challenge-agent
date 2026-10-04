from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.transcript_pipeline.storage import (
    DataFormatError,
    atomic_write_json,
    load_source_document,
    normalize_source,
    upsert_transcript,
    video_id_from_url,
)


class StorageTests(unittest.TestCase):
    def test_loads_extension_export_without_changing_container(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sources.json"
            path.write_text(json.dumps({"schemaVersion": 1, "videos": [{"videoId": "abcdefghijk"}]}))
            loaded = load_source_document(path)
            self.assertIs(loaded.records, loaded.document["videos"])

    def test_rejects_unknown_top_level_shape(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sources.json"
            path.write_text('{"source": "Chess Simp"}', encoding="utf-8")
            with self.assertRaises(DataFormatError):
                load_source_document(path)

    def test_normalizes_legacy_record_and_defaults_to_pending(self) -> None:
        record = {"url": "https://www.youtube.com/watch?v=abcdefghijk&t=30s", "title": "A title"}
        normalized, problem = normalize_source(record)
        self.assertIsNone(problem)
        self.assertEqual(normalized["videoId"], "abcdefghijk")
        self.assertEqual(normalized["url"], "https://www.youtube.com/watch?v=abcdefghijk")
        self.assertEqual(normalized["status"], "pending")
        self.assertEqual(normalized["title"], "A title")

    def test_extracts_short_url(self) -> None:
        self.assertEqual(video_id_from_url("https://youtu.be/abcdefghijk?t=4"), "abcdefghijk")

    def test_upsert_does_not_duplicate_video(self) -> None:
        document = {"transcripts": [{"videoId": "abcdefghijk", "method": "old"}]}
        upsert_transcript(document, {"videoId": "abcdefghijk", "method": "new"})
        self.assertEqual(document["transcripts"], [{"videoId": "abcdefghijk", "method": "new"}])

    def test_atomic_write_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "result.json"
            atomic_write_json(path, {"value": "✓"})
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), {"value": "✓"})


if __name__ == "__main__":
    unittest.main()

