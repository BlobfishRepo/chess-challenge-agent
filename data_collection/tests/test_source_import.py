from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_collection.pipeline.source_import import extract_video_ids, export_known_video_ids, import_source_files


class SourceImportTests(unittest.TestCase):
    def test_extracts_supported_urls_and_bare_ids_in_order(self) -> None:
        text = """https://www.youtube.com/watch?v=abcdefghijk&t=12
not an id in ordinary prose
https://youtu.be/lmnopqrstuv?si=tracking
zyxwvutsrqp
"""
        self.assertEqual(
            extract_video_ids(text),
            ["abcdefghijk", "lmnopqrstuv", "zyxwvutsrqp"],
        )

    def test_imports_multiple_files_deduplicates_and_deletes_successes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inbox = root / "inbox"
            inbox.mkdir()
            sources = root / "sources.json"
            sources.write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "source": "Chess Simp",
                        "videos": [{"videoId": "abcdefghijk", "status": "processed"}],
                    }
                ),
                encoding="utf-8",
            )
            (inbox / "a.txt").write_text(
                "https://youtube.com/watch?v=abcdefghijk\nhttps://youtu.be/lmnopqrstuv\n",
                encoding="utf-8",
            )
            (inbox / "b.TXT").write_text("lmnopqrstuv\nzyxwvutsrqp\n", encoding="utf-8")

            summary = import_source_files(inbox, sources, report=lambda _message: None)

            self.assertEqual(summary.files_discovered, 2)
            self.assertEqual(summary.files_imported, 2)
            self.assertEqual(summary.sources_discovered, 4)
            self.assertEqual(summary.added, 2)
            self.assertEqual(summary.duplicates, 2)
            self.assertEqual(list(inbox.glob("*.txt")), [])
            document = json.loads(sources.read_text(encoding="utf-8"))
            self.assertEqual(document["schemaVersion"], 1)
            self.assertEqual(document["source"], "Chess Simp")
            self.assertNotIn("url", document["videos"][0])
            self.assertEqual(
                [record["videoId"] for record in document["videos"]],
                ["abcdefghijk", "lmnopqrstuv", "zyxwvutsrqp"],
            )
            self.assertEqual(document["videos"][1]["status"], "pending")

    def test_file_without_sources_is_retained(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inbox = root / "inbox"
            inbox.mkdir()
            invalid = inbox / "notes.txt"
            invalid.write_text("there are no links here", encoding="utf-8")
            sources = root / "sources.json"
            sources.write_text("[]", encoding="utf-8")

            summary = import_source_files(inbox, sources, report=lambda _message: None)

            self.assertEqual(summary.failed_files, 1)
            self.assertTrue(invalid.exists())

    def test_save_failure_retains_file_and_rolls_back_in_memory_addition(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            inbox = root / "inbox"
            inbox.mkdir()
            incoming = inbox / "urls.txt"
            incoming.write_text("abcdefghijk\n", encoding="utf-8")
            sources = root / "sources.json"
            sources.write_text("[]", encoding="utf-8")

            with patch(
                "data_collection.pipeline.source_import.atomic_write_json",
                side_effect=OSError("simulated save failure"),
            ):
                summary = import_source_files(inbox, sources, report=lambda _message: None)

            self.assertEqual(summary.failed_files, 1)
            self.assertEqual(summary.added, 0)
            self.assertTrue(incoming.exists())
            self.assertEqual(json.loads(sources.read_text(encoding="utf-8")), [])

    def test_exports_known_video_ids_deduplicated_and_sorted(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            output = root / "known_videos.txt"
            sources.write_text(
                json.dumps(
                    {
                        "source": "Chess Simp",
                        "videos": [
                            {"videoId": "zyxwvutsrqp"},
                            {"url": "https://youtube.com/watch?v=abcdefghijk&t=20"},
                            {"videoId": "zyxwvutsrqp"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            summary = export_known_video_ids(sources, output, report=lambda _message: None)
            self.assertEqual(summary.exported, 2)
            self.assertEqual(output.read_text(encoding="utf-8"), "abcdefghijk\nzyxwvutsrqp\n")


if __name__ == "__main__":
    unittest.main()
