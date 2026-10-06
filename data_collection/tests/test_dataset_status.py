from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.dataset_status import calculate_dataset_status, format_dataset_status


class DatasetStatusTests(unittest.TestCase):
    def test_counts_runtime_data_and_consistency_issues_without_writes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sources = root / "sources.json"
            transcripts = root / "transcripts.json"
            challenges = root / "challenges.json"
            sources.write_text(json.dumps({"videos": [
                {"videoId": "abcdefghijk"},
                {"videoId": "abcdefghijk"},
                {"videoId": "lmnopqrstuv"},
            ]}))
            transcripts.write_text(json.dumps({"transcripts": [
                {"videoId": "abcdefghijk", "method": "youtube_auto_captions", "segments": [{"text": "a"}]},
                {"videoId": "lmnopqrstuv", "method": "audio_whisper", "segments": [{"text": "b"}]},
            ]}))
            challenges.write_text(json.dumps([
                {"challengeId": "CH000001", "sourceVideoId": "abcdefghijk", "isValidated": True, "reviewStatus": "included", "needsOversight": True},
                {"challengeId": "CH000001", "sourceVideoId": "zyxwvutsrqp", "isValidated": False},
            ]))
            before = (sources.read_bytes(), transcripts.read_bytes(), challenges.read_bytes())
            status = calculate_dataset_status(sources, transcripts, challenges)
            after = (sources.read_bytes(), transcripts.read_bytes(), challenges.read_bytes())

            self.assertEqual(status.sources, 3)
            self.assertEqual(status.transcripts_processed, 3)
            self.assertEqual(status.transcripts_remaining, 0)
            self.assertEqual(
                status.transcript_methods,
                {"youtube_auto_captions": 1, "audio_whisper": 1},
            )
            self.assertEqual((status.validated, status.not_validated), (1, 1))
            self.assertEqual(status.review_statuses, {"included": 1, "excluded": 0, "pending": 1})
            self.assertEqual(status.needs_oversight, 1)
            self.assertEqual(status.issue_count, 4)
            self.assertEqual(before, after)
            self.assertIn("Dataset Status", format_dataset_status(status))
            self.assertIn("Needs oversight:", format_dataset_status(status))


if __name__ == "__main__":
    unittest.main()
