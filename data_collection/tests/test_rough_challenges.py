from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.transcript_pipeline.rough_challenges import (
    build_rough_text,
    extract_rough_challenges,
)


class RoughTextTests(unittest.TestCase):
    def test_cleanup_is_mechanical_and_keeps_all_spoken_text(self) -> None:
        rough, warnings = build_rough_text(
            [
                {"startSeconds": 0, "text": "  if a piece\nlands  "},
                {"startSeconds": 2, "text": "[Music]"},
                {"startSeconds": 4, "text": "the video ends"},
                {"startSeconds": 8, "text": "let's find an opponent"},
            ]
        )
        self.assertEqual(rough, "if a piece lands the video ends let's find an opponent")
        self.assertEqual(warnings, [])

    def test_malformed_segments_warn_but_valid_text_survives(self) -> None:
        rough, warnings = build_rough_text([None, {}, {"text": "usable"}])
        self.assertEqual(rough, "usable")
        self.assertEqual(len(warnings), 2)


class ExtractionTests(unittest.TestCase):
    def test_is_idempotent_preserves_raw_input_and_skips_excluded(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcripts = root / "raw_transcripts.json"
            sources = root / "sources.json"
            challenges = root / "challenges.json"
            transcripts.write_text(
                json.dumps(
                    {
                        "schemaVersion": 1,
                        "transcripts": [
                            {
                                "videoId": "abcdefghijk",
                                "url": "https://www.youtube.com/watch?v=abcdefghijk",
                                "source": "Chess Simp",
                                "segments": [{"text": "challenge one"}, {"text": "[Music]"}],
                            },
                            {
                                "videoId": "lmnopqrstuv",
                                "url": "https://www.youtube.com/watch?v=lmnopqrstuv",
                                "segments": [{"text": "excluded text"}],
                            },
                        ],
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            sources.write_text(
                json.dumps(
                    {
                        "source": "Chess Simp",
                        "videos": [
                            {"videoId": "abcdefghijk", "status": "processed"},
                            {"videoId": "lmnopqrstuv", "status": "excluded"},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            challenges.write_text(
                json.dumps(
                    [
                        {
                            "challengeId": "CH000004",
                            "sourceVideoId": "zyxwvutsrqp",
                            "roughText": "existing",
                            "challengeText": None,
                            "isValidated": False,
                        }
                    ]
                ),
                encoding="utf-8",
            )
            before = hashlib.sha256(transcripts.read_bytes()).digest()

            first = extract_rough_challenges(
                transcripts, sources, challenges, report=lambda _message: None
            )
            second = extract_rough_challenges(
                transcripts, sources, challenges, report=lambda _message: None
            )

            self.assertEqual(first.created, 1)
            self.assertEqual(first.excluded, 1)
            self.assertEqual(second.skipped, 1)
            self.assertEqual(second.excluded, 1)
            self.assertEqual(before, hashlib.sha256(transcripts.read_bytes()).digest())
            records = json.loads(challenges.read_text(encoding="utf-8"))
            self.assertEqual([item["challengeId"] for item in records], ["CH000004", "CH000005"])
            self.assertEqual(records[1]["roughText"], "challenge one")
            self.assertIsNone(records[1]["challengeText"])
            self.assertFalse(records[1]["isValidated"])

    def test_reprocess_keeps_id_and_human_fields(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            transcripts = root / "raw_transcripts.json"
            sources = root / "sources.json"
            challenges = root / "challenges.json"
            transcripts.write_text(
                json.dumps(
                    {"transcripts": [{"videoId": "abcdefghijk", "segments": [{"text": "new rough"}]}]}
                ),
                encoding="utf-8",
            )
            sources.write_text(
                json.dumps({"source": "Chess Simp", "videos": [{"videoId": "abcdefghijk"}]}),
                encoding="utf-8",
            )
            challenges.write_text(
                json.dumps(
                    [
                        {
                            "challengeId": "CH000012",
                            "sourceVideoId": "abcdefghijk",
                            "roughText": "old rough",
                            "challengeText": "human text",
                            "isValidated": True,
                        }
                    ]
                ),
                encoding="utf-8",
            )

            summary = extract_rough_challenges(
                transcripts, sources, challenges, reprocess=True, report=lambda _message: None
            )
            record = json.loads(challenges.read_text(encoding="utf-8"))[0]
            self.assertEqual(summary.updated, 1)
            self.assertEqual(record["challengeId"], "CH000012")
            self.assertEqual(record["roughText"], "new rough")
            self.assertEqual(record["challengeText"], "human text")
            self.assertTrue(record["isValidated"])


if __name__ == "__main__":
    unittest.main()
