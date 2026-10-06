from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.challenge_review import review_pending_challenges


def response_input(responses):
    iterator = iter(responses)
    return lambda _prompt: next(iterator)


class ChallengeReviewTests(unittest.TestCase):
    def test_redo_flags_oversight_and_skips_status_prompt(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(json.dumps([
                {"challengeId": "CH000001", "roughText": "one"},
                {"challengeId": "CH000002", "roughText": "two"},
            ]), encoding="utf-8")
            summary = review_pending_challenges(
                path, input_func=response_input([":redo", "clean two", "1"]),
                report=lambda _message: None)
            records = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(records[0]["needsOversight"])
            self.assertNotIn("reviewStatus", records[0])
            self.assertNotIn("challengeText", records[0])
            self.assertEqual(records[1]["reviewStatus"], "included")
            self.assertEqual(summary.oversight, 1)

    def test_status_five_flags_oversight_and_preserves_entered_text(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(json.dumps([{
                "challengeId": "CH000001", "roughText": "one",
                "reviewStatus": "pending", "isValidated": False,
            }]), encoding="utf-8")
            summary = review_pending_challenges(
                path, input_func=response_input(["draft correction", "5"]),
                report=lambda _message: None)
            record = json.loads(path.read_text(encoding="utf-8"))[0]
            self.assertEqual(record["challengeText"], "draft correction")
            self.assertEqual(record["reviewStatus"], "pending")
            self.assertFalse(record["isValidated"])
            self.assertTrue(record["needsOversight"])
            self.assertEqual(summary.oversight, 1)

    def test_applies_all_three_status_rules(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(
                json.dumps(
                    [
                        {"challengeId": "CH000001", "roughText": "rough one", "sourceUrl": "url1"},
                        {"challengeId": "CH000002", "roughText": "rough two", "sourceUrl": "url2"},
                        {"challengeId": "CH000003", "roughText": "rough three", "sourceUrl": "url3"},
                        {
                            "challengeId": "CH000004",
                            "roughText": "already done",
                            "sourceUrl": "url4",
                            "reviewStatus": "included",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            summary = review_pending_challenges(
                path,
                input_func=response_input(["clean one", "", "", "2", "draft three", "3"]),
                report=lambda _message: None,
            )

            records = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual((summary.included, summary.excluded, summary.pending), (1, 1, 1))
            self.assertEqual(records[0]["challengeText"], "clean one")
            self.assertEqual(records[0]["reviewStatus"], "included")
            self.assertTrue(records[0]["isValidated"])
            self.assertIsNone(records[1]["challengeText"])
            self.assertEqual(records[1]["reviewStatus"], "excluded")
            self.assertFalse(records[1]["isValidated"])
            self.assertEqual(records[2]["challengeText"], "draft three")
            self.assertEqual(records[2]["reviewStatus"], "pending")
            self.assertFalse(records[2]["isValidated"])
            self.assertNotIn("challengeText", records[3])

    def test_empty_status_response_defaults_to_included(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(
                json.dumps([{"challengeId": "CH000001", "roughText": "rough", "sourceUrl": "url"}]),
                encoding="utf-8",
            )

            review_pending_challenges(
                path,
                input_func=response_input(["clean challenge", ""]),
                report=lambda _message: None,
            )

            record = json.loads(path.read_text(encoding="utf-8"))[0]
            self.assertEqual(record["reviewStatus"], "included")
            self.assertTrue(record["isValidated"])

    def test_quit_keeps_previously_saved_review(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            original = [
                {"challengeId": "CH000001", "roughText": "one", "sourceUrl": "url1"},
                {"challengeId": "CH000002", "roughText": "two", "sourceUrl": "url2"},
            ]
            path.write_text(json.dumps(original), encoding="utf-8")

            summary = review_pending_challenges(
                path,
                input_func=response_input(["clean one", "1", ":quit"]),
                report=lambda _message: None,
            )

            records = json.loads(path.read_text(encoding="utf-8"))
            self.assertTrue(summary.quit_early)
            self.assertEqual(records[0]["reviewStatus"], "included")
            self.assertNotIn("reviewStatus", records[1])

    def test_excluded_with_cleaned_text_is_validated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(
                json.dumps([{"challengeId": "CH000001", "roughText": "rough", "sourceUrl": "url"}]),
                encoding="utf-8",
            )
            review_pending_challenges(
                path,
                input_func=response_input(["clean but ineligible", "2"]),
                report=lambda _message: None,
            )
            record = json.loads(path.read_text(encoding="utf-8"))[0]
            self.assertEqual(record["reviewStatus"], "excluded")
            self.assertEqual(record["challengeText"], "clean but ineligible")
            self.assertTrue(record["isValidated"])

    def test_remove_deletes_challenge_and_excludes_source_without_renumbering(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            challenge_path = root / "challenges.json"
            source_path = root / "sources.json"
            challenge_path.write_text(
                json.dumps(
                    [
                        {
                            "challengeId": "CH000040",
                            "roughText": "alternate mode",
                            "sourceVideoId": "abcdefghijk",
                        },
                        {
                            "challengeId": "CH000041",
                            "roughText": "keep this",
                            "sourceVideoId": "lmnopqrstuv",
                            "reviewStatus": "included",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            source_path.write_text(
                json.dumps(
                    {
                        "videos": [
                            {"videoId": "abcdefghijk", "status": "processed"},
                            {"videoId": "lmnopqrstuv", "status": "processed"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            summary = review_pending_challenges(
                challenge_path,
                source_path=source_path,
                input_func=response_input(["", "9"]),
                report=lambda _message: None,
            )

            challenges = json.loads(challenge_path.read_text(encoding="utf-8"))
            sources = json.loads(source_path.read_text(encoding="utf-8"))["videos"]
            self.assertEqual(summary.removed, 1)
            self.assertEqual([record["challengeId"] for record in challenges], ["CH000041"])
            self.assertEqual(sources[0]["status"], "excluded")
            self.assertEqual(sources[1]["status"], "processed")


if __name__ == "__main__":
    unittest.main()
