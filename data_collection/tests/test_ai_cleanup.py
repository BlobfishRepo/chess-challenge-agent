from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.ai_cleanup import (
    import_ai_cleanup_csvs,
    review_imported_ai_cleanups,
)


class AICleanupTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.inbox = root / "inbox"
        self.inbox.mkdir()
        self.challenges = root / "challenges.json"
        self.records = [
            {"challengeId": "CH000001", "roughText": "rough one", "challengeText": None,
             "reviewStatus": "pending", "isValidated": False, "needsOversight": False},
            {"challengeId": "CH000002", "roughText": "rough two", "challengeText": "human",
             "reviewStatus": "included", "isValidated": True, "needsOversight": False},
            {"challengeId": "CH000003", "roughText": "rough three", "challengeText": None,
             "reviewStatus": "excluded", "isValidated": False, "needsOversight": False},
        ]
        self.challenges.write_text(json.dumps(self.records), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def write_csv(self, text: str, name: str = "cleanup.csv") -> Path:
        path = self.inbox / name
        path.write_text(text, encoding="utf-8")
        return path

    def test_import_is_pending_idempotent_and_preserves_protected_records(self):
        csv_text = (
            "challenge_id,proposed_text,decision,reason\n"
            "CH000001,Cleaned one,include,clear wording\n"
            "CH000002,Replacement,include,should not replace\n"
            "CH000003,,exclude,already excluded\n")
        imported_file = self.write_csv(csv_text)
        first = import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        self.assertEqual((first.imported, first.protected), (1, 2))
        self.assertEqual(first.removed_files, 1)
        self.assertFalse(imported_file.exists())
        saved = json.loads(self.challenges.read_text())
        self.assertEqual(saved[0]["reviewStatus"], "pending")
        self.assertFalse(saved[0]["isValidated"])
        self.assertEqual(saved[0]["roughText"], "rough one")
        self.assertEqual(saved[0]["aiCleanupProposal"]["decision"], "include")
        self.assertEqual(saved[1]["challengeText"], "human")
        self.write_csv(csv_text)
        second = import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        self.assertEqual(second.unchanged, 1)
        self.assertEqual(second.imported, 0)

    def test_import_rejects_unknown_duplicate_and_malformed_rows(self):
        invalid_file = self.write_csv(
            "challenge_id,proposed_text,decision,reason\n"
            "CH999999,Unknown,include,no id\n"
            "CH000001,First,include,duplicate\n"
            "CH000001,Second,exclude,duplicate\n"
            "CH000004,Bad,maybe,bad decision\n")
        summary = import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        self.assertEqual(summary.invalid, 4)
        self.assertEqual(summary.retained_files, 1)
        self.assertTrue(invalid_file.exists())
        self.assertNotIn("aiCleanupProposal", json.loads(self.challenges.read_text())[0])

    def test_verify_include_applies_existing_fields_and_clears_proposal(self):
        self.write_csv(
            "challenge_id,proposed_text,decision,reason\n"
            "CH000001,Cleaned one,include,clear wording\n")
        import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        completed = review_imported_ai_cleanups(
            self.challenges, input_func=lambda _prompt: "1", report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(completed, 1)
        self.assertEqual(saved["challengeText"], "Cleaned one")
        self.assertEqual(saved["reviewStatus"], "included")
        self.assertTrue(saved["isValidated"])
        self.assertIsNone(saved["aiCleanupProposal"])

    def test_enter_verifies_proposal_by_default(self):
        self.write_csv(
            "challenge_id,proposed_text,decision,reason\n"
            "CH000001,Cleaned by default,include,clear wording\n")
        import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        review_imported_ai_cleanups(
            self.challenges, input_func=lambda _prompt: "", report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(saved["challengeText"], "Cleaned by default")
        self.assertEqual(saved["reviewStatus"], "included")
        self.assertTrue(saved["isValidated"])

    def test_exclusion_requires_explicit_verify_and_edit_can_move_to_oversight(self):
        self.write_csv(
            "challenge_id,proposed_text,decision,reason\n"
            "CH000001,,exclude,not a challenge\n")
        import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        review_imported_ai_cleanups(
            self.challenges, input_func=lambda _prompt: "1", report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(saved["reviewStatus"], "excluded")
        self.assertFalse(saved["isValidated"])

        saved.update(reviewStatus="pending", isValidated=False,
                     aiCleanupProposal={"proposedText": "draft", "decision": "include",
                                        "reason": "", "sourceFile": "cleanup.csv"})
        self.challenges.write_text(json.dumps([saved, *self.records[1:]]), encoding="utf-8")
        answers = iter(["2", "edited", "oversight"])
        review_imported_ai_cleanups(
            self.challenges, input_func=lambda _prompt: next(answers), report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertTrue(saved["needsOversight"])
        self.assertEqual(saved["challengeText"], "edited")
        self.assertEqual(saved["reviewStatus"], "pending")
        self.assertIsNone(saved["aiCleanupProposal"])

    def test_oversight_import_is_routed_without_accepting_text(self):
        self.write_csv(
            "challenge_id,proposed_text,decision,reason\n"
            "CH000001,Possible cleanup,oversight,meaning is unclear\n")
        import_ai_cleanup_csvs(self.challenges, self.inbox, report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertTrue(saved["needsOversight"])
        self.assertIsNone(saved["challengeText"])
        self.assertFalse(saved["isValidated"])


if __name__ == "__main__":
    unittest.main()
