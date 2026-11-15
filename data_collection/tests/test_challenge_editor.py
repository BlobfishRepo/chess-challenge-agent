from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from data_collection.pipeline.challenge_editor import (
    load_challenge_context,
    open_source_video,
    regenerate_challenge_transcript,
    review_oversight_challenges,
    update_challenge_fields,
)
from data_collection.pipeline.transcript_pipeline.backends import TranscriptAcquisitionError, TranscriptResult


class FakeBackend:
    def __init__(self, *, fail=False):
        self.fail = fail
        self.seconds = []

    def transcribe(self, source, limit_seconds):
        self.seconds.append(limit_seconds)
        if self.fail:
            raise TranscriptAcquisitionError("failed", kind="test")
        return TranscriptResult("audio_whisper", [
            {"startSeconds": 0.2, "durationSeconds": 2.0, "text": "new challenge"},
            {"startSeconds": 2.2, "durationSeconds": 3.0, "text": "more context"},
        ], "English", "en", True)

    def fetch(self, source, limit_seconds):
        return self.transcribe(source, limit_seconds)


class ChallengeEditorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        self.sources = root / "sources.json"
        self.transcripts = root / "raw_transcripts.json"
        self.challenges = root / "challenges.json"
        self.sources.write_text(json.dumps({"source": "Chess Simp", "videos": [{
            "videoId": "abcdefghijk", "url": "https://www.youtube.com/watch?v=abcdefghijk",
            "status": "processed",
        }]}), encoding="utf-8")
        self.transcripts.write_text(json.dumps({"transcripts": [{
            "videoId": "abcdefghijk", "method": "old", "segments": [{"text": "old"}],
        }]}), encoding="utf-8")
        self.challenges.write_text(json.dumps([{
            "challengeId": "CH000013", "roughText": "old rough", "challengeText": "human text",
            "source": "Chess Simp", "sourceUrl": "https://www.youtube.com/watch?v=abcdefghijk",
            "sourceVideoId": "abcdefghijk", "reviewStatus": "included", "isValidated": True,
        }]), encoding="utf-8")

    def tearDown(self):
        self.temp.cleanup()

    def test_targeted_edit_works_for_processed_record_and_validates_values(self):
        changed = update_challenge_fields(self.challenges, "CH000013", reviewStatus="excluded")
        self.assertEqual(changed["reviewStatus"], "excluded")
        with self.assertRaises(ValueError):
            update_challenge_fields(self.challenges, "CH000013", reviewStatus="maybe")
        with self.assertRaises(Exception):
            load_challenge_context(self.challenges, self.sources, self.transcripts, "13")

    def test_oversight_review_selects_only_flagged_and_can_resolve(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = True
        records.append({
            "challengeId": "CH000014", "roughText": "not flagged",
            "sourceVideoId": "abcdefghijk", "reviewStatus": "excluded",
        })
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        output = []
        completed = review_oversight_challenges(
            self.challenges, self.sources, self.transcripts,
            input_func=lambda _prompt: "", report=output.append)
        saved = json.loads(self.challenges.read_text())
        self.assertEqual(completed, 1)
        self.assertFalse(saved[0]["needsOversight"])
        self.assertNotIn("needsOversight", saved[1])
        self.assertNotIn("CH000014", "\n".join(output))

    def test_oversight_review_recognizes_imported_oversight_proposal(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = False
        records[0]["aiCleanupProposal"] = {
            "proposedText": "Possible cleanup", "decision": "oversight",
            "reason": "meaning is unclear", "sourceFile": "cleanup.csv",
        }
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        output = []
        review_oversight_challenges(
            self.challenges, self.sources, self.transcripts,
            input_func=lambda _prompt: "6", report=output.append)
        rendered = "\n".join(output)
        self.assertIn("CH000013", rendered)
        self.assertIn("Possible cleanup", rendered)
        self.assertIn("meaning is unclear", rendered)

    def test_resolving_imported_oversight_consumes_proposal_as_pending_draft(self):
        records = json.loads(self.challenges.read_text())
        records[0].update(
            challengeText=None, reviewStatus="pending", isValidated=False,
            needsOversight=False,
            aiCleanupProposal={"proposedText": "Possible cleanup", "decision": "oversight",
                               "reason": "meaning is unclear", "sourceFile": "cleanup.csv"},
        )
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        review_oversight_challenges(
            self.challenges, self.sources, self.transcripts,
            input_func=lambda _prompt: "", report=lambda _message: None)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(saved["challengeText"], "Possible cleanup")
        self.assertEqual(saved["reviewStatus"], "pending")
        self.assertFalse(saved["isValidated"])
        self.assertFalse(saved["needsOversight"])
        self.assertIsNone(saved["aiCleanupProposal"])

    def test_oversight_regeneration_uses_sixty_seconds_and_preserves_human_fields(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = True
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        answers = iter(["1", "5"])
        backend = FakeBackend()
        review_oversight_challenges(
            self.challenges, self.sources, self.transcripts,
            input_func=lambda _prompt: next(answers), report=lambda _message: None,
            whisper_backend=backend)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(backend.seconds, [60.0])
        self.assertEqual(saved["roughText"], "new challenge more context")
        self.assertEqual(saved["challengeText"], "human text")
        self.assertEqual(saved["reviewStatus"], "included")
        self.assertFalse(saved["needsOversight"])

    def test_oversight_caption_regeneration_is_always_available(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = True
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        answers = iter(["3", ""])
        backend = FakeBackend()
        review_oversight_challenges(
            self.challenges, self.sources, self.transcripts,
            input_func=lambda _prompt: next(answers), report=lambda _message: None,
            caption_backend=backend)
        self.assertEqual(backend.seconds, [60.0])

    def test_oversight_combines_text_and_status_editing_and_highlights_main_actions(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = True
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        answers = iter(["2", "revised challenge", "2", ""])
        output = []
        with patch(
            "data_collection.pipeline.challenge_editor.primary",
            side_effect=lambda value: f"<PRIMARY>{value}</PRIMARY>",
        ):
            review_oversight_challenges(
                self.challenges, self.sources, self.transcripts,
                input_func=lambda _prompt: next(answers), report=output.append)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(saved["challengeText"], "revised challenge")
        self.assertEqual(saved["reviewStatus"], "excluded")
        self.assertTrue(saved["isValidated"])
        self.assertFalse(saved["needsOversight"])
        rendered = "\n".join(output)
        for option in ("1.", "2.", "5."):
            self.assertIn(f"<PRIMARY>{option}", rendered)

    def test_oversight_opens_source_and_returns_to_same_flagged_challenge(self):
        records = json.loads(self.challenges.read_text())
        records[0]["needsOversight"] = True
        self.challenges.write_text(json.dumps(records), encoding="utf-8")
        answers = iter(["4", "6"])
        output = []
        with patch("data_collection.pipeline.challenge_editor.open_source_video") as opener:
            completed = review_oversight_challenges(
                self.challenges, self.sources, self.transcripts,
                input_func=lambda _prompt: next(answers), report=output.append)
        opener.assert_called_once_with(records[0]["sourceUrl"], report=output.append)
        saved = json.loads(self.challenges.read_text())[0]
        self.assertEqual(completed, 1)
        self.assertTrue(saved["needsOversight"])
        self.assertEqual(saved["reviewStatus"], "included")
        self.assertEqual("\n".join(output).count("Oversight [1/1] CH000013"), 2)

    def test_open_source_video_prefers_chrome_and_prints_url(self):
        calls = []

        class BrowserError(Exception):
            pass

        class Chrome:
            def open(self, url, new):
                calls.append(("chrome", url, new))
                return True

        class Browsers:
            Error = BrowserError

            def get(self, name):
                calls.append(("get", name))
                return Chrome()

            def open(self, url, new):
                calls.append(("default", url, new))
                return True

        output = []
        url = "https://www.youtube.com/watch?v=abcdefghijk"
        self.assertTrue(open_source_video(url, report=output.append, browser_module=Browsers()))
        self.assertEqual(output, [f"Source URL: {url}"])
        self.assertEqual(calls, [("get", "google-chrome"), ("chrome", url, 2)])

    def test_open_source_video_falls_back_to_default_browser(self):
        calls = []

        class BrowserError(Exception):
            pass

        class Browsers:
            Error = BrowserError

            def get(self, name):
                calls.append(("get", name))
                raise BrowserError

            def open(self, url, new):
                calls.append(("default", url, new))
                return True

        url = "https://www.youtube.com/watch?v=abcdefghijk"
        with patch("data_collection.pipeline.challenge_editor._find_chrome_executable", return_value=None):
            self.assertTrue(open_source_video(url, report=lambda _message: None,
                                              browser_module=Browsers()))
        self.assertEqual(calls[-1], ("default", url, 2))

    def test_short_whisper_regeneration_preserves_human_review(self):
        backend = FakeBackend()
        regenerate_challenge_transcript(
            self.challenges, self.sources, self.transcripts, "CH000013",
            method="whisper", first_segment_only=True, whisper_backend=backend)
        self.assertEqual(backend.seconds, [20.0])
        transcript = json.loads(self.transcripts.read_text())["transcripts"][0]
        self.assertEqual(
            [segment["text"] for segment in transcript["segments"]],
            ["new challenge", "more context"],
        )
        challenge = json.loads(self.challenges.read_text())[0]
        self.assertEqual(challenge["roughText"], "new challenge more context")
        self.assertEqual(challenge["challengeText"], "human text")
        self.assertEqual(challenge["reviewStatus"], "included")
        self.assertTrue(challenge["isValidated"])

    def test_sixty_second_regeneration_keeps_all_segments(self):
        backend = FakeBackend()
        regenerate_challenge_transcript(
            self.challenges, self.sources, self.transcripts, "CH000013",
            method="whisper", first_segment_only=False, whisper_backend=backend)
        self.assertEqual(backend.seconds, [60.0])
        self.assertEqual(json.loads(self.challenges.read_text())[0]["roughText"],
                         "new challenge more context")

    def test_caption_regeneration_supports_sixty_second_context(self):
        backend = FakeBackend()
        regenerate_challenge_transcript(
            self.challenges, self.sources, self.transcripts, "CH000013",
            method="captions", first_segment_only=False, caption_backend=backend)
        self.assertEqual(backend.seconds, [60.0])
        transcript = json.loads(self.transcripts.read_text())["transcripts"][0]
        self.assertEqual(len(transcript["segments"]), 2)

    def test_failed_regeneration_preserves_old_transcript_and_challenge(self):
        transcript_before = self.transcripts.read_bytes()
        challenge_before = self.challenges.read_bytes()
        with self.assertRaises(TranscriptAcquisitionError):
            regenerate_challenge_transcript(
                self.challenges, self.sources, self.transcripts, "CH000013",
                method="whisper", first_segment_only=True, whisper_backend=FakeBackend(fail=True))
        self.assertEqual(self.transcripts.read_bytes(), transcript_before)
        self.assertEqual(self.challenges.read_bytes(), challenge_before)


if __name__ == "__main__":
    unittest.main()
