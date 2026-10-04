from __future__ import annotations

import unittest
from types import SimpleNamespace

from data_collection.pipeline.transcript_pipeline.backends import YouTubeBlockedError, YouTubeCaptionBackend


class FakeTrack:
    def __init__(self, language_code, is_generated, snippets):
        self.language_code = language_code
        self.is_generated = is_generated
        self._snippets = snippets

    def fetch(self):
        return SimpleNamespace(
            language="English",
            language_code=self.language_code,
            is_generated=self.is_generated,
            __iter__=lambda self: iter(self._snippets),
        )


class IterableFetched:
    def __init__(self, language_code, is_generated, snippets):
        self.language = "English"
        self.language_code = language_code
        self.is_generated = is_generated
        self._snippets = snippets

    def __iter__(self):
        return iter(self._snippets)


class WorkingTrack(FakeTrack):
    def fetch(self):
        return IterableFetched(self.language_code, self.is_generated, self._snippets)


class FakeApi:
    def __init__(self, tracks):
        self.tracks = tracks

    def list(self, _video_id):
        return self.tracks


class BackendTests(unittest.TestCase):
    def test_prefers_english_manual_captions_and_limits_by_start_time(self):
        snippets = [
            SimpleNamespace(start=0.0, duration=2.0, text="opening"),
            SimpleNamespace(start=59.5, duration=2.0, text="boundary"),
            SimpleNamespace(start=60.0, duration=1.0, text="excluded"),
        ]
        api = FakeApi(
            [
                WorkingTrack("fr", False, snippets),
                WorkingTrack("en", True, snippets),
                WorkingTrack("en", False, snippets),
            ]
        )
        result = YouTubeCaptionBackend(api).fetch({"videoId": "abcdefghijk"}, 60.0)
        self.assertEqual(result.method, "youtube_manual_captions")
        self.assertEqual([segment["text"] for segment in result.segments], ["opening", "boundary"])

    def test_transcript_library_ip_block_has_run_stopping_error(self):
        class RequestBlocked(Exception):
            pass

        class BlockedApi:
            def list(self, _video_id):
                raise RequestBlocked("YouTube blocked this IP")

        with self.assertRaises(YouTubeBlockedError):
            YouTubeCaptionBackend(BlockedApi()).fetch({"videoId": "abcdefghijk"}, 60.0)


if __name__ == "__main__":
    unittest.main()
