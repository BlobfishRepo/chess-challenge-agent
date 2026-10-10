from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.settings import CollectionSettings, SettingsError, load_settings, save_settings


class SettingsTests(unittest.TestCase):
    def test_defaults_disable_captions_and_keep_current_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            settings = load_settings(Path(directory) / "missing.json")
        self.assertFalse(settings.youtubeCaptionFallback)
        self.assertEqual(settings.maxVideosPerTranscriptRun, 25)
        self.assertEqual(settings.transcriptAcquisitionCycles, -1)

    def test_round_trip_enables_captions_and_changes_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            save_settings(CollectionSettings(True, 7), path)
            self.assertEqual(load_settings(path), CollectionSettings(True, 7))

    def test_invalid_maximum_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for value in (0, -1, True, "25"):
                path.write_text(json.dumps({"maxVideosPerTranscriptRun": value}), encoding="utf-8")
                with self.assertRaises(SettingsError):
                    load_settings(path)

    def test_cycles_accept_minus_one_or_positive_integers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "settings.json"
            for value in (-1, 1, 4):
                path.write_text(json.dumps({"transcriptAcquisitionCycles": value}), encoding="utf-8")
                self.assertEqual(load_settings(path).transcriptAcquisitionCycles, value)
            for value in (-2, 0, True, "1"):
                path.write_text(json.dumps({"transcriptAcquisitionCycles": value}), encoding="utf-8")
                with self.assertRaises(SettingsError):
                    load_settings(path)


if __name__ == "__main__":
    unittest.main()
