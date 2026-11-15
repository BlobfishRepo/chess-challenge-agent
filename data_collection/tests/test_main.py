from __future__ import annotations

import unittest
import os
from unittest.mock import patch

from data_collection import main
from data_collection.settings import CollectionSettings
from data_collection.terminal import BOLD_GREEN, MUTED, RESET


class InteractiveStream:
    def isatty(self):
        return True


class MainPipelineTests(unittest.TestCase):
    def test_main_menu_mutes_completed_import_and_highlights_primary_actions(self):
        with patch.dict(os.environ, {}, clear=True):
            menu = main.format_main_menu(stream=InteractiveStream())
        self.assertIn(f"{MUTED}1. Import collected sources (DONE){RESET}", menu)
        for label in ("1. Import collected sources", "2. Acquire transcripts",
                      "3. Extract rough challenges", "4. Export known video IDs for extension"):
            self.assertIn(f"{MUTED}{label} (DONE){RESET}", menu)
        for label in ("5. Review/clean challenges", "8. Export to Google Sheets"):
            self.assertIn(f"{BOLD_GREEN}{label}{RESET}", menu)
        self.assertIn("6. Clean up challenge category", menu)
        self.assertIn(f"{BOLD_GREEN}15. Import AI-reviewed challenge CSV{RESET}", menu)

    def test_acquisition_uses_local_caption_and_limit_settings(self):
        with (
            patch.object(main, "load_settings", return_value=CollectionSettings(True, 7)),
            patch.object(main, "AudioWhisperBackend"),
            patch.object(main, "YouTubeCaptionBackend"),
            patch.object(main, "process_source_cycles") as process,
        ):
            process.return_value.failed = 0
            process.return_value.malformed = 0
            process.return_value.processed = 0
            process.return_value.skipped = 0
            process.return_value.excluded = 0
            main.run_acquisition()
        self.assertTrue(process.call_args.kwargs["allow_captions"])
        self.assertEqual(process.call_args.kwargs["max_caption_requests"], 7)
        self.assertEqual(process.call_args.kwargs["cycles"], -1)

    def test_data_collection_pipeline_runs_only_automatic_stages(self):
        calls = []
        with (
            patch.object(main, "run_import", side_effect=lambda: calls.append("import")),
            patch.object(main, "run_acquisition", side_effect=lambda: calls.append("acquire")),
            patch.object(main, "run_extraction", side_effect=lambda: calls.append("extract")),
            patch.object(main, "run_review", side_effect=lambda: calls.append("review")),
            patch.object(main, "run_export", side_effect=lambda: calls.append("export")),
        ):
            main.run_data_collection_pipeline()
        self.assertEqual(calls, ["import", "acquire", "extract"])

    def test_full_pipeline_adds_review_and_export(self):
        calls = []
        with (
            patch.object(
                main,
                "run_data_collection_pipeline",
                side_effect=lambda: calls.append("collect"),
            ),
            patch.object(main, "run_review", side_effect=lambda: calls.append("review")),
            patch.object(main, "run_export", side_effect=lambda: calls.append("export")),
        ):
            main.run_pipeline()
        self.assertEqual(calls, ["collect", "review", "export"])


if __name__ == "__main__":
    unittest.main()
