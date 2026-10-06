from __future__ import annotations

import unittest
from unittest.mock import patch

from data_collection import main
from data_collection.settings import CollectionSettings


class MainPipelineTests(unittest.TestCase):
    def test_acquisition_uses_local_caption_and_limit_settings(self):
        with (
            patch.object(main, "load_settings", return_value=CollectionSettings(True, 7)),
            patch.object(main, "AudioWhisperBackend"),
            patch.object(main, "YouTubeCaptionBackend"),
            patch.object(main, "process_sources") as process,
        ):
            process.return_value.failed = 0
            process.return_value.malformed = 0
            process.return_value.processed = 0
            process.return_value.skipped = 0
            process.return_value.excluded = 0
            main.run_acquisition()
        self.assertTrue(process.call_args.kwargs["allow_captions"])
        self.assertEqual(process.call_args.kwargs["max_caption_requests"], 7)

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
