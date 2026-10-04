from __future__ import annotations

import unittest
from unittest.mock import patch

from data_collection import main


class MainPipelineTests(unittest.TestCase):
    def test_data_collection_pipeline_runs_only_phases_one_through_three(self):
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
