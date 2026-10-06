from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from data_collection.pipeline.google_sheets_export import (
    HEADERS,
    SheetsExportConfig,
    build_export_rows,
    export_challenges_to_sheets,
    load_export_config,
)


class FakeRequest:
    def __init__(self, response):
        self.response = response

    def execute(self):
        return self.response


class FakeValues:
    def __init__(self, owner):
        self.owner = owner

    def clear(self, **kwargs):
        self.owner.clear_calls.append(kwargs)
        return FakeRequest({})

    def update(self, **kwargs):
        self.owner.update_calls.append(kwargs)
        return FakeRequest({"updatedRows": len(kwargs["body"]["values"])})


class FakeSpreadsheets:
    def __init__(self, sheets):
        self.sheets = sheets
        self.clear_calls = []
        self.update_calls = []
        self.batch_calls = []

    def get(self, **_kwargs):
        return FakeRequest(
            {
                "sheets": [
                    {"properties": {"sheetId": sheet_id, "title": title}}
                    for title, sheet_id in self.sheets.items()
                ]
            }
        )

    def values(self):
        return FakeValues(self)

    def batchUpdate(self, **kwargs):
        self.batch_calls.append(kwargs)
        request = kwargs["body"]["requests"][0]
        if "addSheet" in request:
            title = request["addSheet"]["properties"]["title"]
            self.sheets[title] = 42
            return FakeRequest({"replies": [{"addSheet": {"properties": {"sheetId": 42}}}]})
        return FakeRequest({})


class FakeService:
    def __init__(self, sheets=None):
        self.resource = FakeSpreadsheets(sheets or {})

    def spreadsheets(self):
        return self.resource


class GoogleSheetsExportTests(unittest.TestCase):
    def test_build_rows_sorts_ids_defaults_pending_and_omits_rough_text(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "challenges.json"
            path.write_text(
                json.dumps(
                    [
                        {
                            "challengeId": "CH000010",
                            "roughText": "must not export",
                            "challengeText": None,
                            "isValidated": False,
                            "source": "Chess Simp",
                            "sourceUrl": "url10",
                        },
                        {
                            "challengeId": "CH000002",
                            "roughText": "also omitted",
                            "challengeText": "Clean text",
                            "reviewStatus": "included",
                            "isValidated": True,
                            "source": "Chess Simp",
                            "sourceUrl": "url2",
                        },
                    ]
                ),
                encoding="utf-8",
            )
            rows = build_export_rows(path)
            self.assertEqual(rows[0], HEADERS)
            self.assertEqual(HEADERS, ["Challenge ID", "Challenge Text", "Review Status", "Source", "Source URL"])
            self.assertEqual(rows[1], ["CH000002", "Clean text", "included", "Chess Simp", "url2"])
            self.assertEqual(rows[2], ["CH000010", "", "pending", "Chess Simp", "url10"])
            self.assertNotIn("must not export", str(rows))

    def test_export_clears_then_replaces_existing_worksheet_and_formats_header(self):
        with tempfile.TemporaryDirectory() as directory:
            challenge_path = Path(directory) / "challenges.json"
            challenge_path.write_text(
                json.dumps([{"challengeId": "CH000001", "reviewStatus": "excluded"}]),
                encoding="utf-8",
            )
            credentials = Path(directory) / "key.json"
            credentials.write_text("{}", encoding="utf-8")
            config = SheetsExportConfig("spreadsheet", credentials, "Challenges")
            service = FakeService({"Challenges": 7})

            summary = export_challenges_to_sheets(challenge_path, config, service=service)

            self.assertEqual(summary.records_exported, 1)
            self.assertEqual(service.resource.clear_calls[0]["range"], "'Challenges'!A:F")
            self.assertEqual(service.resource.update_calls[0]["range"], "'Challenges'!A1")
            self.assertEqual(service.resource.update_calls[0]["valueInputOption"], "RAW")
            format_requests = service.resource.batch_calls[-1]["body"]["requests"]
            self.assertEqual(format_requests[0]["updateSheetProperties"]["properties"]["gridProperties"]["frozenRowCount"], 1)

    def test_export_creates_missing_worksheet(self):
        with tempfile.TemporaryDirectory() as directory:
            challenge_path = Path(directory) / "challenges.json"
            challenge_path.write_text("[]", encoding="utf-8")
            credentials = Path(directory) / "key.json"
            credentials.write_text("{}", encoding="utf-8")
            service = FakeService()
            export_challenges_to_sheets(
                challenge_path,
                SheetsExportConfig("spreadsheet", credentials, "Review View"),
                service=service,
            )
            self.assertEqual(service.resource.sheets["Review View"], 42)

    def test_local_config_resolves_relative_credentials_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            credentials = root / "credentials" / "service.json"
            credentials.parent.mkdir()
            credentials.write_text("{}", encoding="utf-8")
            config_path = root / "google_sheets.local.json"
            config_path.write_text(
                json.dumps(
                    {
                        "spreadsheetId": "sheet-id",
                        "credentialsPath": "credentials/service.json",
                        "worksheetTitle": "Dataset",
                    }
                ),
                encoding="utf-8",
            )
            config = load_export_config(config_path, environment={})
            self.assertEqual(config.spreadsheet_id, "sheet-id")
            self.assertEqual(config.credentials_path, credentials.resolve())
            self.assertEqual(config.worksheet_title, "Dataset")


if __name__ == "__main__":
    unittest.main()
