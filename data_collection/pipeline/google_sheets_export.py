"""One-way synchronization of the canonical challenge JSON to Google Sheets."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .transcript_pipeline.storage import DataFormatError, read_json

SHEETS_SCOPE = "https://www.googleapis.com/auth/spreadsheets"
HEADERS = [
    "Challenge ID",
    "Challenge Text",
    "Review Status",
    "Validated",
    "Source",
    "Source URL",
]
CHALLENGE_ID_PATTERN = re.compile(r"^CH(\d+)$")


class SheetsExportError(RuntimeError):
    pass


@dataclass(frozen=True)
class SheetsExportConfig:
    spreadsheet_id: str
    credentials_path: Path
    worksheet_title: str = "Challenges"


@dataclass(frozen=True)
class SheetsExportSummary:
    records_exported: int
    worksheet_title: str


def load_export_config(
    config_path: Path | None = None,
    *,
    environment: Mapping[str, str] | None = None,
) -> SheetsExportConfig:
    if environment is None:
        environment = os.environ
    config_path = config_path or Path(__file__).resolve().parents[1] / "google_sheets.local.json"
    local: dict[str, Any] = {}
    if config_path.exists():
        try:
            local = json.loads(config_path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError) as error:
            raise SheetsExportError(f"invalid Google Sheets config {config_path}: {error}") from error
        if not isinstance(local, dict):
            raise SheetsExportError(f"Google Sheets config must be a JSON object: {config_path}")

    spreadsheet_id = environment.get("CHESS_SHEETS_SPREADSHEET_ID") or local.get("spreadsheetId")
    credentials_value = environment.get("GOOGLE_APPLICATION_CREDENTIALS") or local.get("credentialsPath")
    worksheet_title = environment.get("CHESS_SHEETS_WORKSHEET") or local.get("worksheetTitle", "Challenges")

    if not isinstance(spreadsheet_id, str) or not spreadsheet_id.strip():
        raise SheetsExportError(
            "missing spreadsheet ID; set CHESS_SHEETS_SPREADSHEET_ID or spreadsheetId in "
            f"{config_path}"
        )
    if not isinstance(credentials_value, str) or not credentials_value.strip():
        raise SheetsExportError(
            "missing credentials path; set GOOGLE_APPLICATION_CREDENTIALS or credentialsPath in "
            f"{config_path}"
        )
    if not isinstance(worksheet_title, str) or not worksheet_title.strip():
        raise SheetsExportError("worksheet title must be a non-empty string")

    credentials_path = Path(credentials_value).expanduser()
    if not credentials_path.is_absolute():
        credentials_path = (config_path.parent / credentials_path).resolve()
    if not credentials_path.is_file():
        raise SheetsExportError(f"service-account credentials file not found: {credentials_path}")

    return SheetsExportConfig(
        spreadsheet_id=spreadsheet_id.strip(),
        credentials_path=credentials_path,
        worksheet_title=worksheet_title.strip(),
    )


def build_export_rows(challenge_path: Path) -> list[list[Any]]:
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")

    indexed: list[tuple[int, dict[str, Any]]] = []
    for index, challenge in enumerate(challenges):
        if not isinstance(challenge, dict):
            raise DataFormatError(f"challenge record {index} is not a JSON object")
        indexed.append((index, challenge))
    indexed.sort(key=lambda item: _challenge_sort_key(item[1], item[0]))

    rows: list[list[Any]] = [HEADERS.copy()]
    for _, challenge in indexed:
        rows.append(
            [
                _cell_text(challenge.get("challengeId")),
                _cell_text(challenge.get("challengeText")),
                _cell_text(challenge.get("reviewStatus") or "pending"),
                bool(challenge.get("isValidated", False)),
                _cell_text(challenge.get("source")),
                _cell_text(challenge.get("sourceUrl")),
            ]
        )
    return rows


def export_challenges_to_sheets(
    challenge_path: Path,
    config: SheetsExportConfig,
    *,
    service: Any | None = None,
) -> SheetsExportSummary:
    rows = build_export_rows(challenge_path)
    sheets_service = service or _build_service(config.credentials_path)
    try:
        sheet_id = _ensure_worksheet(
            sheets_service,
            config.spreadsheet_id,
            config.worksheet_title,
        )
        quoted_title = _quote_sheet_title(config.worksheet_title)
        values = sheets_service.spreadsheets().values()
        values.clear(
            spreadsheetId=config.spreadsheet_id,
            range=f"{quoted_title}!A:F",
            body={},
        ).execute()
        values.update(
            spreadsheetId=config.spreadsheet_id,
            range=f"{quoted_title}!A1",
            valueInputOption="RAW",
            body={"majorDimension": "ROWS", "values": rows},
        ).execute()
        _format_header(sheets_service, config.spreadsheet_id, sheet_id)
    except SheetsExportError:
        raise
    except Exception as error:
        raise SheetsExportError(f"Google Sheets export failed: {error}") from error

    return SheetsExportSummary(
        records_exported=len(rows) - 1,
        worksheet_title=config.worksheet_title,
    )


def _build_service(credentials_path: Path) -> Any:
    try:
        from google.oauth2.service_account import Credentials
        from googleapiclient.discovery import build
    except ImportError as error:
        raise SheetsExportError(
            "Google API libraries are not installed; run "
            "pip install -r data_collection/requirements.txt"
        ) from error

    try:
        credentials = Credentials.from_service_account_file(
            str(credentials_path),
            scopes=[SHEETS_SCOPE],
        )
        return build("sheets", "v4", credentials=credentials, cache_discovery=False)
    except Exception as error:
        raise SheetsExportError(f"could not initialize Google Sheets client: {error}") from error


def _ensure_worksheet(service: Any, spreadsheet_id: str, title: str) -> int:
    metadata = service.spreadsheets().get(
        spreadsheetId=spreadsheet_id,
        fields="sheets.properties(sheetId,title)",
    ).execute()
    for sheet in metadata.get("sheets", []):
        properties = sheet.get("properties", {})
        if properties.get("title") == title:
            return int(properties["sheetId"])

    response = service.spreadsheets().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={"requests": [{"addSheet": {"properties": {"title": title}}}]},
    ).execute()
    try:
        return int(response["replies"][0]["addSheet"]["properties"]["sheetId"])
    except (KeyError, IndexError, TypeError, ValueError) as error:
        raise SheetsExportError(f"Google Sheets did not return the new worksheet ID for {title!r}") from error


def _format_header(service: Any, spreadsheet_id: str, sheet_id: int) -> None:
    service.spreadsheets().batchUpdate(
        spreadsheetId=spreadsheet_id,
        body={
            "requests": [
                {
                    "updateSheetProperties": {
                        "properties": {"sheetId": sheet_id, "gridProperties": {"frozenRowCount": 1}},
                        "fields": "gridProperties.frozenRowCount",
                    }
                },
                {
                    "repeatCell": {
                        "range": {
                            "sheetId": sheet_id,
                            "startRowIndex": 0,
                            "endRowIndex": 1,
                            "startColumnIndex": 0,
                            "endColumnIndex": len(HEADERS),
                        },
                        "cell": {"userEnteredFormat": {"textFormat": {"bold": True}}},
                        "fields": "userEnteredFormat.textFormat.bold",
                    }
                },
            ]
        },
    ).execute()


def _challenge_sort_key(challenge: dict[str, Any], original_index: int) -> tuple[Any, ...]:
    challenge_id = _cell_text(challenge.get("challengeId"))
    match = CHALLENGE_ID_PATTERN.fullmatch(challenge_id)
    if match:
        return (0, int(match.group(1)), challenge_id, original_index)
    return (1, challenge_id, original_index)


def _cell_text(value: Any) -> str:
    return "" if value is None else str(value)


def _quote_sheet_title(title: str) -> str:
    return "'" + title.replace("'", "''") + "'"
