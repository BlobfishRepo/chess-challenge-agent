#!/usr/bin/env python3
"""Central menu and orchestration for the data-collection pipeline."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.pipeline.challenge_review import review_pending_challenges  # noqa: E402
from data_collection.pipeline.challenge_editor import edit_challenge, review_oversight_challenges  # noqa: E402
from data_collection.pipeline.ai_cleanup import (  # noqa: E402
    import_ai_cleanup_csvs,
    review_imported_ai_cleanups,
)
from data_collection.pipeline.dataset_status import calculate_dataset_status, format_dataset_status  # noqa: E402
from data_collection.pipeline.google_sheets_export import (  # noqa: E402
    SheetsExportError,
    export_challenges_to_sheets,
    load_export_config,
)
from data_collection.pipeline.source_import import export_known_video_ids, import_source_files  # noqa: E402
from data_collection.terminal import error as error_text, heading, muted, primary, success, warning  # noqa: E402
from data_collection.pipeline.transcript_pipeline.backends import (  # noqa: E402
    AudioWhisperBackend,
    TranscriptAcquisitionError,
    YouTubeCaptionBackend,
)
from data_collection.pipeline.transcript_pipeline.pipeline import process_source_cycles  # noqa: E402
from data_collection.pipeline.transcript_pipeline.rough_challenges import (  # noqa: E402
    extract_rough_challenges,
)
from data_collection.pipeline.transcript_pipeline.storage import DataFormatError  # noqa: E402
from data_collection.settings import SettingsError, load_settings, settings_menu  # noqa: E402
from chess_app.registry.bridge import sync_collection_files  # noqa: E402

DATA_DIR = REPOSITORY_ROOT / "data"
INBOX_DIR = REPOSITORY_ROOT / "data_collection" / "inbox"
SOURCES_PATH = DATA_DIR / "sources.json"
TRANSCRIPTS_PATH = DATA_DIR / "raw_transcripts.json"
CHALLENGES_PATH = DATA_DIR / "challenges.json"
KNOWN_VIDEOS_PATH = REPOSITORY_ROOT / "data_collection" / "known_videos.txt"


def run_import() -> None:
    summary = import_source_files(INBOX_DIR, SOURCES_PATH)
    prefix = warning("[WARN]") if summary.failed_files else success("[OK]")
    print(
        f"{prefix} Import summary: files={summary.files_discovered}, imported={summary.files_imported}, "
        f"discovered={summary.sources_discovered}, added={summary.added}, "
        f"duplicates={summary.duplicates}, failed={summary.failed_files}"
    )
    run_known_video_export()


def run_known_video_export() -> None:
    summary = export_known_video_ids(SOURCES_PATH, KNOWN_VIDEOS_PATH)
    print(f"{success('[OK]')} Exported {summary.exported} known video IDs to {summary.output_path}.")


def run_acquisition() -> None:
    settings = load_settings()
    summary = process_source_cycles(
        SOURCES_PATH,
        TRANSCRIPTS_PATH,
        YouTubeCaptionBackend(),
        local_stt_backend=AudioWhisperBackend(),
        allow_captions=settings.youtubeCaptionFallback,
        max_caption_requests=settings.maxVideosPerTranscriptRun,
        cycles=settings.transcriptAcquisitionCycles,
    )
    prefix = warning("[WARN]") if summary.failed or summary.malformed else success("[OK]")
    print(
        f"{prefix} Transcript summary: processed={summary.processed}, skipped={summary.skipped}, "
        f"excluded={summary.excluded}, failed={summary.failed}, malformed={summary.malformed}"
    )


def run_extraction() -> None:
    summary = extract_rough_challenges(TRANSCRIPTS_PATH, SOURCES_PATH, CHALLENGES_PATH)
    prefix = warning("[WARN]") if summary.malformed else success("[OK]")
    print(
        f"{prefix} Extraction summary: created={summary.created}, updated={summary.updated}, "
        f"skipped={summary.skipped}, excluded={summary.excluded}, malformed={summary.malformed}"
    )
    run_registry_sync()


def run_review() -> None:
    summary = review_pending_challenges(CHALLENGES_PATH, source_path=SOURCES_PATH)
    prefix = warning("[WARN]") if summary.malformed or summary.pending else success("[OK]")
    print(
        f"{prefix} Review summary: included={summary.included}, excluded={summary.excluded}, "
        f"pending={summary.pending}, oversight={summary.oversight}, "
        f"removed={summary.removed}, malformed={summary.malformed}"
    )
    run_registry_sync()


def run_challenge_editor() -> None:
    edit_challenge(CHALLENGES_PATH, SOURCES_PATH, TRANSCRIPTS_PATH)
    run_registry_sync()


def run_cleanup_category() -> None:
    print("1. Challenges needing oversight\n2. Imported AI cleanups")
    category = input("Select a cleanup category: ").strip()
    if category == "1":
        review_oversight_challenges(CHALLENGES_PATH, SOURCES_PATH, TRANSCRIPTS_PATH)
    elif category == "2":
        review_imported_ai_cleanups(CHALLENGES_PATH)
    else:
        print(warning("Choose 1 or 2."))
    run_registry_sync()


def run_ai_cleanup_import() -> None:
    summary = import_ai_cleanup_csvs(CHALLENGES_PATH, INBOX_DIR)
    print(f"{success('[OK]')} AI cleanup import: files={summary.files}, rows={summary.rows}, "
          f"imported={summary.imported}, updated={summary.updated}, unchanged={summary.unchanged}, "
          f"protected={summary.protected}, invalid={summary.invalid}, "
          f"removed_files={summary.removed_files}, retained_files={summary.retained_files}.")


def run_registry_sync() -> None:
    report = sync_collection_files(REPOSITORY_ROOT)
    if report.get("skipped"):
        print(f"{warning('[SKIP]')} Registry sync: {report['reason']}.")
        return
    print(f"{success('[OK]')} Registry sync: added={len(report['added'])}, "
          f"text_changed={len(report['text_changed'])}, metadata_changed={len(report['metadata_changed'])}.")


def run_settings() -> None:
    settings_menu()


def run_export() -> None:
    config = load_export_config()
    summary = export_challenges_to_sheets(CHALLENGES_PATH, config)
    print(
        f"{success('[OK]')} Exported {summary.records_exported} challenge records to Google Sheets "
        f"worksheet {summary.worksheet_title!r}."
    )


def run_dataset_status() -> None:
    status = calculate_dataset_status(SOURCES_PATH, TRANSCRIPTS_PATH, CHALLENGES_PATH)
    print(format_dataset_status(status))


def run_data_collection_pipeline() -> None:
    print("\n" + heading("[Phase 1] Importing collected sources"))
    run_import()
    print("\n" + heading("[Phase 2] Acquiring transcripts"))
    run_acquisition()
    print("\n" + heading("[Phase 3] Extracting rough challenges"))
    run_extraction()


def run_pipeline() -> None:
    run_data_collection_pipeline()
    print("\n" + heading("[Phase 4] Reviewing/cleaning challenges"))
    run_review()
    print("\n" + heading("[Phase 5] Exporting to Google Sheets"))
    run_export()


def format_main_menu(*, stream: Any | None = None) -> str:
    """Render the menu with completed/setup and primary actions distinguished."""
    return (
        "\n" + heading("Chess Challenge Data Collection", stream=stream) + "\n\n"
        + muted("1. Import collected sources (DONE)", stream=stream) + "\n"
        + muted("2. Acquire transcripts (DONE)", stream=stream) + "\n"
        + muted("3. Extract rough challenges (DONE)", stream=stream) + "\n"
        + muted("4. Export known video IDs for extension (DONE)", stream=stream) + "\n"
        + primary("5. Review/clean challenges", stream=stream) + "\n"
        + "6. Clean up challenge category\n"
        + "7. Edit a specific challenge\n"
        + primary("8. Export to Google Sheets", stream=stream) + "\n"
        + "9. Show dataset status\n"
        + "10. Settings\n"
        + "11. Run data collection pipeline\n"
        + "12. Run full pipeline\n"
        + "13. Exit\n"
        + "14. Synchronize reviewed challenges to central registry\n"
        + primary("15. Import AI-reviewed challenge CSV", stream=stream)
    )


def main(input_func: Callable[[str], str] = input) -> int:
    actions = {
        "1": run_import,
        "2": run_acquisition,
        "3": run_extraction,
        "4": run_known_video_export,
        "5": run_review,
        "6": run_cleanup_category,
        "7": run_challenge_editor,
        "8": run_export,
        "9": run_dataset_status,
        "10": run_settings,
        "11": run_data_collection_pipeline,
        "12": run_pipeline,
        "14": run_registry_sync,
        "15": run_ai_cleanup_import,
    }
    while True:
        print(format_main_menu())
        try:
            choice = input_func("Select an option: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nExiting.")
            return 0
        if choice == "13":
            print("Exiting.")
            return 0
        action = actions.get(choice)
        if action is None:
            print(warning("Please enter a number from 1 to 15."))
            continue
        try:
            action()
        except (DataFormatError, SettingsError, SheetsExportError, TranscriptAcquisitionError, OSError) as error:
            print(error_text(f"[ERROR] {error}", stream=sys.stderr), file=sys.stderr)


if __name__ == "__main__":
    raise SystemExit(main())
