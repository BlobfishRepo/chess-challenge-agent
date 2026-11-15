"""Import and interactively verify externally prepared challenge cleanups."""

from __future__ import annotations

import csv
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .challenge_editor import CHALLENGE_ID_PATTERN, update_challenge_fields
from .transcript_pipeline.storage import DataFormatError, atomic_write_json, read_json
from ..terminal import heading, success, warning

AI_CLEANUP_FIELD = "aiCleanupProposal"
CSV_COLUMNS = ("challenge_id", "proposed_text", "decision", "reason")
VALID_DECISIONS = {"include", "exclude", "oversight"}


@dataclass
class ImportSummary:
    files: int = 0
    rows: int = 0
    imported: int = 0
    updated: int = 0
    unchanged: int = 0
    protected: int = 0
    invalid: int = 0
    removed_files: int = 0
    retained_files: int = 0


def _read_csv(path: Path) -> list[dict[str, str]]:
    try:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != list(CSV_COLUMNS):
                raise DataFormatError(
                    f"{path.name}: header must be exactly {', '.join(CSV_COLUMNS)}")
            return [{key: value or "" for key, value in row.items()} for row in reader]
    except UnicodeDecodeError as error:
        raise DataFormatError(f"{path.name}: CSV must be UTF-8") from error
    except csv.Error as error:
        raise DataFormatError(f"{path.name}: malformed CSV: {error}") from error


def import_ai_cleanup_csvs(challenge_path: Path, inbox_path: Path, *,
                           report: Any = print) -> ImportSummary:
    """Attach pending proposals without changing existing review decisions."""
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    by_id = {row.get("challengeId"): row for row in challenges if isinstance(row, dict)}
    summary = ImportSummary()
    candidates: list[tuple[Path, int, dict[str, str]]] = []
    csv_paths = sorted((path for path in inbox_path.iterdir()
                        if path.is_file() and path.suffix.lower() == ".csv"),
                       key=lambda item: item.name.casefold())
    invalid_files: set[Path] = set()
    for path in csv_paths:
        summary.files += 1
        try:
            rows = _read_csv(path)
        except DataFormatError as error:
            summary.invalid += 1
            invalid_files.add(path)
            report(f"{warning('[WARN]')} {error}")
            continue
        summary.rows += len(rows)
        candidates.extend((path, number, row) for number, row in enumerate(rows, 2))

    counts: dict[str, int] = {}
    for _path, _number, row in candidates:
        challenge_id = row["challenge_id"].strip().upper()
        counts[challenge_id] = counts.get(challenge_id, 0) + 1

    changed = False
    for path, number, row in candidates:
        challenge_id = row["challenge_id"].strip().upper()
        decision = row["decision"].strip().lower()
        proposed_text = row["proposed_text"].strip()
        reason = row["reason"].strip()
        error = None
        if not CHALLENGE_ID_PATTERN.fullmatch(challenge_id):
            error = "invalid challenge_id"
        elif challenge_id not in by_id:
            error = "unknown challenge_id"
        elif counts[challenge_id] > 1:
            error = "duplicate challenge_id in import batch"
        elif decision not in VALID_DECISIONS:
            error = "decision must be include, exclude, or oversight"
        elif decision == "include" and not proposed_text:
            error = "include proposals require proposed_text"
        if error:
            summary.invalid += 1
            invalid_files.add(path)
            report(f"{warning('[WARN]')} {path.name}:{number} {challenge_id or '(blank)'}: {error}; skipped")
            continue

        challenge = by_id[challenge_id]
        if challenge.get("isValidated") is True or challenge.get("reviewStatus") == "excluded":
            summary.protected += 1
            report(f"{warning('[SKIP]')} {challenge_id}: existing validated/excluded decision preserved")
            continue
        proposal = {"proposedText": proposed_text, "decision": decision,
                    "reason": reason, "sourceFile": path.name}
        current = challenge.get(AI_CLEANUP_FIELD)
        if current == proposal:
            summary.unchanged += 1
            continue
        challenge[AI_CLEANUP_FIELD] = proposal
        if decision == "oversight":
            # Route the still-pending proposal into the existing oversight
            # category without accepting its text or validating the challenge.
            challenge["needsOversight"] = True
        if current is None:
            summary.imported += 1
        else:
            summary.updated += 1
        changed = True
    if changed:
        atomic_write_json(challenge_path, challenges)
    # Match the source-import inbox contract: consume a file only after all of
    # its rows are valid and the challenge dataset has been saved successfully.
    for path in csv_paths:
        if path in invalid_files:
            summary.retained_files += 1
            continue
        try:
            path.unlink()
            summary.removed_files += 1
        except OSError as error:
            summary.retained_files += 1
            report(f"{warning('[WARN]')} Could not remove imported {path.name}: {error}")
    return summary


def review_imported_ai_cleanups(challenge_path: Path, *,
                                input_func: Callable[[str], str] = input,
                                report: Any = print, width: int = 88) -> int:
    """Review pending imported proposals and apply only explicit decisions."""
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")
    pending = [row for row in challenges if isinstance(row, dict)
               and isinstance(row.get(AI_CLEANUP_FIELD), dict)]
    if not pending:
        report(f"{success('[OK]')} No imported AI cleanups await review.")
        return 0
    completed = 0
    for position, challenge in enumerate(pending, 1):
        proposal = challenge[AI_CLEANUP_FIELD]
        challenge_id = challenge.get("challengeId", "(unknown)")
        report("")
        report(heading(f"AI cleanup review [{position}/{len(pending)}] {challenge_id}"))
        report("Original rough transcript:\n" + textwrap.fill(str(challenge.get("roughText") or "(none)"), width))
        report("\nProposed cleaned challenge text:\n" + textwrap.fill(
            str(proposal.get("proposedText") or "(blank)"), width))
        report(f"\nProposed review status: {proposal.get('decision')}"
               f"\nReason: {proposal.get('reason') or '(none)'}")
        report("\n1. Verify proposal and continue (Enter)\n"
               "2. Edit proposal and verify\n"
               "3. Flag for oversight\n"
               "4. Skip for now\n"
               "5. Stop review")
        try:
            choice = input_func("Select an operation: ").strip()
        except (EOFError, KeyboardInterrupt):
            choice = "5"
        if choice == "":
            choice = "1"
        if choice == "5":
            report("Review stopped. Previously verified changes are saved.")
            break
        if choice == "4":
            continue
        if choice == "3":
            update_challenge_fields(challenge_path, challenge_id,
                                    challengeText=str(proposal.get("proposedText") or "").strip() or None,
                                    needsOversight=True, aiCleanupProposal=None)
            completed += 1
            continue
        if choice not in {"1", "2"}:
            report(warning("Choose an available operation; this proposal was skipped."))
            continue
        text = str(proposal.get("proposedText") or "").strip()
        decision = str(proposal.get("decision") or "").strip()
        if choice == "2":
            text = input_func("Cleaned challenge text: ").strip()
            decision = input_func("Decision (include/exclude/oversight): ").strip().lower()
            if decision not in VALID_DECISIONS or (decision == "include" and not text):
                report(warning("Invalid decision or blank included text; no changes were saved."))
                continue
        if decision == "oversight":
            update_challenge_fields(challenge_path, challenge_id,
                                    challengeText=text or None, needsOversight=True,
                                    aiCleanupProposal=None)
        else:
            status = "included" if decision == "include" else "excluded"
            update_challenge_fields(
                challenge_path, challenge_id, challengeText=text or None,
                reviewStatus=status, isValidated=status == "included" or bool(text),
                needsOversight=False, aiCleanupProposal=None)
        completed += 1
        report(f"{success('[OK]')} Applied reviewed proposal for {challenge_id}.")
    return completed
