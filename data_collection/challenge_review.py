"""Interactive, human-only cleanup and review of rough challenges."""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from .transcript_pipeline.storage import DataFormatError, atomic_write_json, read_json
from .terminal import heading, muted, success, warning

VALID_REVIEW_STATUSES = {"pending", "included", "excluded"}


@dataclass
class ReviewSummary:
    included: int = 0
    excluded: int = 0
    pending: int = 0
    malformed: int = 0
    quit_early: bool = False


def review_pending_challenges(
    challenge_path: Path,
    *,
    input_func: Callable[[str], str] = input,
    report: Any = print,
    width: int = 88,
) -> ReviewSummary:
    challenges = read_json(challenge_path)
    if not isinstance(challenges, list):
        raise DataFormatError("challenge JSON must be a list of records")

    summary = ReviewSummary()
    pending_records: list[dict[str, Any]] = []
    for index, challenge in enumerate(challenges):
        if not isinstance(challenge, dict):
            summary.malformed += 1
            report(f"{warning('[WARN]')} challenge record {index}: malformed: record is not an object")
            continue
        status = challenge.get("reviewStatus", "pending")
        if status not in VALID_REVIEW_STATUSES:
            summary.malformed += 1
            report(f"{warning('[WARN]')} {challenge.get('challengeId', f'record {index}')}: malformed reviewStatus {status!r}; skipped")
            continue
        if status == "pending":
            pending_records.append(challenge)

    if not pending_records:
        report(f"{success('[OK]')} No pending challenges to review.")
        return summary

    report(heading(f"Pending challenges: {len(pending_records)}"))
    report(muted("Enter :quit for challenge text or q for status to stop safely."))

    for position, challenge in enumerate(pending_records, start=1):
        challenge_id = challenge.get("challengeId")
        rough_text = challenge.get("roughText")
        source_url = challenge.get("sourceUrl")
        if not isinstance(challenge_id, str) or not isinstance(rough_text, str):
            summary.malformed += 1
            report(f"{warning('[WARN]')} challenge record {position}: malformed: missing challengeId or roughText; skipped")
            continue

        report("")
        report("=" * min(width, 88))
        report(heading(f"[{position}/{len(pending_records)}] {challenge_id}"))
        report("Rough transcript:")
        report(textwrap.fill(rough_text, width=max(width, 20)))
        report(f"Source: {source_url or '(unavailable)'}")

        try:
            cleaned_input = input_func("Cleaned challenge text (:quit to stop): ")
        except (EOFError, KeyboardInterrupt):
            summary.quit_early = True
            report("\nReview stopped. Previously completed reviews are saved.")
            break
        if cleaned_input.strip().lower() == ":quit":
            summary.quit_early = True
            report("Review stopped. Previously completed reviews are saved.")
            break
        cleaned_text = cleaned_input.strip()

        status_choice = _prompt_status(input_func, report)
        if status_choice is None:
            summary.quit_early = True
            report("Review stopped. Previously completed reviews are saved.")
            break
        if status_choice == "included" and not cleaned_text:
            report(f"{warning('[WARN]')} Included challenges require non-blank cleaned text; this challenge remains pending.")
            challenge["challengeText"] = None
            challenge["reviewStatus"] = "pending"
            challenge["isValidated"] = False
            atomic_write_json(challenge_path, challenges)
            summary.pending += 1
            continue

        challenge["challengeText"] = cleaned_text or None
        challenge["reviewStatus"] = status_choice
        if status_choice == "included":
            challenge["isValidated"] = True
            summary.included += 1
        elif status_choice == "excluded":
            challenge["isValidated"] = bool(cleaned_text)
            summary.excluded += 1
        else:
            challenge["isValidated"] = False
            summary.pending += 1

        atomic_write_json(challenge_path, challenges)
        prefix = success("[OK]") if status_choice in {"included", "excluded"} else warning("[PENDING]")
        report(f"{prefix} Saved {challenge_id} as {status_choice}.")

    return summary


def _prompt_status(input_func: Callable[[str], str], report: Any) -> str | None:
    choices = {"1": "included", "2": "excluded", "3": "pending"}
    while True:
        try:
            value = input_func(
                "Review status (Enter/1=included, 2=excluded, 3=pending, q=quit): "
            ).strip().lower()
        except (EOFError, KeyboardInterrupt):
            return None
        if value in {"q", ":quit"}:
            return None
        if value == "":
            return "included"
        if value in choices:
            return choices[value]
        report(warning("Please press Enter for included, or enter 1, 2, 3, or q."))
