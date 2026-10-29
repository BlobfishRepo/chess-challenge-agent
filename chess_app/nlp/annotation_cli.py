"""Interactive, revision-safe review of realistic Grammar v1.1 annotations."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import shlex
import subprocess
import tempfile
from typing import Callable

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult, text_hash
from chess_app.nlp.dataset import validate_example
from chess_app.nlp.io import read_json

Input = Callable[[str], str]
Output = Callable[[str], None]


def load_annotations(path: Path) -> list[dict]:
    rows = read_json(path)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Annotation file must contain an array of objects")
    ids = [row.get("example_id") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(ids) != len(set(ids)):
        raise ValueError("Annotation IDs must be nonempty and unique")
    for row in rows:
        if row.get("text_sha256") != text_hash(row.get("text", "")):
            raise ValueError(f"Source text/hash mismatch for {row.get('example_id')}")
    return rows


def filter_annotations(rows: list[dict], *, status: str | None = None,
                       reviewed: bool | None = None, challenge_id: str | None = None,
                       source: str | None = None, search: str | None = None, unsupported: bool = False,
                       has_translation: bool = False, requires_v1_1: bool = False) -> list[int]:
    result = []
    for index, row in enumerate(rows):
        target = row.get("target") or {}
        if status and target.get("status") != status: continue
        if reviewed is not None and bool(row.get("human_reviewed")) != reviewed: continue
        if challenge_id and challenge_id.casefold() not in row["example_id"].casefold(): continue
        if search and search.casefold() not in row.get("text", "").casefold(): continue
        haystack = " ".join(str(row.get(key, "")) for key in
                            ("source_video_id", "source_challenge_id", "annotation_origin"))
        if source and source.casefold() not in haystack.casefold(): continue
        if unsupported and target.get("status") != "unsupported": continue
        if has_translation and target.get("status") != "translated": continue
        if requires_v1_1 and not (not row.get("human_reviewed") and target.get("grammar_version") == GRAMMAR_VERSION): continue
        result.append(index)
    return result


def validate_draft(status: str, grammar: str, assumptions: list[str], reason: str) -> TranslationResult:
    if status == "translated":
        if not grammar.strip(): raise ValueError("Translated annotations require CHALLENGE(...) grammar")
        challenge = validate_challenge(parse_challenge(grammar))
        return TranslationResult("translated", (challenge_text(challenge),), assumptions=tuple(assumptions))
    if assumptions:
        raise ValueError("Ambiguous/unsupported annotations use a reason, not assumptions")
    return TranslationResult(status, reason=reason)


def reviewed_record(original: dict, result: TranslationResult, reviewer: str, notes: str) -> dict:
    if not reviewer.strip(): raise ValueError("A reviewer identifier is required")
    row = deepcopy(original)
    replacement = result.to_dict()
    if row.get("target") != replacement:
        history = list(row.get("annotation_history", []))
        history.append({"provenance": row.get("provenance"), "review_status": row.get("review_status"),
                        "human_reviewed": row.get("human_reviewed"), "reviewer": row.get("reviewer"),
                        "target": deepcopy(row.get("target")), "fixtures": deepcopy(row.get("fixtures", [])),
                        "label_notes": row.get("label_notes", "")})
        row["annotation_history"] = history
        row["fixtures"] = []
    # Source text, hashes, IDs, and source metadata remain untouched.
    row.update(provenance="human_annotation", review_status="approved", human_reviewed=True,
               reviewer=reviewer.strip(), target=replacement, label_notes=notes,
               reviewed_at=datetime.now(timezone.utc).isoformat())
    validate_example(row)
    return row


def atomic_save(path: Path, rows: list[dict], *, backup_dir: Path | None = None) -> Path:
    """Replace labels only after fsync; retain a timestamped copy of the previous file."""
    backup_dir = backup_dir or path.parent / ".annotation-backups"
    backup_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    backup = backup_dir / f"{path.stem}.{stamp}{path.suffix}"
    shutil.copy2(path, backup)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(rows, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n"); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try: os.unlink(temporary)
        except FileNotFoundError: pass
        raise
    return backup


def _atomic_state(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _multiline(prompt: str, input_fn: Input, output: Output, initial: str = "") -> tuple[bool, str]:
    output(prompt)
    output("Paste or type the text below. Enter :save on its own line to keep it, or :cancel to discard it.")
    if initial: output("Current value (enter new text to replace it):\n" + initial)
    lines = []
    while True:
        line = input_fn("")
        if line.strip().casefold() == ":cancel": return False, initial
        if line.strip().casefold() == ":save": return True, "\n".join(lines) if lines else initial
        lines.append(line)


def _external_edit(value: str, editor: str | None = None) -> str:
    command = editor or os.environ.get("VISUAL") or os.environ.get("EDITOR")
    argv = None
    if not command:
        executable = shutil.which("code") or shutil.which("code-insiders")
        if executable is None and os.environ.get("LOCALAPPDATA"):
            candidates = (Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Microsoft VS Code" / "Code.exe",
                          Path(os.environ["LOCALAPPDATA"]) / "Programs" / "Microsoft VS Code Insiders" / "Code - Insiders.exe")
            for candidate in candidates:
                if candidate.is_file(): executable = str(candidate); break
        if executable: argv = [executable, "--wait"]
    if not command and argv is None:
        raise ValueError("VS Code was not found. Install its 'code' command, set VISUAL/EDITOR, or pass --editor")
    fd, name = tempfile.mkstemp(suffix=".grammar.txt", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream: stream.write(value)
        argv = argv or shlex.split(command, posix=os.name != "nt")
        if not argv: raise ValueError("Editor command is empty")
        if Path(argv[0]).name.casefold() in {"code", "code.exe", "code-insiders", "code-insiders.exe"} and "--wait" not in argv:
            argv.append("--wait")
        subprocess.run([*argv, name], check=True)
        return Path(name).read_text(encoding="utf-8")
    finally:
        try: os.unlink(name)
        except FileNotFoundError: pass


def _display(row: dict, position: int, total: int, output: Output) -> None:
    target = TranslationResult.from_dict(row["target"])
    output(f"\n[{position + 1}/{total}] {row['example_id']}\n{row['text']}")
    output(f"status={target.status} review={row.get('review_status')} human_reviewed={row.get('human_reviewed')}")
    output(f"source={row.get('annotation_origin')} / {row.get('source_video_id')}  reviewer={row.get('reviewer')}")
    if target.grammar: output("grammar:\n" + target.grammar)
    if target.assumptions: output("assumptions: " + " | ".join(target.assumptions))
    if target.reason: output("reason: " + target.reason)
    if row.get("label_notes"): output("notes: " + row["label_notes"])


def progress(rows: list[dict], indices: list[int]) -> dict:
    selected = [rows[index] for index in indices]
    return {"selected": len(selected), "human_reviewed": sum(bool(row.get("human_reviewed")) for row in selected),
            "unreviewed": sum(not row.get("human_reviewed") for row in selected),
            "statuses": dict(Counter(row["target"]["status"] for row in selected))}


def format_annotation_menu() -> str:
    return (
        "\nWhat do you want to do?\n"
        "  1. Edit this annotation\n"
        "  2. Save as human-reviewed and go next\n"
        "  3. Skip / next\n"
        "  4. Previous\n"
        "  5. More options\n"
        "  0. Return to main menu"
    )


def format_advanced_menu() -> str:
    return (
        "\nMore options\n"
        "  1. Edit grammar in VS Code\n"
        "  2. Validate draft\n"
        "  3. Edit assumptions\n"
        "  4. Edit reviewer notes\n"
        "  5. View move fixtures\n"
        "  6. Go to challenge ID\n"
        "  7. Go to next unreviewed\n"
        "  8. Show progress\n"
        "  0. Back"
    )


def _discard_allowed(dirty: bool, input_fn: Input, output: Output) -> bool:
    if not dirty: return True
    answer = input_fn("This draft has unsaved changes. Discard them? [y/N]: ").strip().casefold()
    if answer == "y": return True
    output("Navigation cancelled; draft retained.")
    return False


def run_session(path: Path, reviewer: str, indices: list[int], *, session_path: Path,
                backup_dir: Path | None = None, editor: str | None = None,
                input_fn: Input = input, output: Output = print) -> None:
    rows = load_annotations(path)
    if not indices: output("No annotations match the selected filters."); return
    saved = read_json(session_path) if session_path.is_file() else {}
    saved_id = saved.get("current_id") if isinstance(saved, dict) else None
    cursor = next((i for i, index in enumerate(indices) if rows[index]["example_id"] == saved_id), 0)
    while True:
        row = rows[indices[cursor]]; _display(row, cursor, len(indices), output)
        original = TranslationResult.from_dict(row["target"])
        draft = {"status": original.status, "grammar": original.grammar,
                 "assumptions": list(original.assumptions), "reason": original.reason,
                 "notes": row.get("label_notes", "")}
        dirty = False
        while True:
            output(format_annotation_menu())
            choice = input_fn("Select an action: ").strip()
            try:
                if choice == "0":
                    if not _discard_allowed(dirty, input_fn, output): continue
                    _atomic_state(session_path, {"current_id": row["example_id"]}); return
                if choice == "1":
                    output("Translation status: 1 translated, 2 unsupported, 3 ambiguous, 0 cancel")
                    status_choice = input_fn("Select status: ").strip()
                    status = {"1": "translated", "2": "unsupported", "3": "ambiguous"}.get(status_choice)
                    if status_choice == "0": continue
                    if status is None: raise ValueError("Please enter 1, 2, 3, or 0")
                    draft["status"] = status; dirty = True
                    field = "grammar" if status == "translated" else "reason"
                    saved, value = _multiline("Enter Grammar v1.1 text" if field == "grammar" else
                                               f"Enter the {status} reason", input_fn, output, draft[field])
                    if saved:
                        draft[field] = value; dirty = True
                        output("Draft updated. Choose 2 to save and continue.")
                    else: output("Text edit cancelled; draft unchanged.")
                elif choice == "2":
                    result = validate_draft(draft["status"], draft["grammar"], draft["assumptions"], draft["reason"])
                    if input_fn("Confirm this semantic annotation as human-reviewed? [y/N] ").strip().casefold() != "y":
                        output("Not saved."); continue
                    rows[indices[cursor]] = reviewed_record(row, result, reviewer, draft["notes"])
                    backup = atomic_save(path, rows, backup_dir=backup_dir)
                    output(f"[OK] Saved {row['example_id']} as human-reviewed. Backup: {backup}")
                    cursor = min(cursor + 1, len(indices) - 1); break
                elif choice == "3":
                    if not _discard_allowed(dirty, input_fn, output): continue
                    cursor = min(cursor + 1, len(indices) - 1); break
                elif choice == "4":
                    if not _discard_allowed(dirty, input_fn, output): continue
                    cursor = max(cursor - 1, 0); break
                elif choice == "5":
                    output(format_advanced_menu())
                    advanced = input_fn("Select an option: ").strip()
                    if advanced == "0": continue
                    if advanced == "1":
                        draft["grammar"] = _external_edit(draft["grammar"], editor); dirty = True
                        output("Grammar draft updated. Choose 2 on the main annotation menu to save.")
                    elif advanced == "2":
                        result = validate_draft(draft["status"], draft["grammar"], draft["assumptions"], draft["reason"])
                        output("Valid Grammar v1.1 annotation." + ("\nCanonical:\n" + result.grammar if result.grammar else ""))
                    elif advanced in {"3", "4"}:
                        field = "assumptions" if advanced == "3" else "notes"
                        current = "\n".join(draft[field]) if field == "assumptions" else draft[field]
                        saved, value = _multiline("Enter one assumption per line" if field == "assumptions" else
                                                  "Enter reviewer notes", input_fn, output, current)
                        if saved:
                            draft[field] = [line for line in value.splitlines() if line.strip()] if field == "assumptions" else value
                            dirty = True; output("Draft updated. Choose 2 on the main annotation menu to save.")
                    elif advanced == "5":
                        if not row.get("fixtures"): output("No fixtures. A chess-game witness is not required for human approval.")
                        else: output(json.dumps(row["fixtures"], indent=2, ensure_ascii=False))
                    elif advanced == "6":
                        wanted = input_fn("Challenge ID: ").strip().upper()
                        target = next(i for i, index in enumerate(indices) if rows[index]["example_id"].upper() == wanted)
                        if not _discard_allowed(dirty, input_fn, output): continue
                        cursor = target; break
                    elif advanced == "7":
                        target = next(i for i in range(cursor + 1, len(indices)) if not rows[indices[i]].get("human_reviewed"))
                        if not _discard_allowed(dirty, input_fn, output): continue
                        cursor = target; break
                    elif advanced == "8": output(json.dumps(progress(rows, indices), indent=2))
                    else: raise ValueError("Please enter a number from 0 to 8")
                else: raise ValueError("Please enter a number from 0 to 5")
            except (ValueError, StopIteration, OSError, subprocess.SubprocessError) as error:
                output(f"Error: {error}\nDraft retained.")
        _atomic_state(session_path, {"current_id": rows[indices[cursor]]["example_id"]})
