"""Local, machine-specific data-collection preferences."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from .terminal import heading, success, warning

DEFAULT_SETTINGS_PATH = Path(__file__).resolve().parent / "settings.local.json"


class SettingsError(ValueError):
    pass


@dataclass(frozen=True)
class CollectionSettings:
    youtubeCaptionFallback: bool = False
    maxVideosPerTranscriptRun: int = 25
    transcriptAcquisitionCycles: int = -1


def load_settings(path: Path = DEFAULT_SETTINGS_PATH) -> CollectionSettings:
    if not path.exists():
        return CollectionSettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as error:
        raise SettingsError(f"invalid settings file {path}: {error}") from error
    if not isinstance(raw, dict):
        raise SettingsError("settings must be a JSON object")
    captions = raw.get("youtubeCaptionFallback", False)
    maximum = raw.get("maxVideosPerTranscriptRun", 25)
    cycles = raw.get("transcriptAcquisitionCycles", -1)
    if not isinstance(captions, bool):
        raise SettingsError("youtubeCaptionFallback must be true or false")
    if isinstance(maximum, bool) or not isinstance(maximum, int) or maximum <= 0:
        raise SettingsError("maxVideosPerTranscriptRun must be a positive integer")
    if isinstance(cycles, bool) or not isinstance(cycles, int) or cycles == 0 or cycles < -1:
        raise SettingsError("transcriptAcquisitionCycles must be -1 or a positive integer")
    return CollectionSettings(captions, maximum, cycles)


def save_settings(settings: CollectionSettings, path: Path = DEFAULT_SETTINGS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(asdict(settings), indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def settings_menu(*, path: Path = DEFAULT_SETTINGS_PATH,
                  input_func: Callable[[str], str] = input, report: Any = print) -> None:
    settings = load_settings(path)
    while True:
        report("\n" + heading("Settings"))
        report(f"1. YouTube caption fallback: {'ON' if settings.youtubeCaptionFallback else 'OFF'}")
        report(f"2. Max videos per transcript cycle: {settings.maxVideosPerTranscriptRun}")
        report(f"3. Transcript acquisition cycles (-1 = unlimited): {settings.transcriptAcquisitionCycles}")
        report("4. Back")
        choice = input_func("Select a setting: ").strip()
        if choice == "1":
            settings = CollectionSettings(not settings.youtubeCaptionFallback,
                                          settings.maxVideosPerTranscriptRun,
                                          settings.transcriptAcquisitionCycles)
        elif choice == "2":
            value = input_func("Maximum videos per transcript cycle: ").strip()
            try:
                maximum = int(value)
                if maximum <= 0:
                    raise ValueError
            except ValueError:
                report(warning("Enter a positive integer."))
                continue
            settings = CollectionSettings(settings.youtubeCaptionFallback, maximum,
                                          settings.transcriptAcquisitionCycles)
        elif choice == "3":
            value = input_func("Transcript acquisition cycles (-1 = unlimited): ").strip()
            try:
                cycles = int(value)
                if cycles == 0 or cycles < -1:
                    raise ValueError
            except ValueError:
                report(warning("Enter -1 or a positive integer."))
                continue
            settings = CollectionSettings(settings.youtubeCaptionFallback,
                                          settings.maxVideosPerTranscriptRun, cycles)
        elif choice == "4":
            return
        else:
            report(warning("Please enter 1, 2, 3, or 4."))
            continue
        save_settings(settings, path)
        report(f"{success('[OK]')} Settings saved to {path}.")
