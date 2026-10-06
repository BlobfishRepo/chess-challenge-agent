"""Small, dependency-free terminal styling helpers."""

from __future__ import annotations

import os
import sys
from typing import Any

RESET = "\033[0m"
BOLD_CYAN = "\033[1;36m"
BOLD_GREEN = "\033[1;32m"
GREEN = "\033[32m"
YELLOW = "\033[33m"
RED = "\033[31m"
CYAN = "\033[36m"
MUTED = "\033[2m"


def supports_color(stream: Any | None = None) -> bool:
    stream = stream or sys.stdout
    return (
        "NO_COLOR" not in os.environ
        and os.environ.get("TERM", "").lower() != "dumb"
        and bool(getattr(stream, "isatty", lambda: False)())
    )


def _format(value: Any, code: str, stream: Any | None = None) -> str:
    text = str(value)
    return f"{code}{text}{RESET}" if supports_color(stream) else text


def heading(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, BOLD_CYAN, stream)


def primary(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, BOLD_GREEN, stream)


def success(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, GREEN, stream)


def warning(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, YELLOW, stream)


def error(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, RED, stream)


def info(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, CYAN, stream)


def muted(value: Any, *, stream: Any | None = None) -> str:
    return _format(value, MUTED, stream)
