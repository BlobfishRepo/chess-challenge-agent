"""Atomic JSON persistence for generated batches."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


class BatchStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, batch_id: str) -> Path:
        if not batch_id or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for char in batch_id):
            raise ValueError("invalid batch id")
        return self.root / f"{batch_id}.json"

    def save(self, batch: dict[str, Any]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(batch["id"])
        temporary = path.with_suffix(".json.tmp")
        with temporary.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(batch, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)

    def load(self, batch_id: str) -> dict[str, Any]:
        path = self._path(batch_id)
        if not path.exists():
            raise FileNotFoundError(batch_id)
        return json.loads(path.read_text(encoding="utf-8"))

    def list(self) -> list[dict[str, Any]]:
        if not self.root.exists():
            return []
        batches = [json.loads(path.read_text(encoding="utf-8")) for path in self.root.glob("*.json")]
        batches.sort(key=lambda item: item.get("created_at", ""), reverse=True)
        return batches
