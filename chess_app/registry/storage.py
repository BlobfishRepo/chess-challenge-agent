"""Repository-friendly JSONL storage with atomic replacement."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import tempfile
from typing import Any, Iterable

from chess_app.nlp.contracts import text_hash


@dataclass(frozen=True)
class RegistryPaths:
    root: Path

    @property
    def challenges(self) -> Path: return self.root / "challenges.jsonl"
    @property
    def text_variants(self) -> Path: return self.root / "text_variants.jsonl"
    @property
    def annotations(self) -> Path: return self.root / "annotations.jsonl"
    @property
    def annotation_reviews(self) -> Path: return self.root / "annotation_reviews.jsonl"
    @property
    def examples(self) -> Path: return self.root / "training_examples.jsonl"
    @property
    def legacy_ids(self) -> Path: return self.root / "legacy_ids.jsonl"
    @property
    def datasets(self) -> Path: return self.root / "datasets.jsonl"
    @property
    def runs(self) -> Path: return self.root / "runs.jsonl"
    @property
    def artifacts(self) -> Path: return self.root / "artifacts.jsonl"
    @property
    def report(self) -> Path: return self.root / "migration_report.json"


@dataclass
class RegistrySnapshot:
    challenges: list[dict[str, Any]] = field(default_factory=list)
    text_variants: list[dict[str, Any]] = field(default_factory=list)
    annotations: list[dict[str, Any]] = field(default_factory=list)
    examples: list[dict[str, Any]] = field(default_factory=list)
    legacy_ids: list[dict[str, Any]] = field(default_factory=list)
    datasets: list[dict[str, Any]] = field(default_factory=list)
    runs: list[dict[str, Any]] = field(default_factory=list)
    artifacts: list[dict[str, Any]] = field(default_factory=list)
    annotation_reviews: list[dict[str, Any]] = field(default_factory=list)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file(): return []
    rows = []
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip(): continue
            value = json.loads(line)
            if not isinstance(value, dict): raise ValueError(f"{path}:{number} must be an object")
            rows.append(value)
    return rows


def _serialized(rows: Iterable[dict[str, Any]]) -> str:
    return "".join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for row in rows)


def write_jsonl_atomic(path: Path, rows: Iterable[dict[str, Any]]) -> str:
    content = _serialized(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content); stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary_name, path)
    except BaseException:
        try: os.unlink(temporary_name)
        except FileNotFoundError: pass
        raise
    return text_hash(content)


def load_registry(root: Path) -> RegistrySnapshot:
    paths = RegistryPaths(root)
    return RegistrySnapshot(
        challenges=read_jsonl(paths.challenges), text_variants=read_jsonl(paths.text_variants),
        annotations=read_jsonl(paths.annotations), examples=read_jsonl(paths.examples),
        legacy_ids=read_jsonl(paths.legacy_ids), datasets=read_jsonl(paths.datasets),
        runs=read_jsonl(paths.runs), artifacts=read_jsonl(paths.artifacts),
        annotation_reviews=read_jsonl(paths.annotation_reviews))


def write_registry(root: Path, snapshot: RegistrySnapshot) -> dict[str, str]:
    paths = RegistryPaths(root)
    return {
        "challenges": write_jsonl_atomic(paths.challenges, snapshot.challenges),
        "text_variants": write_jsonl_atomic(paths.text_variants, snapshot.text_variants),
        "annotations": write_jsonl_atomic(paths.annotations, snapshot.annotations),
        "annotation_reviews": write_jsonl_atomic(paths.annotation_reviews, snapshot.annotation_reviews),
        "training_examples": write_jsonl_atomic(paths.examples, snapshot.examples),
        "legacy_ids": write_jsonl_atomic(paths.legacy_ids, snapshot.legacy_ids),
        "datasets": write_jsonl_atomic(paths.datasets, snapshot.datasets),
        "runs": write_jsonl_atomic(paths.runs, snapshot.runs),
        "artifacts": write_jsonl_atomic(paths.artifacts, snapshot.artifacts),
    }
