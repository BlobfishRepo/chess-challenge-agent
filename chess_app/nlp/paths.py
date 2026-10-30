"""Authoritative NLP paths and filesystem discovery.

The repository deliberately keeps editable inputs outside generated artifacts.
All new code should import these paths instead of repeating string literals.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from chess_app.nlp.io import read_json

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_DIR = REPOSITORY_ROOT / "data"
ORIGINAL_SOURCES = SOURCE_DIR / "sources.json"
ORIGINAL_TRANSCRIPTS = SOURCE_DIR / "raw_transcripts.json"
ORIGINAL_CHALLENGES = SOURCE_DIR / "challenges.json"
ANNOTATION_ROOT = REPOSITORY_ROOT / "annotations"
REALISTIC_ANNOTATION_DIR = ANNOTATION_ROOT / "realistic-v2"
REALISTIC_ANNOTATIONS = REALISTIC_ANNOTATION_DIR / "labels.json"
CHALLENGE_REGISTRY_ROOT = REPOSITORY_ROOT / "data" / "registry"
NLP_ARTIFACT_ROOT = REPOSITORY_ROOT / "artifacts" / "nlp"
NLP_CATALOG = SOURCE_DIR / "nlp" / "catalog.json"
NLP_STATE_DIR = SOURCE_DIR / "nlp" / "state"
FAMILIAR_WORDING_ARTIFACT = NLP_ARTIFACT_ROOT / "flan-familiar-native-v1"


@dataclass(frozen=True)
class DatasetEntry:
    name: str
    path: str
    classification: str
    lifecycle: str
    exists: bool
    files: int
    manifest: str | None = None
    grammar_version: str | None = None
    protocol: str | None = None


def repository_path(path: Path) -> str:
    try: return path.resolve().relative_to(REPOSITORY_ROOT.resolve()).as_posix()
    except ValueError: return str(path.resolve())


def resolve_repository_path(value: str | Path) -> Path:
    path = Path(value)
    return path if path.is_absolute() else REPOSITORY_ROOT / path


def load_catalog(path: Path = NLP_CATALOG) -> dict[str, Any]:
    catalog = read_json(path)
    if not isinstance(catalog, dict) or catalog.get("catalog_version") != 1:
        raise ValueError("Unsupported NLP data catalog")
    return catalog


def _metadata(directory: Path) -> tuple[Path | None, dict]:
    candidates = (directory / "manifest.json", directory / "dataset" / "manifest.json",
                  directory / "configuration.json", directory / "results.json")
    for path in candidates:
        if path.is_file():
            try:
                data = read_json(path)
                return path, data if isinstance(data, dict) else {}
            except (OSError, ValueError):
                return path, {}
    return None, {}


def discover_datasets(catalog: dict[str, Any] | None = None) -> list[DatasetEntry]:
    catalog = catalog or load_catalog()
    declared = {item["path"]: item for item in catalog.get("artifacts", [])}
    paths = {resolve_repository_path(path) for path in declared}
    if NLP_ARTIFACT_ROOT.is_dir(): paths.update(path for path in NLP_ARTIFACT_ROOT.iterdir() if path.is_dir())
    entries = []
    for path in sorted(paths, key=lambda item: item.name.casefold()):
        relative = repository_path(path); declaration = declared.get(relative, {})
        manifest_path, metadata = _metadata(path)
        name = declaration.get("name", path.name)
        classification = declaration.get("classification")
        if not classification:
            if "synthetic" in path.name: classification = "synthetic_generated" if (path / "examples.json").is_file() else "prepared_dataset"
            elif manifest_path and "dataset" in manifest_path.as_posix(): classification = "prepared_dataset"
            elif (path / "train.json").is_file(): classification = "prepared_dataset"
            else: classification = "experiment_output"
        entries.append(DatasetEntry(name, relative, classification,
                       declaration.get("lifecycle", "unclassified"), path.exists(),
                       sum(1 for item in path.rglob("*") if item.is_file()) if path.exists() else 0,
                       repository_path(manifest_path) if manifest_path else None,
                       metadata.get("grammar_version"), metadata.get("protocol")))
    return entries


def inventory() -> dict[str, Any]:
    catalog = load_catalog()
    sources = [{**item, "exists": resolve_repository_path(item["path"]).is_file()}
               for item in catalog.get("sources", [])]
    annotations = []
    for item in catalog.get("annotations", []):
        path = resolve_repository_path(item["path"])
        count = None
        if path.is_file():
            value = read_json(path); count = len(value) if isinstance(value, list) else None
        annotations.append({**item, "exists": path.is_file(), "records": count})
    return {"catalog_version": catalog["catalog_version"], "sources": sources,
            "annotations": annotations,
            "artifacts": [asdict(item) for item in discover_datasets(catalog)],
            "cleanup_candidates": catalog.get("cleanup_candidates", [])}
