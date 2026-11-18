"""Load a separate pilot baseline while verifying its registry-backed rows."""
from __future__ import annotations

import json
from pathlib import Path

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, text_hash
from chess_app.nlp.io import read_json
from chess_app.nlp.dataset import leakage_keys, validate_example
from chess_app.registry.releases import _training_row
from chess_app.registry.storage import load_registry

ARTIFACT = "mixed_registry_paraphrase_baseline_v1"


def load_mixed_baseline(path: Path, manifest: dict):
    if manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("grammar_version") != GRAMMAR_VERSION:
        raise ValueError("Incompatible baseline version")
    repository = path.resolve()
    while repository != repository.parent and not (repository / ".git").exists(): repository = repository.parent
    if not (repository / ".git").exists(): raise ValueError("Baseline must be inside the project repository")
    snapshot = load_registry(repository / "data/registry")
    registry = {row["example_id"]: row for row in snapshot.examples}
    expected_registry = set(manifest["registry_example_ids"])
    seen_registry, seen_ids, seen_keys = set(), set(), set()
    splits = {}
    for name in ("train", "validation", "test"):
        rows = read_json(path / f"{name}.json")
        if not isinstance(rows, list) or not rows: raise ValueError(f"Empty or invalid {name} split")
        if text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
        keys = set()
        for row in rows:
            eid = row["example_id"]
            if eid in seen_ids: raise ValueError("Duplicate example ID in baseline")
            seen_ids.add(eid)
            if eid in expected_registry:
                if eid not in registry or row != _training_row(snapshot, registry[eid]):
                    raise ValueError(f"Registry-backed example changed: {eid}")
                seen_registry.add(eid)
            else:
                if row.get("provenance") != "external_paraphrase": raise ValueError("Unexpected baseline provenance")
                validate_example(row)
            keys.update(leakage_keys(row))
        if seen_keys & keys: raise ValueError("Dataset leakage across splits")
        seen_keys.update(keys); splits[name] = rows
    if seen_registry != expected_registry: raise ValueError("Registry baseline membership changed")
    return manifest, splits
