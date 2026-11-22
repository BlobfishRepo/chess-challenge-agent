"""Local editable dataset drafts backed exclusively by stable registry IDs."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile
from typing import Any
import uuid

from chess_app.grammar import parse_challenge, validate_challenge
from .datasets import create_dataset_release, create_evaluation_collection, register_dataset
from .storage import RegistryPaths, RegistrySnapshot, load_registry
from .validation import validate_registry


def eligible_examples(snapshot: RegistrySnapshot, challenge_id: str | None = None) -> list[dict[str, Any]]:
    """Return explicitly approved, active, executable registry examples."""
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    rows = []
    for example in snapshot.examples:
        if challenge_id and example.get("challenge_id") != challenge_id: continue
        annotation = annotations.get(example.get("annotation_id"), {})
        variant = variants.get(example.get("text_variant_id"), {})
        reason = None
        if annotation.get("annotation_state") == "superseded": reason = "annotation is superseded"
        elif annotation.get("status") != "translated" or not annotation.get("grammar"): reason = "no translated grammar"
        elif annotation.get("assumptions"): reason = "annotation has unresolved assumptions"
        elif annotation.get("review_status") != "approved" or annotation.get("human_reviewed") is not True:
            reason = "annotation is not human approved"
        else:
            try: validate_challenge(parse_challenge(annotation["grammar"]))
            except (TypeError, ValueError) as error: reason = f"invalid grammar: {error}"
        rows.append({"example_id": example["example_id"], "challenge_id": example["challenge_id"],
                     "root_id": example["root_id"], "text_variant_id": example["text_variant_id"],
                     "annotation_id": example["annotation_id"], "text": variant.get("text", ""),
                     "variant_type": variant.get("variant_type"), "eligible": reason is None,
                     "ineligibility_reason": reason})
    return sorted(rows, key=lambda row: row["example_id"])


class DatasetDraftStore:
    """Atomic local persistence for unpublished drafts; published data stays in the registry."""
    def __init__(self, root: Path):
        self.root = root

    def _path(self, draft_id: str) -> Path:
        if not draft_id.startswith("DRAFT-") or any(char not in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for char in draft_id):
            raise ValueError("Invalid draft ID")
        return self.root / f"{draft_id}.json"

    def list(self) -> list[dict[str, Any]]:
        if not self.root.is_dir(): return []
        rows = []
        for path in self.root.glob("DRAFT-*.json"):
            try: rows.append(json.loads(path.read_text(encoding="utf-8")))
            except (OSError, ValueError): continue
        return sorted(rows, key=lambda row: row.get("updated_at", ""), reverse=True)

    def get(self, draft_id: str) -> dict[str, Any]:
        path = self._path(draft_id)
        if not path.is_file(): raise KeyError(draft_id)
        value = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(value, dict): raise ValueError("Draft must be a JSON object")
        return value

    def _write(self, draft: dict[str, Any]) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        path = self._path(draft["draft_id"])
        descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=self.root)
        try:
            with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
                json.dump(draft, stream, ensure_ascii=False, indent=2, sort_keys=True); stream.write("\n")
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, path)
        except BaseException:
            try: os.unlink(temporary)
            except FileNotFoundError: pass
            raise
        return deepcopy(draft)

    def create(self, *, name: str, collection_kind: str, description: str = "",
               tags: list[str] | None = None, evaluation_role: str | None = None,
               training_only: bool = False, split_mode: str | None = None) -> dict[str, Any]:
        if collection_kind not in {"training_release", "evaluation_collection"}:
            raise ValueError("Unknown collection kind")
        if collection_kind == "evaluation_collection" and evaluation_role not in {"baseline", "target"}:
            raise ValueError("Evaluation drafts require baseline or target role")
        if not name.strip(): raise ValueError("Draft name cannot be blank")
        split_mode = split_mode or ("training_only" if training_only else "train_validation_test")
        if collection_kind == "training_release" and split_mode not in {
                "train_validation_test", "train_validation", "training_only"}:
            raise ValueError("Unknown split mode")
        now = datetime.now(timezone.utc).isoformat()
        draft = {"draft_id": "DRAFT-" + uuid.uuid4().hex.upper(), "name": name.strip(),
                 "description": description.strip(), "collection_kind": collection_kind,
                 "evaluation_role": evaluation_role, "purpose": "specialized_training" if training_only else None,
                 "tags": sorted(set(value.strip() for value in tags or [] if value.strip())),
                 "training_only": split_mode == "training_only", "split_mode": split_mode,
                 "example_ids": [],
                 "created_at": now, "updated_at": now}
        return self._write(draft)

    def update(self, draft_id: str, changes: dict[str, Any]) -> dict[str, Any]:
        draft = self.get(draft_id)
        allowed = {"name", "description", "tags", "training_only", "split_mode", "example_ids"}
        unknown = set(changes) - allowed
        if unknown: raise ValueError(f"Unsupported draft fields: {sorted(unknown)}")
        if "name" in changes and not str(changes["name"]).strip(): raise ValueError("Draft name cannot be blank")
        draft.update({key: value for key, value in changes.items() if key in allowed})
        draft["name"] = str(draft["name"]).strip()
        draft["tags"] = sorted(set(str(value).strip() for value in draft.get("tags", []) if str(value).strip()))
        draft["example_ids"] = sorted(set(str(value) for value in draft.get("example_ids", [])))
        if "split_mode" in changes:
            if draft["split_mode"] not in {"train_validation_test", "train_validation", "training_only"}:
                raise ValueError("Unknown split mode")
            draft["training_only"] = draft["split_mode"] == "training_only"
        elif "training_only" in changes:
            draft["split_mode"] = "training_only" if draft["training_only"] else "train_validation_test"
        draft["updated_at"] = datetime.now(timezone.utc).isoformat()
        return self._write(draft)

    def delete(self, draft_id: str) -> None:
        path = self._path(draft_id)
        if not path.is_file(): raise KeyError(draft_id)
        path.unlink()

    def preview(self, draft_id: str, snapshot: RegistrySnapshot) -> dict[str, Any]:
        draft = self.get(draft_id); eligible = {row["example_id"]: row for row in eligible_examples(snapshot)}
        selected = draft.get("example_ids", [])
        invalid = [{"example_id": value, "reason": eligible.get(value, {}).get("ineligibility_reason", "unknown example")}
                   for value in selected if value not in eligible or not eligible[value]["eligible"]]
        valid = [eligible[value] for value in selected if value in eligible and eligible[value]["eligible"]]
        split_counts = None
        if valid and not invalid and draft["collection_kind"] == "training_release":
            candidate = create_dataset_release(snapshot, seed=2026, example_ids=[row["example_id"] for row in valid],
                split_mode=draft.get("split_mode"), name=draft["name"])
            split_counts = {name: sum(member["split"] == name for member in candidate["examples"])
                            for name in ("train", "validation", "test")}
        return {"draft": draft, "example_count": len(valid),
                "challenge_count": len({row["challenge_id"] for row in valid}),
                "examples": valid, "invalid": invalid, "split_counts": split_counts,
                "valid": bool(valid) and not invalid}

    def publish(self, draft_id: str, registry_root: Path, *, seed: int = 2026,
                split_strategy: str = "grouped_by_root_challenge") -> dict[str, Any]:
        snapshot = load_registry(registry_root); preview = self.preview(draft_id, snapshot)
        if not preview["valid"]: raise ValueError(f"Draft is not publishable: {preview['invalid'][:5]}")
        draft = preview["draft"]; ids = [row["example_id"] for row in preview["examples"]]
        metadata = {"source": "dataset_viewer_draft", "draft_id": draft_id}
        if draft["collection_kind"] == "training_release":
            release = create_dataset_release(snapshot, seed=seed, split_strategy=split_strategy,
                example_ids=ids, generation_config=metadata, name=draft["name"],
                description=draft.get("description"), purpose=draft.get("purpose"),
                tags=draft.get("tags"), training_only=draft.get("training_only", False),
                split_mode=draft.get("split_mode"))
        else:
            release = create_evaluation_collection(snapshot, example_ids=ids, name=draft["name"],
                evaluation_role=draft["evaluation_role"], description=draft.get("description"),
                tags=draft.get("tags"), generation_config=metadata)
        candidate = deepcopy(snapshot); candidate.datasets.append(release)
        integrity = validate_registry(candidate)
        if not integrity["valid"]: raise ValueError(f"Publication would invalidate registry: {integrity['errors'][:5]}")
        register_dataset(snapshot, release, RegistryPaths(registry_root).datasets)
        return release
