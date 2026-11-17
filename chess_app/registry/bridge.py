"""Synchronization from the challenge collection into the central registry."""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from chess_app.nlp.contracts import normalize_text, text_hash
from chess_app.nlp.io import read_json
from .datasets import next_prefixed_id
from .ids import challenge_id_parts
from .storage import RegistryPaths, RegistrySnapshot, load_registry, write_jsonl_atomic
from .validation import validate_registry


def collection_sync_plan(snapshot: RegistrySnapshot, source_rows: list[dict]) -> dict[str, Any]:
    existing = {row["challenge_id"]: row for row in snapshot.challenges}
    added, changed, metadata, retired, conflicts, seen = [], [], [], [], [], set()
    for source in source_rows:
        cid = source.get("challengeId")
        try: _, suffix = challenge_id_parts(cid)
        except (TypeError, ValueError): conflicts.append({"challenge_id": cid, "reason": "invalid source ID"}); continue
        if suffix is not None: conflicts.append({"challenge_id": cid, "reason": "collection sources must be roots"}); continue
        seen.add(cid); text = source.get("challengeText") or source.get("roughText") or ""
        current = existing.get(cid)
        if current is None: added.append(cid); continue
        if current.get("source") != "chess_simp":
            conflicts.append({"challenge_id": cid, "reason": f"ID already belongs to {current.get('source')}"}); continue
        if current.get("challenge_text") != text: changed.append(cid)
        desired = {"video_id": source.get("sourceVideoId"), "url": source.get("sourceUrl"),
                   "rough_text_sha256": text_hash(source.get("roughText") or "")}
        if (current.get("source_reference") or {}) != desired: metadata.append(cid)
    for cid, row in existing.items():
        if row.get("source") == "chess_simp" and cid not in seen: retired.append(cid)
    return {"added": sorted(added), "text_changed": sorted(changed), "metadata_changed": sorted(set(metadata)),
            "missing_from_source": sorted(retired), "conflicts": conflicts}


def sync_collection(snapshot: RegistrySnapshot, paths: RegistryPaths, source_rows: list[dict]) -> dict[str, Any]:
    plan = collection_sync_plan(snapshot, source_rows)
    if plan["conflicts"]: raise ValueError(f"Collection sync has ID conflicts: {plan['conflicts'][:3]}")
    existing = {row["challenge_id"]: row for row in snapshot.challenges}; variants = defaultdict(list)
    for row in snapshot.text_variants: variants[row["challenge_id"]].append(row)
    now = datetime.now(timezone.utc).isoformat(); changed = set(plan["added"] + plan["text_changed"] + plan["metadata_changed"])
    for source in source_rows:
        cid = source.get("challengeId")
        if cid not in changed: continue
        text = source.get("challengeText") or source.get("roughText") or ""
        reference = {"video_id": source.get("sourceVideoId"), "url": source.get("sourceUrl"),
                     "rough_text_sha256": text_hash(source.get("roughText") or "")}
        current = existing.get(cid)
        if current is None:
            current = {"challenge_id": cid, "parent_id": None, "root_id": cid, "challenge_text": text,
                       "source": "chess_simp", "generation_method": "collected", "source_reference": reference,
                       "created_at": now, "status": "active",
                       "implementation": {"phase": "", "grammar_support": "", "agent_support": "", "difficulty": ""}}
            snapshot.challenges.append(current); existing[cid] = current
        else:
            current.update(challenge_text=text, source_reference=reference,
                           status="retired" if source.get("reviewStatus") == "removed" else "active")
        matches = [row for row in variants[cid] if normalize_text(row["text"]) == normalize_text(text)]
        for variant in variants[cid]:
            if variant.get("variant_type") == "canonical" and variant not in matches: variant["variant_type"] = "historical_canonical"
        if matches:
            matches[0].update(variant_type="canonical", source_reference=reference)
        else:
            variant = {"text_variant_id": next_prefixed_id(snapshot.text_variants, "text_variant_id", "TV"),
                       "challenge_id": cid, "text": text, "text_sha256": text_hash(text),
                       "variant_type": "canonical", "generation_method": "collected",
                       "source_variant_id": next((row["text_variant_id"] for row in variants[cid]
                                                  if row.get("variant_type") == "historical_canonical"), None),
                       "source_reference": reference}
            snapshot.text_variants.append(variant); variants[cid].append(variant)
    for cid in plan["missing_from_source"]: existing[cid]["status"] = "retired"
    integrity = validate_registry(snapshot)
    if not integrity["valid"]: raise ValueError(f"Collection sync would invalidate registry: {integrity['errors'][:3]}")
    write_jsonl_atomic(paths.challenges, sorted(snapshot.challenges, key=lambda row: row["challenge_id"]))
    write_jsonl_atomic(paths.text_variants, snapshot.text_variants)
    return {**plan, "synced_at": now, "valid": True}


def sync_collection_files(repository_root: Path) -> dict[str, Any]:
    registry_root = repository_root / "data" / "registry"
    if not (registry_root / "challenges.jsonl").is_file():
        return {"skipped": True, "reason": "registry not initialized"}
    return sync_collection(load_registry(registry_root), RegistryPaths(registry_root),
                           read_json(repository_root / "data" / "challenges.json"))
