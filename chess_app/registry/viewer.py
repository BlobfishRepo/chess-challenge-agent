"""Read-only Centralized Viewer CSV and diagnostic exports."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from .storage import RegistrySnapshot

VIEWER_HEADERS = ["Challenge ID", "Challenge", "Phase", "Grammar Support", "Agent Support", "Difficulty", "Grammar Representation"]


def viewer_rows(snapshot: RegistrySnapshot, *, include_synthetic: bool = False) -> list[list[str]]:
    variants = {(row["challenge_id"], row.get("variant_type")): row for row in snapshot.text_variants}
    annotations: dict[str, list[dict]] = {}
    for row in snapshot.annotations: annotations.setdefault(row["challenge_id"], []).append(row)
    rows = [VIEWER_HEADERS]
    for challenge in sorted(snapshot.challenges, key=lambda row: row["challenge_id"]):
        if challenge.get("status") != "active": continue
        if not include_synthetic and challenge.get("source") == "synthetic": continue
        options = annotations.get(challenge["challenge_id"], [])
        selected = next((row for row in options if row.get("human_reviewed") and row.get("status") == "translated"), None)
        selected = selected or next((row for row in options if row.get("status") == "translated"), None)
        implementation = challenge.get("implementation", {})
        grammar_support = implementation.get("grammar_support") or ("Implemented" if selected else "Pending")
        text = variants.get((challenge["challenge_id"], "canonical"), {}).get("text", challenge["challenge_text"])
        rows.append([challenge["challenge_id"], text, implementation.get("phase", ""), grammar_support,
                     implementation.get("agent_support", ""), implementation.get("difficulty", ""),
                     selected.get("grammar", "") if selected else ""])
    return rows


def export_viewer(snapshot: RegistrySnapshot, output_dir: Path, *, include_synthetic: bool = False) -> dict:
    if output_dir.exists(): raise ValueError("Viewer export directory already exists; choose a new path")
    output_dir.mkdir(parents=True)
    rows = viewer_rows(snapshot, include_synthetic=include_synthetic)
    with (output_dir / "centralized_viewer.csv").open("x", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows(rows)
    membership: dict[str, list[dict]] = {}
    examples = {row["example_id"]: row for row in snapshot.examples}
    for dataset in snapshot.datasets:
        for member in dataset.get("examples", []):
            example = examples.get(member["example_id"])
            if example: membership.setdefault(example["challenge_id"], []).append({"dataset_id": dataset["dataset_id"], "split": member["split"]})
    diagnostics = {
        "challenge_provenance.json": snapshot.challenges,
        "annotation_review_status.json": [{key: row.get(key) for key in ("annotation_id", "challenge_id", "review_status", "human_reviewed", "reviewer", "provenance")} for row in snapshot.annotations],
        "dataset_membership.json": [{"challenge_id": cid, "memberships": values} for cid, values in sorted(membership.items())],
        "legacy_id_mappings.json": snapshot.legacy_ids,
    }
    for name, value in diagnostics.items():
        (output_dir / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return {"rows": len(rows) - 1, "include_synthetic": include_synthetic, "output": str(output_dir)}
