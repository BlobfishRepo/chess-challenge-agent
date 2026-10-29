"""Lossless exports of challenge text paired with valid canonical grammar."""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import tempfile

from chess_app.nlp.annotation_cli import load_annotations
from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult, text_hash
from chess_app.nlp.io import write_json


def grammar_examples(rows: list[dict], *, human_only: bool = False) -> list[dict]:
    examples = []
    for row in rows:
        if human_only and row.get("human_reviewed") is not True: continue
        try: result = TranslationResult.from_dict(row.get("target"))
        except (ValueError, TypeError, KeyError): continue
        if result.status != "translated" or not result.grammar: continue
        examples.append({
            "example_id": row["example_id"], "challenge_text": row["text"],
            "grammar": result.grammar, "grammar_version": result.grammar_version,
            "assumptions": list(result.assumptions), "provenance": row.get("provenance"),
            "review_status": row.get("review_status"), "human_reviewed": bool(row.get("human_reviewed")),
            "reviewer": row.get("reviewer"), "notes": row.get("label_notes", ""),
            "source_challenge_id": row.get("source_challenge_id"),
            "source_video_id": row.get("source_video_id"), "text_sha256": row.get("text_sha256")})
    return sorted(examples, key=lambda item: item["example_id"])


def export_examples(annotation_path: Path, output: Path, *, human_only: bool = False) -> dict:
    """Atomically create CSV, JSONL, and manifest files in a new directory."""
    if output.exists(): raise ValueError("Export directory already exists; choose a new path")
    rows = load_annotations(annotation_path)
    examples = grammar_examples(rows, human_only=human_only)
    if not examples: raise ValueError("No valid translated grammar examples match the selection")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=output.name + ".", suffix=".tmp", dir=output.parent))
    try:
        fields = list(examples[0])
        with (temporary / "examples.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for example in examples:
                writer.writerow({**example, "assumptions": json.dumps(example["assumptions"], ensure_ascii=False)})
        with (temporary / "examples.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for example in examples:
                stream.write(json.dumps(example, ensure_ascii=False, allow_nan=False) + "\n")
        manifest = {"artifact": "challenge_grammar_export_v1", "grammar_version": GRAMMAR_VERSION,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "source": str(annotation_path), "source_sha256": text_hash(annotation_path.read_text(encoding="utf-8")),
                    "selection": "human_reviewed_translated" if human_only else "all_valid_translated",
                    "count": len(examples),
                    "provenance_counts": {name: sum(item["provenance"] == name for item in examples)
                                          for name in sorted({item["provenance"] for item in examples})}}
        write_json(temporary / "manifest.json", manifest)
        os.replace(temporary, output)
        return manifest
    except BaseException:
        if temporary.exists(): shutil.rmtree(temporary)
        raise
