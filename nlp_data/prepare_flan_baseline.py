"""Prepare a separate, explicitly unapproved mixed FLAN pilot baseline."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from chess_app.nlp.contracts import GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult, text_hash
from chess_app.nlp.dataset import grouped_split, validate_example
from chess_app.nlp.deterministic import export_paraphrases, import_paraphrases
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.mixed_baseline import ARTIFACT
from chess_app.registry.datasets import create_dataset_release
from chess_app.registry.releases import resolve_dataset_release
from chess_app.registry.storage import load_registry
from nlp_data.review_candidates import risk_flags


def suspicious(row, source):
    text = row["paraphrase"].strip(); lower = text.casefold()
    if not text or "\ufffd" in text or re.search(r"\b(?:1th|2th|3th)\b", lower): return "malformed text"
    if any(phrase in lower for phrase in ("prohibit move for either", "move is not permitted for either",
                                         "move is disallowed", "prohibit be captured", "be captured is not permitted",
                                         "be captured is disallowed")):
        return "malformed or missing restricted piece"
    if source["template_id"] == "quantified_board" and "at the end of the game" in lower and "win" not in lower:
        return "winning-event condition omitted"
    flags = risk_flags(source, text)
    for flag in flags:
        if flag.startswith(("possible omission", "malformed sentence", "may require every capture",
                            "possible exclusive deadline", "stationary wording")):
            return flag
    return None


def prepare(csv_path, export_path, original_csv, snapshot, output, seed=2026):
    with csv_path.open(encoding="utf-8-sig", newline="") as f: reviewed = list(csv.DictReader(f))
    with original_csv.open(encoding="utf-8-sig", newline="") as f: original = list(csv.DictReader(f))
    export = read_json(export_path)
    if export.get("batch_id") != text_hash(json.dumps(export["examples"], sort_keys=True, ensure_ascii=False)):
        raise ValueError("Source export hash mismatch")
    sources = []
    for row in export["examples"]:
        source = {key: value for key, value in row.items() if key not in {"requested_count", "semantic_notes"}}
        source.update(normalized_grammar=source["grammar"], review_status="needs_review", human_reviewed=False)
        sources.append(source)
    batch = {"schema": "deterministic-batch-v1", "examples": sources}
    if export != export_paraphrases(batch, 4): raise ValueError("Export does not match reconstructed source batch")
    prior = {(r["source_example_id"], r["candidate_index"]): r for r in original}
    if len(prior) != len(original) or len(reviewed) != len(original): raise ValueError("Review packet size or IDs changed")
    source_by_id = {s["example_id"]: s for s in sources}
    seen, excluded, rows_by_source = set(), Counter(), {s["example_id"]: [] for s in sources}
    for row in reviewed:
        key = (row["source_example_id"], row["candidate_index"])
        if key in seen or key not in prior: raise ValueError("Review packet has duplicate or unknown source/index")
        seen.add(key); old = prior[key]; source = source_by_id.get(key[0])
        for field in ("family", "scope", "generation_method", "source_root_id", "source_text", "grammar", "grammar_sha256"):
            if row[field] != old[field]: raise ValueError(f"Source metadata changed for {key}: {field}")
        if not source or row["grammar"] != source["grammar"] or row["source_text"] != source["text"]:
            raise ValueError(f"Source export mismatch: {key}")
        if row["paraphrase"] != old["paraphrase"] and row.get("original_paraphrase") != old["paraphrase"]:
            raise ValueError(f"Missing original wording for repair {key}")
        if row.get("review_decision", "").strip().lower() in {"reject", "rejected", "exclude"}:
            excluded["explicitly rejected"] += 1; continue
        reason = suspicious(row, source)
        if reason:
            excluded[reason] += 1; continue
        rows_by_source[key[0]].append(row["paraphrase"])
    response = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"],
                "examples": [{"example_id": s["example_id"], "grammar_sha256": s["grammar_sha256"],
                              "paraphrases": rows_by_source[s["example_id"]]} for s in sources]}
    checked = import_paraphrases(batch, export, response, snapshot=snapshot)
    excluded.update("structural: " + item["reason"] for item in checked["report"]["rejected"])
    candidate_rows = []
    for row in checked["examples"]:
        source = source_by_id[row["parent_example_id"]]
        root = (source.get("source") or {}).get("root_id") or source["example_id"]
        candidate = {"example_id": row["example_id"], "group_id": "root:" + root, "root_id": root,
                     "text": row["text"], "text_sha256": row["text_sha256"],
                     "provenance": "external_paraphrase", "source_category": "external_unverified_paraphrase",
                     "review_status": "machine_checked", "human_reviewed": False, "reviewer": None,
                     "parent_example_id": source["example_id"], "source_reference": source.get("source"),
                     "template_id": source["template_id"], "fixtures": [],
                     "target": TranslationResult("translated", (source["grammar"],)).to_dict()}
        validate_example(candidate); candidate_rows.append(candidate)
    # Resolve the current 435 positive records transiently; do not register a release.
    release = create_dataset_release(snapshot, seed=seed)
    snapshot.datasets.append(release)
    _, registry_splits = resolve_dataset_release(snapshot, release["dataset_id"])
    registry_rows = [row for split in registry_splits.values() for row in split]
    splits = grouped_split(registry_rows + candidate_rows, seed)
    manifest = {"artifact": ARTIFACT, "pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "seed": seed, "pilot_only": True, "paraphrases_human_approved": False,
                "split_strategy": "connected source roots, canonical meanings and normalized text",
                "source_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
                "source_export_batch_id": export["batch_id"], "registry_example_ids": sorted(r["example_id"] for r in registry_rows),
                "registry_example_count": len(registry_rows), "candidate_input_count": len(reviewed),
                "candidate_included_count": len(candidate_rows), "excluded": dict(sorted(excluded.items())),
                "note": "Pilot only; external paraphrases and suggested repairs are not human-approved.",
                "splits": {}}
    for name, rows in splits.items():
        manifest["splits"][name] = {"count": len(rows), "sha256": text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
                                     "provenance_counts": dict(sorted(Counter(r["provenance"] for r in rows).items()))}
    new_directory(output)
    for name, rows in splits.items(): write_json(output / f"{name}.json", rows)
    write_json(output / "manifest.json", manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path); parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    manifest = prepare(args.csv, ROOT / "artifacts/datasets/paraphrase-review-580/four-request-export.json",
                       ROOT / "artifacts/datasets/paraphrase-review-580/review.csv", load_registry(ROOT / "data/registry"), args.output, args.seed)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__": main()
