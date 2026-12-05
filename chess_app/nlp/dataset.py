"""Source audit, separate annotations, and reproducible splits with leakage checks."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from typing import Any

import chess

from chess_app.grammar import EvaluationContext, evaluate_challenge
from chess_app.nlp.contracts import (GRAMMAR_VERSION, PIPELINE_VERSION, TranslationResult,
                                     meaning_key, normalize_text, text_hash)
from chess_app.nlp.io import new_directory, read_json, write_json
from chess_app.nlp.templates import TemplateTranslator


def eligible(record: dict) -> bool:
    return (record.get("reviewStatus") == "included" and record.get("isValidated") is True
            and not record.get("needsOversight", False)
            and isinstance(record.get("challengeText"), str) and bool(record["challengeText"].strip()))


def source_records(path: Path) -> list[dict]:
    rows = read_json(path)
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError("Source dataset must be an array of challenge objects")
    ids = [row.get("challengeId") for row in rows]
    if any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Source challenge IDs must be nonempty and unique")
    return rows


def audit_sources(path: Path) -> dict:
    rows = source_records(path)
    return {"source_path": str(path), "source_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "total": len(rows), "review_status_counts": dict(Counter(row.get("reviewStatus", "pending") for row in rows)),
            "eligible_reviewed_texts": sum(eligible(row) for row in rows),
            "records_with_grammar_fields": sum(any(key in row for key in ("grammar", "rules", "grammarAnnotation")) for row in rows),
            "note": "Text review is not grammar annotation. Capability support must be assessed per challenge."}


def make_queue(path: Path) -> list[dict]:
    translator = TemplateTranslator()
    return [{"example_id": row["challengeId"], "group_id": row["challengeId"],
             "text": row["challengeText"], "text_sha256": text_hash(row["challengeText"]),
             "provenance": "collected", "source_video_id": row.get("sourceVideoId"),
             "source_url": row.get("sourceUrl"), "review_status": "pending", "reviewer": None,
             "target": None, "fixtures": [], "candidate": translator.translate(row["challengeText"]).to_dict()}
            for row in source_records(path) if eligible(row)]


def validate_fixture(case: Any) -> tuple[chess.Board, chess.Move, chess.Color]:
    if not isinstance(case, dict) or set(case) != {"fen", "move", "self_color", "violated"}:
        raise ValueError("Fixtures require fen, move, self_color, and violated")
    if case["self_color"] not in ("white", "black") or type(case["violated"]) is not bool:
        raise ValueError("Fixture self_color must be white/black and violated must be Boolean")
    board = chess.Board(case["fen"])
    if not board.is_valid():
        raise ValueError(f"Fixture contains an invalid chess position: {case['fen']}")
    move = chess.Move.from_uci(case["move"])
    if move not in board.legal_moves:
        raise ValueError(f"Fixture move {move} is not legal")
    return board, move, case["self_color"] == "white"


def validate_example(row: Any, *, allow_registry_legacy: bool = False,
                     allow_registry_nlp_machine_checked: bool = False) -> dict:
    if not isinstance(row, dict):
        raise ValueError("Examples must be objects")
    for key in ("example_id", "group_id", "text", "text_sha256", "provenance", "review_status"):
        if not isinstance(row.get(key), str) or not row[key].strip():
            raise ValueError(f"Example requires nonempty {key}")
    if row["text_sha256"] != text_hash(row["text"]):
        raise ValueError(f"Text hash mismatch for {row['example_id']}")
    if row["provenance"] == "developer_seed":
        if row["review_status"] != "reference":
            raise ValueError("Developer seeds must be marked reference, not human approved")
    elif row["provenance"] == "collected":
        if row["review_status"] != "approved" or not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
            raise ValueError("Collected labels require approved status and a named reviewer")
    elif row["provenance"] == "human_annotation":
        if row["review_status"] == "approved":
            if row.get("human_reviewed") is not True:
                raise ValueError("Approved human annotations require explicit human review")
            if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
                raise ValueError("Approved human annotations require a named reviewer")
        elif row["review_status"] == "needs_review":
            if row.get("human_reviewed") is not False:
                raise ValueError("Draft human annotations must remain explicitly unreviewed")
            if row.get("reviewer") is not None and (not isinstance(row["reviewer"], str) or not row["reviewer"].strip()):
                raise ValueError("Draft reviewer must be null or a nonempty identifier")
        else:
            raise ValueError("Human annotations require approved or needs_review status")
        if row.get("annotation_origin") not in {"collected", "user_attachment", "user_table"}:
            raise ValueError("Human annotations require preserved annotation origin")
    elif row["provenance"] == "agent_annotation":
        if row["review_status"] == "approved":
            if row.get("human_reviewed") is not True:
                raise ValueError("Approved agent labels require explicit human review")
            if not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip():
                raise ValueError("Approved agent labels require a named reviewer")
        elif row["review_status"] not in {"machine_checked", "needs_review"} or row.get("human_reviewed") is not False:
            raise ValueError("Unapproved agent labels must remain machine_checked/needs_review")
        if not isinstance(row.get("annotator"), str) or not row["annotator"].strip():
            raise ValueError("Agent labels require a named AI annotator")
        if row.get("annotation_origin") not in {"collected", "user_attachment", "user_table", "agent_paraphrase"}:
            raise ValueError("Agent labels require an explicit input origin")
        if row["annotation_origin"] == "agent_paraphrase" and not row.get("parent_example_id"):
            raise ValueError("Agent paraphrases require parent provenance")
    elif row["provenance"] == "deterministic_synthetic":
        if row["review_status"] != "machine_checked" or row.get("human_reviewed") is not False:
            raise ValueError("Synthetic examples must remain machine_checked and not human reviewed")
        if row.get("source_category") != "deterministic_synthetic":
            raise ValueError("Synthetic examples require explicit source_category")
        generation = row.get("generation")
        validation = row.get("validation")
        if not isinstance(generation, dict) or not isinstance(generation.get("recipe_id"), str):
            raise ValueError("Synthetic examples require generation recipe provenance")
        if not isinstance(validation, dict) or validation.get("level") not in {
                "structural", "semantic_sanity", "evaluator_fixture", "human_reviewed"}:
            raise ValueError("Synthetic examples require an explicit validation level")
    elif row["provenance"] == "deterministic_proposal":
        if (row.get("review_status") != "approved" or row.get("human_reviewed") is not True
                or not isinstance(row.get("reviewer"), str) or not row["reviewer"].strip()):
            raise ValueError("Deterministic proposals require explicit human approval")
        if not isinstance(row.get("generation"), dict) or not row["generation"].get("recipe_id"):
            raise ValueError("Approved deterministic proposals require recipe provenance")
    elif row["provenance"] == "external_paraphrase":
        if row["review_status"] != "machine_checked" or row.get("human_reviewed") is not False:
            raise ValueError("External paraphrases must remain unreviewed")
        if row.get("source_category") != "external_unverified_paraphrase" or not row.get("parent_example_id"):
            raise ValueError("External paraphrases require source category and parent provenance")
    else:
        raise ValueError("Unknown example provenance")
    target = TranslationResult.from_dict(row.get("target"))
    if target.assumptions:
        raise ValueError("Resolve assumptions before approving a training example")
    fixtures = row.get("fixtures")
    if not isinstance(fixtures, list):
        raise ValueError("fixtures must be an array")
    if target.status == "translated":
        synthetic = row["provenance"] in {"deterministic_synthetic", "deterministic_proposal", "external_paraphrase"}
        unverified_draft = row["provenance"] in {"human_annotation", "agent_annotation"} and row["review_status"] == "needs_review"
        registry_legacy = allow_registry_legacy and row.get("registry_legacy_compatibility") is True
        registry_nlp_label = (allow_registry_nlp_machine_checked
                              and row.get("registry_nlp_machine_checked") is True
                              and row["provenance"] == "agent_annotation"
                              and row["review_status"] == "machine_checked"
                              and not fixtures)
        if (not synthetic and row["provenance"] != "human_annotation" and not unverified_draft
                and row.get("human_reviewed") is not True
                and not registry_legacy
                and not registry_nlp_label
                and {case.get("violated") for case in fixtures if isinstance(case, dict)} != {True, False}):
            raise ValueError("Translated labels require both violating and allowed fixtures")
        if (row["provenance"] == "human_annotation" or unverified_draft) and fixtures and {case.get("violated") for case in fixtures if isinstance(case, dict)} != {True, False}:
            raise ValueError("When draft/human annotations include fixtures, both violating and allowed cases are required")
        rules = target.compile()
        if synthetic and fixtures and {case.get("violated") for case in fixtures if isinstance(case, dict)} != {True, False}:
            raise ValueError("Synthetic fixture verification requires both violating and allowed cases")
        for case in fixtures:
            board, move, color = validate_fixture(case)
            actual = evaluate_challenge(rules, EvaluationContext(board, move, color)).violated
            if actual != case["violated"]:
                raise ValueError(f"Reference disagrees with fixture for {row['example_id']}: {case['move']}")
    elif fixtures:
        raise ValueError("Rejected challenges cannot have move fixtures")
    return row


def uses_collected_source(row: dict) -> bool:
    return (row["provenance"] == "collected"
            or (row["provenance"] in {"agent_annotation", "human_annotation"}
                and row.get("annotation_origin") == "collected"))


def check_source_annotations(rows: list[dict], sources: Path) -> None:
    current = {row["challengeId"]: row for row in source_records(sources)}
    for row in rows:
        if not uses_collected_source(row):
            continue
        source = current.get(row.get("source_challenge_id", row["example_id"]))
        if source is None or not eligible(source) or text_hash(source["challengeText"]) != row["text_sha256"]:
            raise ValueError(f"Stale or ineligible source annotation: {row['example_id']}")
        if row.get("source_video_id") != source.get("sourceVideoId"):
            raise ValueError(f"Source video mismatch: {row['example_id']}")


def leakage_keys(row: dict) -> list[str]:
    target = TranslationResult.from_dict(row["target"])
    keys = ["group:" + row["group_id"], "text:" + normalize_text(row["text"])]
    # Registry-aware datasets keep an entire root challenge family together.
    # Legacy rows lack this field and retain the established connected grouping.
    if row.get("root_id"):
        keys.append("root_challenge:" + row["root_id"])
    if target.status == "translated":
        keys.append("meaning:" + meaning_key(target))
    if row.get("source_video_id"):
        keys.append("video:" + row["source_video_id"])
    return keys


def grouped_split(rows: list[dict], seed: int) -> dict[str, list[dict]]:
    """Connected groups link declared families, identical text/targets, and source videos."""
    parent = list(range(len(rows)))

    def root(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    seen: dict[str, int] = {}
    for index, row in enumerate(rows):
        for key in leakage_keys(row):
            if key in seen:
                parent[root(index)] = root(seen[key])
            seen[key] = index
    groups: dict[int, list[dict]] = {}
    for index, row in enumerate(rows):
        groups.setdefault(root(index), []).append(row)
    chunks = sorted(groups.values(), key=lambda group: min(row["example_id"] for row in group))
    if len(chunks) < 3:
        raise ValueError("Need at least three independent groups for train/validation/test")
    # Stratify connected components when a status has enough independent groups.
    # Mixed-status families stay indivisible and form their own stratum.
    strata: dict[tuple[str, ...], list[list[dict]]] = {}
    for chunk in chunks:
        statuses = tuple(sorted({row["target"]["status"] for row in chunk}))
        strata.setdefault(statuses, []).append(chunk)
    result: dict[str, list[dict]] = {"train": [], "validation": [], "test": []}
    rng = random.Random(seed)
    for statuses in sorted(strata):
        groups_for_status = strata[statuses]
        rng.shuffle(groups_for_status)
        size = len(groups_for_status)
        n_test = max(1, round(size * .15)) if size >= 3 else 0
        n_val = max(1, round(size * .15)) if size >= 3 else 0
        result["test"].extend(row for group in groups_for_status[:n_test] for row in group)
        result["validation"].extend(row for group in groups_for_status[n_test:n_test + n_val] for row in group)
        result["train"].extend(row for group in groups_for_status[n_test + n_val:] for row in group)
    # If small strata could not populate a holdout, move a complete component.
    for name in ("validation", "test"):
        if not result[name]:
            train_ids = {row["example_id"] for row in result["train"]}
            candidates = [chunk for chunk in chunks if all(row["example_id"] in train_ids for row in chunk)]
            if len(candidates) <= 1:
                raise ValueError("Not enough independent groups to populate all splits")
            moved = candidates[-1]
            moved_ids = {row["example_id"] for row in moved}
            result[name] = moved
            result["train"] = [row for row in result["train"] if row["example_id"] not in moved_ids]
    return {name: sorted(group, key=lambda row: row["example_id"]) for name, group in result.items()}


def prepare_dataset(rows: list[dict], output: Path, seed: int = 0, sources: Path | None = None,
                    metadata: dict[str, Any] | None = None) -> dict:
    if not rows:
        raise ValueError("No labeled examples; annotate collected challenges or explicitly include seeds")
    for row in rows:
        try:
            validate_example(row)
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Invalid annotation {row.get('example_id', '(unknown)')}: {error}") from error
    if len({row["example_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate example IDs")
    if any(uses_collected_source(row) for row in rows):
        if sources is None:
            raise ValueError("Collected annotations require --sources for freshness checks")
        check_source_annotations(rows, sources)
    partitions = grouped_split(rows, seed)
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION, "seed": seed,
                "pilot_only": any(row["provenance"] in {"developer_seed", "agent_annotation"}
                                  or row.get("human_reviewed") is not True for row in rows),
                "human_reviewed_count": sum(row.get("human_reviewed") is True for row in rows),
                "unreviewed_count": sum(row.get("human_reviewed") is not True for row in rows),
                "provenance_counts": dict(Counter(row["provenance"] for row in rows)),
                "split_strategy": "connected groups by family, identical canonical target, text, source video; approximately 70/15/15 by group, stratified by status where possible",
                "splits": {}}
    if metadata is not None:
        if not isinstance(metadata, dict): raise ValueError("Preparation metadata must be an object")
        manifest["preparation"] = metadata
    serialized = {name: json.dumps(group, ensure_ascii=False, sort_keys=True) for name, group in partitions.items()}
    for name, group in partitions.items():
        manifest["splits"][name] = {"count": len(group), "sha256": text_hash(serialized[name]),
                                    "status_counts": dict(Counter(row["target"]["status"] for row in group))}
    manifest["warnings"] = [f"{name} has no {status} examples" for name, group in partitions.items()
                            for status in ("translated", "ambiguous", "unsupported")
                            if not any(row["target"]["status"] == status for row in group)]
    new_directory(output)
    for name, group in partitions.items():
        write_json(output / f"{name}.json", group)
    write_json(output / "manifest.json", manifest)
    return manifest


def load_prepared(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest = read_json(path / "manifest.json")
    if manifest.get("artifact") == "mixed_registry_paraphrase_baseline_v1":
        from chess_app.nlp.mixed_baseline import load_mixed_baseline
        return load_mixed_baseline(path, manifest)
    if manifest.get("artifact") == "registry_dataset_reference_v1":
        from chess_app.registry.releases import load_dataset_reference
        return load_dataset_reference(path, manifest, nlp_machine_checked=True)
    if str(manifest.get("protocol", "")).startswith("synthetic_"):
        from chess_app.nlp.synthetic import load_synthetic_prepared
        return load_synthetic_prepared(path, manifest)
    if manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("grammar_version") != GRAMMAR_VERSION:
        raise ValueError("Incompatible dataset version")
    splits = {name: read_json(path / f"{name}.json") for name in ("train", "validation", "test")}
    seen_keys: set[str] = set()
    seen_ids: set[str] = set()
    for name, rows in splits.items():
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Empty or invalid {name} split")
        if text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
        keys: set[str] = set()
        for row in rows:
            validate_example(row)
            if row["example_id"] in seen_ids:
                raise ValueError("Duplicate example IDs in dataset")
            seen_ids.add(row["example_id"])
            keys.update(leakage_keys(row))
        if seen_keys & keys:
            raise ValueError("Dataset leakage across splits")
        seen_keys.update(keys)
    return manifest, splits


def prepare_wording_dataset(splits: dict[str, list[dict]], output: Path, sources: Path) -> dict:
    """Explicit known-meaning experiment; never weaken the primary grouped split."""
    if set(splits) != {"train", "validation", "test"}:
        raise ValueError("Wording dataset requires train/validation/test")
    _check_wording_splits(splits)
    check_source_annotations([row for rows in splits.values() for row in rows], sources)
    manifest = {"pipeline_version": PIPELINE_VERSION, "grammar_version": GRAMMAR_VERSION,
                "protocol": "known_meaning_wording_v1", "human_reviewed": False,
                "source_sha256": hashlib.sha256(sources.read_bytes()).hexdigest(),
                "limitations": "Known grammar meanings deliberately overlap. Validation/test wording is AI-authored and shares parent meanings and fixtures. Not source-video-held-out or novel-rule generalization.",
                "splits": {name: {"count": len(rows),
                    "sha256": text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)),
                    "status_counts": dict(Counter(row["target"]["status"] for row in rows)),
                    "provenance_counts": dict(Counter(row["provenance"] for row in rows))}
                    for name, rows in splits.items()}}
    new_directory(output)
    for name, rows in splits.items():
        write_json(output / f"{name}.json", rows)
    write_json(output / "manifest.json", manifest)
    return manifest


def _check_wording_splits(splits: dict[str, list[dict]]) -> None:
    seen_ids, seen_texts = set(), set()
    parents = {row["example_id"]: row for row in splits["train"]}
    train_meanings = {meaning_key(TranslationResult.from_dict(row["target"])) for row in splits["train"]}
    for name in ("train", "validation", "test"):
        rows = splits[name]
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"Missing wording split: {name}")
        for row in rows:
            validate_example(row)
            text_key = normalize_text(row["text"])
            if row["example_id"] in seen_ids or text_key in seen_texts:
                raise ValueError("Duplicate ID or input wording across dataset")
            seen_ids.add(row["example_id"])
            seen_texts.add(text_key)
            if row.get("annotation_origin") == "agent_paraphrase":
                parent = parents.get(row["parent_example_id"])
                if parent is None or parent["text_sha256"] != row.get("parent_text_sha256"):
                    raise ValueError("Missing or stale paraphrase parent")
                if parent["group_id"] != row["group_id"]:
                    raise ValueError("Paraphrase changed the declared rule family")
                if meaning_key(TranslationResult.from_dict(parent["target"])) != meaning_key(TranslationResult.from_dict(row["target"])):
                    raise ValueError("Paraphrase changed the declared meaning")
            if name != "train" and meaning_key(TranslationResult.from_dict(row["target"])) not in train_meanings:
                raise ValueError("Known-meaning evaluation contains an untrained target")


def load_wording_prepared(path: Path) -> tuple[dict, dict[str, list[dict]]]:
    manifest = read_json(path / "manifest.json")
    if manifest.get("protocol") != "known_meaning_wording_v1" or manifest.get("pipeline_version") != PIPELINE_VERSION or manifest.get("grammar_version") != GRAMMAR_VERSION:
        raise ValueError("Incompatible known-meaning dataset")
    splits = {name: read_json(path / f"{name}.json") for name in ("train", "validation", "test")}
    for name, rows in splits.items():
        if text_hash(json.dumps(rows, ensure_ascii=False, sort_keys=True)) != manifest["splits"][name]["sha256"]:
            raise ValueError(f"Dataset hash mismatch: {name}")
    _check_wording_splits(splits)
    return manifest, splits
