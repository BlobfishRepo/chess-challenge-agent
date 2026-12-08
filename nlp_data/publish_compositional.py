"""Verify and publish the frozen Compositional Synthesis realization population."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from statistics import mean, median

from chess_app.grammar import parse_challenge
from chess_app.nlp.causal import tokenize_causal_examples
from chess_app.nlp.composition import (
    compose_registry_datasets, holdout_key_builder, registry_holdout_rows,
)
from chess_app.nlp.compositional import structure
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.deterministic_profiles import normalized_wording
from chess_app.registry.datasets import create_evaluation_collection, next_prefixed_id
from chess_app.registry.storage import RegistryPaths, load_registry, write_jsonl_atomic
from chess_app.registry.synthetic import ingest_synthetic_rows
from chess_app.registry.validation import validate_registry


ROOT = Path("artifacts/synthesis/compositional/final-v2")
REGISTRY = Path("data/registry")
BASELINE = ["DS000009", "DS000010"]
PURPOSE = "compositional_synthesis_nlp"
LEDGERS = ("challenges", "text_variants", "annotations", "examples", "datasets")
SPLITS = {"train": 1488, "familiar_validation": 131, "compositional_validation": 128}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def realization_rows(snapshot, previous_train):
    frozen = {row["target_id"]: row for row in read(ROOT / "target-realization-export.json")["targets"]}
    manifest = read(ROOT / "realizations/completion-manifest.json")
    families = read(ROOT / "contrast-families.json")
    require(len(families) == 142 and len(frozen) == 1747, "Wrong frozen population")
    require([e["batch_number"] for e in manifest["batches"]] == list(range(1, 19)), "Wrong batch coverage")
    target_splits = Counter(row["provisional_split"] for row in frozen.values())
    require(target_splits == SPLITS, "Wrong frozen split counts")
    shapes = {structure(parse_challenge(row["target"]["rules"][0])) for row in previous_train}
    shapes.update(structure(parse_challenge(row["grammar"])) for row in frozen.values()
                  if row["provisional_split"] == "train")
    key_for = holdout_key_builder(snapshot)
    holdouts = list(registry_holdout_rows(snapshot))
    protected = {key for _, rows in holdouts for row in rows for key in key_for(row)}
    protected_words = {normalized_wording(row["text"]) for _, rows in holdouts for row in rows}
    seen = set()
    location = {}
    rows = []
    for entry in manifest["batches"]:
        n = entry["batch_number"]
        require(entry["completion_status"] == "complete", f"Unfinished batch {n}")
        response = read(Path(entry["finalized_response_path"]))
        source = read(ROOT / f"batches/batch-{n:03}.json")
        require(response["schema"] == "target-realization-response-v1"
                and entry["batch_id"] == source["batch_id"] == response["batch_id"], f"Bad batch identity {n}")
        ids = {row["target_id"] for row in source["targets"]}
        # Batch 004's first twenty frozen targets were completed before the external handoff.
        codex_four = {row["target_id"] for row in source["targets"][:20]} if n == 4 else set()
        require(len(ids) == len(response["targets"]) == entry["expected_target_count"]
                and ids == {row["target_id"] for row in response["targets"]}, f"Bad coverage for batch {n}")
        for item in response["targets"]:
            tid = item["target_id"]
            require(tid not in location, f"Duplicate target {tid}")
            location[tid] = n
            target = frozen[tid]
            grammar, split = target["grammar"], target["provisional_split"]
            require(text_hash(grammar) == target["grammar_sha256"] == item["grammar_sha256"],
                    f"Grammar hash mismatch for {tid}")
            if split != "train":
                require((structure(parse_challenge(grammar)) in shapes) == (split == "familiar_validation"),
                        f"Structure split mismatch for {tid}")
            require(len(item["wordings"]) == 3 and not item.get("semantic_concerns"),
                    f"Unresolved or incomplete target {tid}")
            author = "ChatGPT" if n in (5, 6) or (n == 4 and tid not in codex_four) else "Codex"
            for number, wording in enumerate(item["wordings"], 1):
                norm = normalized_wording(wording)
                require(norm and norm not in seen and norm not in protected_words
                        and norm != normalized_wording(target["controlled_description"]),
                        f"Duplicate or controlled wording for {tid}")
                seen.add(norm)
                row = {"example_id": f"compositional-final-v2:{tid}:{number}", "group_id": tid,
                       "meaning_id": tid, "text": wording, "text_sha256": text_hash(wording),
                       "target": TranslationResult("translated", (grammar,)).to_dict(),
                       "provenance": "external_paraphrase", "review_status": "machine_checked",
                       "human_reviewed": False, "fixtures": [],
                       "source_category": "external_unverified_paraphrase",
                       "parent_example_id": tid, "annotator": author,
                       "generation": {"frozen_target_id": tid, "grammar_sha256": item["grammar_sha256"],
                                      "batch_id": entry["batch_id"], "wording_index": number,
                                      "provisional_split": split,
                                      "contrast_memberships": target["contrast_memberships"],
                                      "method": "llm_grammar_realization", "realization_author": author}}
                require(not (key_for(row) & protected), f"Protected holdout overlap for {tid}")
                rows.append(row)
    require(location.keys() == frozen.keys(), "Population coverage mismatch")
    for family in families:
        require(len({location[tid] for tid in family["members"]}) == 1
                and len({frozen[tid]["provisional_split"] for tid in family["members"]}) == 1
                and all(family["id"] in {m["id"] for m in frozen[tid]["contrast_memberships"]}
                        for tid in family["members"]), f"Broken contrast family {family['id']}")
    return rows


def stage(snapshot):
    _, baseline = compose_registry_datasets(REGISTRY, BASELINE, BASELINE + ["core-nlp"], snapshot=snapshot)
    rows = realization_rows(snapshot, baseline["train"])
    sources = {row["example_id"]: row for row in rows}
    require(not any(d.get("purpose") == PURPOSE for d in snapshot.datasets), "Release already exists")
    proposed, report = ingest_synthetic_rows(snapshot, rows, run_id="compositional-final-v2")
    require(report["created_count"] == len(rows) and not report["reused_count"], "Unexpected ingestion counts")
    ids = {name: [] for name in SPLITS}
    members = []
    annotations = {r["annotation_id"]: r for r in proposed.annotations}
    for row in proposed.examples[len(snapshot.examples):]:
        source = sources[row["legacy_example_id"]]
        meta = source["generation"]
        split = meta["provisional_split"]
        ids[split].append(row["example_id"])
        row["parent_example_id"] = meta["frozen_target_id"]
        annotation = annotations[row["annotation_id"]]
        annotation["notes"] = "LLM realization of an existing frozen grammar. Machine-reviewed; no individual human approval."
        annotation["source_reference"].update(meta)
        members.append({**{key: row[key] for key in ("example_id", "challenge_id", "root_id")},
                        "split": "train" if split == "train" else "validation"})
    release_id = next_prefixed_id(proposed.datasets, "dataset_id", "DS")
    release = {"dataset_id": release_id, "name": "Compositional Synthesis", "purpose": PURPOSE,
               "collection_kind": "training_release", "grammar_version": "1.1.0",
               "created_at": datetime.now(timezone.utc).isoformat(), "tags": ["nlp", "compositional-synthesis"],
               "split_strategy": "frozen_target_and_contrast_group", "split_mode": "train_validation",
               "allow_root_split_override": False, "seed": 20261204,
               "generation_config": {"nlp_holdout": True, "source": "compositional-final-v2",
                                     "human_reviewed": False},
               "manifest_hash": text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True)),
               "examples": members}
    proposed.datasets.append(release)
    validation_ids = []
    for split, label in (("familiar_validation", "Familiar Structures"),
                         ("compositional_validation", "Held-out Structures")):
        collection = create_evaluation_collection(
            proposed, example_ids=ids[split], name=f"Compositional Synthesis — {label}",
            evaluation_role="target", tags=["nlp", "compositional-synthesis"],
            generation_config={"nlp_holdout": True, "source_dataset_id": release_id,
                               "provisional_split": split})
        proposed.datasets.append(collection)
        validation_ids.append(collection["dataset_id"])
    train = BASELINE + [release_id]
    validation = BASELINE + validation_ids + ["core-nlp"]
    integrity = validate_registry(proposed)
    require(integrity["valid"], str(integrity["errors"]))
    composition, data = compose_registry_datasets(REGISTRY, train, validation, snapshot=proposed)
    require(len(data["train"]) == 6093 and len(data["validation"]) == 1018 and not data["test"],
            "Effective composition differs from expected counts")
    counts = {k: len(v) for k, v in composition["validation_membership"].items()}
    require([counts[k] for k in validation] == [67, 114, 393, 384, 60], "Wrong validation memberships")
    return proposed, composition, data, train, validation


def token_stats(data, model):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    stats = {}
    for split in ("train", "validation"):
        encoded = tokenize_causal_examples(data[split], tokenizer, 512, 384)
        stats[split] = {}
        for name, values in (
            ("prompt", [row["prompt_tokens"] for row in encoded]),
            ("completion_with_eos", [row["completion_tokens"] for row in encoded]),
            ("sequence", [len(row["input_ids"]) for row in encoded]),
        ):
            stats[split][name] = {"min": min(values), "median": median(values),
                                  "mean": round(mean(values), 2), "max": max(values)}
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    paths = RegistryPaths(REGISTRY)
    before = {key: getattr(paths, key).read_bytes() for key in LEDGERS}
    snapshot = load_registry(REGISTRY)
    proposed, composition, data, train, validation = stage(snapshot)
    print("Validated staged registry and composed splits.", flush=True)
    stats = token_stats(data, args.model)
    summary = {"published": args.apply, "training_dataset_ids": train, "validation_dataset_ids": validation,
               "training_examples": len(data["train"]), "validation_examples": len(data["validation"]),
               "validation_counts": {k: len(v) for k, v in composition["validation_membership"].items()},
               "token_stats": stats, "optimizer_updates_per_epoch": (len(data["train"]) + 3) // 4,
               "model": args.model.as_posix()}
    if args.apply:
        require(all(getattr(paths, key).read_bytes() == data for key, data in before.items()),
                "Registry changed during verification")
        for key in LEDGERS:
            old, new = getattr(snapshot, key), getattr(proposed, key)
            require(new[:len(old)] == old, f"Existing ledger rows changed: {key}")
        for key in LEDGERS:
            write_jsonl_atomic(getattr(paths, key), getattr(proposed, key))
        actual, _ = compose_registry_datasets(REGISTRY, train, validation)
        require(actual == composition, "Published configuration differs from verified staging")
        with (ROOT / "realizations/publication.json").open("x", encoding="utf-8") as file:
            json.dump({"summary": summary, "composition": composition}, file, ensure_ascii=False, indent=2)
            file.write("\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
