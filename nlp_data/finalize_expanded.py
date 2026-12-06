"""Review, stage, and publish the expanded synthesis release."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import re
from types import SimpleNamespace

from tokenizers import Tokenizer

from chess_app.nlp.composition import (
    _protect_snapshot, compose_registry_datasets, holdout_key_builder, registry_holdout_rows,
    resolve_nlp_dataset,
)
from chess_app.nlp.contracts import TranslationResult, text_hash
from chess_app.nlp.deterministic import import_paraphrases, registry_rows
from chess_app.nlp.deterministic_profiles import measure, normalized_wording
from chess_app.nlp.finalization import assign_splits
from chess_app.nlp.model import input_prompt
from chess_app.nlp.training import add_grammar_tokens
from chess_app.registry.datasets import next_prefixed_id
from chess_app.registry.storage import RegistryPaths, load_registry
from chess_app.registry.synthetic import ingest_synthetic_rows
from chess_app.registry.validation import validate_registry
from nlp_data.publish_generic_core import append_release, read
from nlp_data.review_expanded_run import write

SOURCE = Path("artifacts/nlp/review-evidence/expanded-synthesis/full-run")
OUTPUT = Path("artifacts/nlp/review-evidence/expanded-synthesis/finalization")
INBOX = Path("data_collection/inbox/expanded_paraphrases.json")
REGISTRY = Path("data/registry")
TOKENIZER = Path("runs/generic-core-base-native-30ep-20261205/best/tokenizer.json")
PURPOSE = "expanded_synthesis_nlp"


def reviewed_wording(source, index, text):
    # Shared patterns were reviewed against the grammar and all instances.
    if index == 1 and "capture by " in text and "CAPTURED_TYPE" in source["grammar"]:
        return None, "ambiguous captured piece versus capturing piece"
    if index == 0 and source["family"] == "logic" and "give check with" in text:
        return None, "may exclude discovered checks by a move of the specified type"
    revised = re.sub(r"After each occurrence of ([^,]+),", r"Each time \1,", text)
    revised = revised.replace("are undefended must hold", "must be undefended")
    revised = revised.replace("a move after which you move a bishop", "a bishop move by you")
    revised = revised.replace("a move after which either player makes a capture", "a capture by either player")
    revised = revised.replace("when the capturing side is either player", "for either player")
    revised = revised.replace("when the capturing side is your opponent", "by your opponent")
    revised = revised.replace("when the capturing side is you", "by you")
    return revised, None


def prepare(snapshot):
    batch = read(SOURCE / "proposal-batch.json")
    export = read(SOURCE / "paraphrase-export.json")
    supplied = read(INBOX)
    originals = {row["example_id"]: row for row in batch["examples"]}
    ids = [row["example_id"] for row in export["examples"]]
    responses = {row["example_id"]: row for row in supplied["examples"]}
    assert supplied["source_batch_id"] == export["batch_id"] and supplied["source_schema"] == export["schema"]
    assert len(responses) == len(supplied["examples"]) == len(ids) and ids and set(ids) == responses.keys()
    keys_for = holdout_key_builder(snapshot)
    holdouts = set().union(*(keys_for(row) for _, rows in registry_holdout_rows(snapshot) for row in rows))
    seen = {normalized_wording(row["text"]) for row in snapshot.text_variants}
    original_words = {normalized_wording(row["text"]) for row in originals.values()}
    assert not original_words & seen and len(original_words) == len(originals)
    seen.update(original_words)
    native = Tokenizer.from_file(str(TOKENIZER))
    aware = Tokenizer.from_file(str(TOKENIZER))
    add_grammar_tokens(aware)
    decisions, additions = [], []
    for item in export["examples"]:
        eid = item["example_id"]
        src, response = originals[eid], responses[eid]
        for field in ("grammar_sha256", "text_sha256"):
            assert response[field] == item[field] == src[field]
        assert len(response["paraphrases"]) == item["requested_count"]
        pending = []
        for index, wording in enumerate(response["paraphrases"]):
            revised, reason = reviewed_wording(src, index, wording)
            record = {"source_example_id": eid, "source_text_sha256": src["text_sha256"],
                      "grammar_sha256": src["grammar_sha256"], "contrast_family_id": src.get("contrast_family_id"),
                      "proposal_index": index, "supplied_wording": wording, "final_wording": revised}
            decisions.append(record)
            if reason:
                record.update(decision="semantic_rejection", reason=reason)
                continue
            if keys_for(dict(src, text=revised, group_id=eid, parent_example_id=eid,
                             target=TranslationResult("translated", (src["grammar"],)).to_dict())) & holdouts:
                record.update(decision="holdout_rejection", reason="active holdout overlap")
                continue
            if normalized_wording(revised) in seen:
                record.update(decision="duplicate", reason="normalized wording already exists")
                continue
            pending.append(record)
        if pending:
            response_batch = {"schema": "paraphrase-response-v1", "batch_id": export["batch_id"],
                              "examples": [{"example_id": eid, "grammar_sha256": src["grammar_sha256"],
                                            "paraphrases": [record["final_wording"] for record in pending]}]}
            # The existing importer authenticates the entire targeted export. Supply
            # previously accepted wordings as additional registry-like duplicate inputs.
            extra_variants = [dict(row, text_variant_id=row["example_id"])
                              for row in (*originals.values(), *additions)]
            context = SimpleNamespace(text_variants=[*snapshot.text_variants, *extra_variants],
                                      annotations=snapshot.annotations, challenges=snapshot.challenges)
            imported = import_paraphrases(dict(batch, examples=[originals[key] for key in ids]),
                                           export, response_batch, snapshot=context)
            imported_by_text = {row["text"]: row for row in imported["examples"]}
            for record in pending:
                wording = record["final_wording"]
                row = imported_by_text.pop(wording, None)
                identity = normalized_wording(wording)
                if row is None or identity in seen:
                    record.update(decision="duplicate", reason="duplicate or near-duplicate under existing importer")
                    continue
                record.update(decision="accepted" if wording == record["supplied_wording"] else "corrected",
                              example_id=row["example_id"])
                row["paraphrase_source"] = {"batch_id": export["batch_id"], **record}
                additions.append(row)
                seen.add(identity)
    enriched = dict(batch, examples=[*batch["examples"], *additions])
    for row in enriched["examples"]:
        target = TranslationResult("translated", (row["grammar"],)).to_dict()
        assert row["registry_eligible"] and measure(row["grammar"], native, aware) == {
            k: row[k] for k in ("native_tokens", "grammar_aware_tokens", "serialized_bytes")}
        assert max(row["native_tokens"], row["grammar_aware_tokens"]) <= 384 and row["serialized_bytes"] <= 512
        assert max(len(t.encode(input_prompt(row["text"])).ids) for t in (native, aware)) <= 256
        assert not keys_for(dict(row, group_id=row["example_id"], target=target)) & holdouts
    return enriched, decisions, additions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    paths = RegistryPaths(REGISTRY)
    ledgers = {field: getattr(paths, field).read_bytes() for field in
               ("challenges", "text_variants", "annotations", "examples", "datasets")}
    snapshot = load_registry(REGISTRY)
    assert not any(row.get("purpose") == PURPOSE for row in snapshot.datasets)
    batch, decisions, additions = prepare(snapshot)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write(OUTPUT / "paraphrase-review.json", decisions)
    write(OUTPUT / "final-proposal-batch.json", batch)
    for name, rows in (("accepted-paraphrases", additions), ("rejected-paraphrases",
                       [row for row in decisions if row["decision"] not in {"accepted", "corrected"}])):
        with (OUTPUT / f"{name}.jsonl").open("x", encoding="utf-8") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
    print("Completed wording and holdout checks", Counter(row["decision"] for row in decisions), flush=True)
    proposed, report = ingest_synthetic_rows(snapshot, registry_rows(batch), run_id="expanded-first-pass")
    assert report["created_count"] == len(batch["examples"]) and report["reused_count"] == 0
    assert report["integrity"]["valid"]
    assert report["integrity"]["warnings"] == validate_registry(snapshot)["warnings"]
    mapping, split_rows = {}, []
    old = len(snapshot.examples)
    variants = {row["text_variant_id"]: row for row in proposed.text_variants}
    for example in proposed.examples[old:]:
        row = example["synthetic_generation"]["proposal"]
        eid = example["example_id"]
        mapping[eid] = {key: example[key] for key in
                        ("example_id", "challenge_id", "root_id", "annotation_id", "text_variant_id")}
        mapping[eid].update(proposal_id=row["example_id"], parent_proposal_id=row.get("parent_example_id"),
                            contrast_family_id=row.get("contrast_family_id"), tier=row["complexity"]["tier"],
                            family=row["family"])
        split_rows.append(dict(example, group_id="root:" + example["root_id"],
                               text=variants[example["text_variant_id"]]["text"],
                               target=TranslationResult("translated", (row["grammar"],)).to_dict()))
    key_for = holdout_key_builder(proposed)

    def grouped_keys(row):
        keys = key_for(row)
        family = mapping[row["example_id"]]["contrast_family_id"]
        return keys | ({"contrast:" + family} if family else set())

    assignments = assign_splits(split_rows, grouped_keys, seed=2026)
    members = [{**{key: value[key] for key in ("example_id", "challenge_id", "root_id")},
                "split": assignments[eid]} for eid, value in sorted(mapping.items())]
    train_keys = set().union(*(grouped_keys(r) for r in split_rows if assignments[r["example_id"]] == "train"))
    validation_keys = set().union(*(grouped_keys(r) for r in split_rows if assignments[r["example_id"]] == "validation"))
    assert not train_keys & validation_keys
    dataset_id = next_prefixed_id(proposed.datasets, "dataset_id", "DS")
    release = {"dataset_id": dataset_id, "name": "Expanded Synthesis", "purpose": PURPOSE,
               "collection_kind": "training_release", "grammar_version": "1.1.0",
               "description": "Expanded chess challenge translation with family-disjoint validation.",
               "created_at": datetime.now(timezone.utc).isoformat(), "tags": ["nlp", "expanded-synthesis"],
               "split_strategy": "grouped_by_root_and_grammar", "split_mode": "train_validation",
               "seed": 2026, "allow_root_split_override": False,
               "generation_config": {"nlp_holdout": True, "validation_fraction": .10,
                                     "split_algorithm": "connected-holdout-keys-greedy-coverage-v1",
                                     "run_id": "expanded-first-pass"},
               "manifest_hash": text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True)),
               "examples": members}
    proposed.datasets.append(release)
    composition, splits = compose_registry_datasets(REGISTRY, ["DS000009", dataset_id],
                                                    ["DS000009", dataset_id, "core-nlp"], snapshot=proposed)
    manifest, expanded = resolve_nlp_dataset(proposed, dataset_id)
    try:
        _protect_snapshot(proposed, [(Path("prepared-leak-probe"), {}, expanded["validation"][:1])], [], ())
    except ValueError as error:
        if "Protected holdout overlap" not in str(error):
            raise
    else:
        raise ValueError("Prepared composition failed to protect expanded validation")
    assert not splits["test"] and len(composition["validation_membership"]["core-nlp"]) == 60
    write(OUTPUT / "split-manifest.json", {"release": release, "mapping": mapping})
    write(OUTPUT / "dataset-composition.json", composition)
    write(OUTPUT / "ingestion-results.json", {"dry_run": report, "mapping": mapping})
    summary = {"dataset_id": dataset_id, "name": release["name"], "examples": len(batch["examples"]),
               "decisions": dict(Counter(row["decision"] for row in decisions)),
               "splits": {name: {"examples": len(rows), "targets": len({r["target"]["rules"][0] for r in rows}),
                                 "tiers": dict(Counter(mapping[r["example_id"]]["tier"] for r in rows)),
                                 "families": len({mapping[r["example_id"]]["contrast_family_id"] for r in rows} - {None})}
                          for name, rows in expanded.items()},
               "combined": {name: len(rows) for name, rows in splits.items()},
               "source_sha256": sha256(INBOX.read_bytes()).hexdigest()}
    print(json.dumps(summary, indent=2), flush=True)
    if args.apply:
        assert all(getattr(paths, field).read_bytes() == original for field, original in ledgers.items())
        # Append only the four new-row ledgers, then publish the already verified release.
        from chess_app.registry.storage import write_jsonl_atomic
        for field in ("challenges", "text_variants", "annotations", "examples"):
            assert getattr(proposed, field)[:len(getattr(snapshot, field))] == getattr(snapshot, field)
            write_jsonl_atomic(getattr(paths, field), getattr(proposed, field))
        append_release(paths.datasets, ledgers["datasets"], release)
        published = load_registry(REGISTRY)
        integrity = validate_registry(published)
        assert integrity["valid"] and published.datasets[-1] == release
        actual, _ = compose_registry_datasets(REGISTRY, ["DS000009", dataset_id],
                                               ["DS000009", dataset_id, "core-nlp"], snapshot=published)
        assert actual == composition
        summary["registry_integrity"] = integrity
    summary["published"] = args.apply
    write(OUTPUT / "summary.json", summary)


if __name__ == "__main__":
    main()
