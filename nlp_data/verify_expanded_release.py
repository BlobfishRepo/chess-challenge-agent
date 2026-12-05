"""Reproduce the published expanded split and check trainer composition."""
import json
from pathlib import Path

from chess_app.nlp.composition import (
    compose_registry_datasets, compose_training_datasets, holdout_key_builder, resolve_nlp_dataset,
)
from chess_app.nlp.deterministic_profiles import grammar_identity
from chess_app.nlp.finalization import assign_splits
from chess_app.nlp.training import tokenize_examples
from chess_app.registry.releases import resolve_dataset_release, write_dataset_reference
from chess_app.registry.storage import load_registry
from nlp_data.finalize_expanded import OUTPUT, REGISTRY, TOKENIZER
from nlp_data.publish_generic_core import read


def main():
    recorded = read(OUTPUT / "split-manifest.json")
    release = recorded["release"]
    dataset_id = release["dataset_id"]
    snapshot = load_registry(REGISTRY)
    assert release in snapshot.datasets
    manifest, splits = resolve_nlp_dataset(snapshot, dataset_id)
    registry_examples = {row["example_id"]: row for row in snapshot.examples}
    split_rows = [{**registry_examples[row["example_id"]], **row}
                  for name in ("train", "validation") for row in splits[name]]
    key_for = holdout_key_builder(snapshot)

    def grouped_keys(row):
        family = recorded["mapping"][row["example_id"]]["contrast_family_id"]
        return key_for(row) | ({"contrast:" + family} if family else set())

    assert assign_splits(split_rows, grouped_keys, seed=release["seed"]) == {
        row["example_id"]: row["split"] for row in release["examples"]}
    composition, effective = compose_registry_datasets(REGISTRY, ["DS000009", dataset_id],
                                                        ["DS000009", dataset_id, "core-nlp"])
    assert composition == read(OUTPUT / "dataset-composition.json")
    release_ids = set(recorded["mapping"])
    expanded_grammars = {grammar_identity(row["target"]["rules"][0]) for row in split_rows}
    for annotation in snapshot.annotations:
        # Grammars from legacy malformed labels cannot match a valid AST.
        if not annotation.get("grammar") or annotation.get("import_batch") == "expanded-first-pass":
            continue
        try:
            identity = grammar_identity(annotation["grammar"])
        except ValueError:
            continue
        assert identity not in expanded_grammars
    assert release_ids == {row["example_id"] for row in split_rows}
    reference = OUTPUT / "registry-reference"
    if not reference.exists():
        write_dataset_reference(reference, REGISTRY, dataset_id, Path.cwd())
    generic = Path("docs/generic-core/finalization")
    prepared, prepared_rows = compose_training_datasets([generic, reference], registry_root=REGISTRY)
    assert prepared["combined_train_sha256"] == composition["combined_train_sha256"]
    assert len(prepared_rows["validation"]) + 60 == len(effective["validation"])
    assert any(row["source"] == dataset_id + ":validation" for row in prepared["resolved_holdouts"])
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(TOKENIZER.parent), local_files_only=True)
    encoded = {key: tokenize_examples(effective[key], tokenizer, 256, 384)
               for key in ("train", "validation")}
    # Resolve the agent release through its original entry point. Its fixed
    # counts are checked here without displaying any held-out records.
    _, core = resolve_dataset_release(snapshot, "DS000008")
    assert [len(core[key]) for key in ("train", "validation", "test")] == [50, 10, 10]
    print(json.dumps({"manifest": manifest, "effective": {key: len(rows) for key, rows in effective.items()},
                      "split_replay": "identical", "tokenized": {key: len(rows) for key, rows in encoded.items()},
                      "prepared_reference_verified": True}, indent=2))


if __name__ == "__main__":
    main()
