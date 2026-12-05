"""Validate, split, and optionally publish the reviewed Generic Core inventory."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import tempfile

from chess_app.nlp.composition import (
    CORE_NLP, GENERIC_CORE_PURPOSE, compose_registry_datasets,
    holdout_key_builder, registry_holdout_rows, resolve_nlp_dataset,
)
from chess_app.nlp.contracts import MAX_GRAMMAR_BYTES, parse_model_output, text_hash
from chess_app.nlp.deterministic_profiles import grammar_identity
from chess_app.nlp.finalization import assign_splits, structural_features
from chess_app.nlp.model import input_prompt
from chess_app.nlp.training import add_grammar_tokens
from chess_app.registry.datasets import next_prefixed_id
from chess_app.registry.releases import _training_row
from chess_app.registry.storage import RegistryPaths, load_registry
from chess_app.registry.validation import validate_registry


SEED = 20261204
NAME = "Generic Core"
INPUT_LIMIT, OUTPUT_LIMIT = 256, 384


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def append_release(path, original, release):
    """Atomically append membership while retaining original ledger bytes."""
    newline = b"\r\n" if original.endswith(b"\r\n") else b"\n"
    if original and not original.endswith(b"\n"):
        raise ValueError("Existing dataset ledger must end with a newline")
    encoded = json.dumps(release, ensure_ascii=False, sort_keys=True).encode("utf-8")
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + ".", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(original + encoded + newline)
    try:
        if path.read_bytes() != original:
            raise ValueError("Dataset ledger changed during finalization")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_tokenizers(small, base):
    from transformers import AutoTokenizer

    result = {}
    for model, path in (("small", small), ("base", base)):
        for mode in ("native", "grammar"):
            tokenizer = AutoTokenizer.from_pretrained(str(path.resolve().parent), local_files_only=True)
            if mode == "grammar":
                add_grammar_tokens(tokenizer)
            result[f"{model}_{mode}"] = tokenizer
    return result


def tokenizer_audit(row, tokenizers):
    target = row["target"]["rules"][0]
    lengths = {}
    for name, tokenizer in tokenizers.items():
        labels = tokenizer("TRANSLATED\n" + target, truncation=False)["input_ids"]
        prompted = tokenizer(input_prompt(row["text"]), truncation=False)["input_ids"]
        if len(labels) > OUTPUT_LIMIT or len(prompted) > INPUT_LIMIT:
            raise ValueError(f"{name}: exceeds input/output token budget")
        if tokenizer.unk_token_id is not None and tokenizer.unk_token_id in labels:
            raise ValueError(f"{name}: unknown token in target")
        if parse_model_output(tokenizer.decode(labels, skip_special_tokens=True)).grammar != target:
            raise ValueError(f"{name}: lossy target round trip")
        lengths[name] = {"input": len(prompted), "output": len(labels)}
    return lengths


def split_statistics(rows, variants, lengths):
    grammars = {}
    rule_counts, function_counts = Counter(), Counter()
    compound = 0
    for row in rows:
        grammar = row["target"]["rules"][0]
        rules, functions, is_compound = structural_features(grammar)
        grammars[grammar_identity(grammar)] = (rules, functions, is_compound)
        rule_counts.update(rules)
        function_counts.update(functions)
        compound += is_compound

    def distribution(values):
        values = sorted(values)
        return {"min": values[0], "median": values[(len(values)-1)//2],
                "p90": values[round((len(values)-1)*.9)], "max": values[-1]}

    token_lengths = {
        model: {kind: distribution([lengths[r["example_id"]][model][kind] for r in rows])
                for kind in ("input", "output")}
        for model in next(iter(lengths.values()))
    }
    return {"examples": len(rows), "root_families": len({r["root_id"] for r in rows}),
            "unique_grammars": len(grammars), "compound_examples": compound,
            "compound_grammars": sum(x[2] for x in grammars.values()),
            "paraphrases": sum(variants[r["text_variant_id"]]["variant_type"] == "paraphrase" for r in rows),
            "rules_by_example": dict(rule_counts), "functions_by_example": dict(function_counts),
            "rules_by_grammar": dict(Counter(k for rules, _, _ in grammars.values() for k in rules)),
            "functions_by_grammar": dict(Counter(k for _, fs, _ in grammars.values() for k in fs)),
            "token_lengths": token_lengths,
            "serialized_bytes": distribution([len(r["target"]["rules"][0].encode("utf-8")) for r in rows])}


def prepare(snapshot, candidates, tokenizers):
    core_manifest, core = resolve_nlp_dataset(snapshot, CORE_NLP)
    keys_for = holdout_key_builder(snapshot)
    protected = {}
    for name, rows in registry_holdout_rows(snapshot):
        for row in rows:
            for key in keys_for(row):
                protected.setdefault(key, set()).add((name, row["example_id"]))
    examples = {r["example_id"]: r for r in snapshot.examples}
    annotations = {r["annotation_id"]: r for r in snapshot.annotations}
    variants = {r["text_variant_id"]: r for r in snapshot.text_variants}
    retained, excluded, lengths = [], [], {}
    for row in candidates:
        eid = row.get("example_id")
        grammar = row["canonical_grammar"]
        identity = {k: row.get(k) for k in ("example_id", "annotation_id", "challenge_id", "root_id",
                                             "text_variant_id", "local_id", "exact_wording")}
        if len(grammar.encode("utf-8")) > MAX_GRAMMAR_BYTES:
            excluded.append({**identity, "disposition": "deferred",
                             "reason": "Shared registry and NLP translation contract exceeds 512 bytes",
                             "bytes": len(grammar.encode("utf-8"))})
            continue
        e = examples.get(eid)
        a = annotations.get(row.get("annotation_id"))
        if (not e or not a or any(e[k] != row.get(k) for k in
                ("annotation_id", "text_variant_id", "challenge_id", "root_id"))
                or a.get("annotation_state") == "superseded" or a.get("status") != "translated"
                or a.get("assumptions") or a.get("grammar") != grammar
                or variants[e["text_variant_id"]]["text"] != row["exact_wording"]):
            excluded.append({**identity, "disposition": "deferred",
                             "reason": "Registry target or wording is missing, stale, superseded or ambiguous"})
            continue
        training_row = _training_row(snapshot, e, allow_nlp_machine_checked=True)
        matches = keys_for(training_row) & protected.keys()
        if matches:
            excluded.append({**identity, "disposition": "excluded", "reason": "Active holdout overlap",
                             "matches": [{"key": key, "protected": sorted(protected[key])}
                                         for key in sorted(matches)]})
            continue
        try:
            lengths[eid] = tokenizer_audit(training_row, tokenizers)
        except ValueError as error:
            excluded.append({**identity, "disposition": "deferred", "reason": str(error)})
            continue
        retained.append(training_row)
    assignments = assign_splits(retained, keys_for, seed=SEED)
    members = [{"example_id": e["example_id"], "challenge_id": e["challenge_id"],
                "root_id": e["root_id"], "split": assignments[e["example_id"]]}
               for e in sorted(retained, key=lambda e: e["example_id"])]
    release = {"dataset_id": next_prefixed_id(snapshot.datasets, "dataset_id", "DS"),
               "collection_kind": "training_release", "name": NAME,
               "description": "General NLP training and validation for chess challenge translation. Core supplies separate NLP evaluation.",
               "purpose": GENERIC_CORE_PURPOSE, "tags": ["generic-core", "nlp"],
               "created_at": datetime.now(timezone.utc).isoformat(), "grammar_version": "1.1.0",
               "split_strategy": "grouped_by_root_and_grammar", "split_mode": "train_validation",
               "seed": SEED, "generation_config": {"split_algorithm": "connected-holdout-keys-greedy-coverage-v1",
                                                  "validation_fraction": .10,
                                                  "core_manifest_hash": core_manifest["registry_manifest_hash"],
                                                  "candidate_inventory_hash": text_hash(json.dumps(candidates, sort_keys=True, ensure_ascii=False))},
               "examples": members, "manifest_hash": text_hash(json.dumps(members, ensure_ascii=False, sort_keys=True)),
               "allow_root_split_override": False}
    snapshot.datasets.append(release)
    integrity = validate_registry(snapshot)
    if not integrity["valid"]:
        raise ValueError(f"Registry validation failed: {integrity['errors'][:5]}")
    manifest, splits = resolve_nlp_dataset(snapshot, release["dataset_id"])
    keysets = {name: set().union(*(keys_for(row) for row in splits[name]))
               for name in ("train", "validation")}
    if keysets["train"] & keysets["validation"] or any(keys & protected.keys() for keys in keysets.values()):
        raise ValueError("Publication would violate split isolation")
    # Audit Core validation readiness. Test rows are kept as untouched memberships.
    for row in core["validation"]:
        tokenizer_audit(row, tokenizers)
    return release, manifest, excluded, {name: split_statistics(splits[name], variants, lengths)
                                         for name in ("train", "validation")}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--small-tokenizer", type=Path, required=True)
    parser.add_argument("--base-tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--apply", action="store_true", help="Write new immutable release and audit files")
    args = parser.parse_args(argv)
    ledger = RegistryPaths(args.registry).datasets
    original = ledger.read_bytes()
    snapshot = load_registry(args.registry)
    if any(d.get("purpose") == GENERIC_CORE_PURPOSE for d in snapshot.datasets):
        parser.error("A Generic Core registry release already exists")
    if args.apply and args.output.exists():
        parser.error("Output directory already exists")
    candidates = read(args.inventory)
    tokenizers = load_tokenizers(args.small_tokenizer, args.base_tokenizer)
    release, manifest, excluded, stats = prepare(snapshot, candidates, tokenizers)
    composition, composed = compose_registry_datasets(
        args.registry, [release["dataset_id"]], [release["dataset_id"], CORE_NLP], snapshot=snapshot)
    if len(composed["test"]) or len(composition["validation_membership"][CORE_NLP]) != 60:
        raise ValueError("Unexpected training composition membership")
    summary = {"dataset_id": release["dataset_id"], "name": NAME,
               "source_candidate_rows": len(candidates), "excluded": len(excluded),
               "manifest_hash": release["manifest_hash"], "seed": SEED, "splits": stats,
               "tokenizers": {"small": {"path": str(args.small_tokenizer),
                                        "sha256": text_hash(args.small_tokenizer.read_text(encoding="utf-8"))},
                              "base": {"path": str(args.base_tokenizer),
                                       "sha256": text_hash(args.base_tokenizer.read_text(encoding="utf-8"))}}}
    if args.apply:
        manifest["registry_path"] = args.registry.resolve().relative_to(Path.cwd()).as_posix()
        args.output.mkdir(parents=True, exist_ok=False)
        for name, value in (("summary", summary), ("manifest", manifest), ("release", release),
                            ("excluded-and-deferred", excluded), ("training-composition", composition)):
            (args.output / (name + ".json")).write_text(
                json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        append_release(ledger, original, release)
    print(json.dumps({"dataset_id": summary["dataset_id"], "excluded": len(excluded),
                      "dispositions": dict(Counter(r["reason"] for r in excluded)),
                      "splits": {k: v["examples"] for k, v in stats.items()}}, indent=2))


if __name__ == "__main__":
    main()
