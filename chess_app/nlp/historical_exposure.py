"""Build and query a conservative, machine-readable NLP exposure inventory."""

from __future__ import annotations

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
from typing import Any, Iterable

from chess_app.grammar import parse_challenge
from chess_app.nlp.compositional import structure
from chess_app.nlp.deterministic_profiles import grammar_identity, normalized_wording
from chess_app.registry.releases import resolve_dataset_release, resolve_evaluation_collection
from chess_app.registry.storage import load_registry


def _digest(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return sha256(encoded).hexdigest()


def grammar_keys(grammar: str) -> tuple[str, str] | None:
    try:
        ast = parse_challenge(grammar)
        return repr(grammar_identity(grammar)), repr(structure(ast))
    except (TypeError, ValueError):
        return None


def _walk(value: Any) -> Iterable[dict[str, Any]]:
    if isinstance(value, dict):
        yield value
        for child in value.values():
            yield from _walk(child)
    elif isinstance(value, list):
        for child in value:
            yield from _walk(child)


def _row_values(row: dict[str, Any]) -> tuple[list[str], list[str]]:
    texts = [row[key] for key in ("text", "challenge_text", "controlled_description",
                                   "natural_deterministic", "wording")
             if isinstance(row.get(key), str) and row[key].strip()]
    grammars = [row[key] for key in ("grammar", "expected", "reference_grammar")
                if isinstance(row.get(key), str) and row[key].startswith("CHALLENGE(")]
    target = row.get("target")
    if isinstance(target, dict):
        grammars.extend(rule for rule in target.get("rules", [])
                        if isinstance(rule, str) and rule.startswith("CHALLENGE("))
    if isinstance(row.get("rules"), list):
        grammars.extend(rule for rule in row["rules"]
                        if isinstance(rule, str) and rule.startswith("CHALLENGE("))
    return texts, grammars


class ExposureBuilder:
    def __init__(self) -> None:
        self.wordings: dict[str, set[str]] = defaultdict(set)
        self.targets: dict[str, set[str]] = defaultdict(set)
        self.structures: dict[str, set[str]] = defaultdict(set)
        self.examples: dict[str, set[str]] = defaultdict(set)
        self.challenges: dict[str, set[str]] = defaultdict(set)
        self.sources: list[dict[str, Any]] = []
        self.gaps: list[dict[str, str]] = []

    def add(self, source: str, rows: Iterable[dict[str, Any]], *, role: str,
            training: bool = False) -> None:
        counts = Counter()
        for row in rows:
            counts["records"] += 1
            for key, destination in (("example_id", self.examples), ("challenge_id", self.challenges),
                                     ("root_id", self.challenges), ("parent_id", self.challenges)):
                if row.get(key):
                    destination[str(row[key])].add(source); counts[key] += 1
            texts, grammars = _row_values(row)
            for text in texts:
                self.wordings[normalized_wording(text)].add(source); counts["wordings"] += 1
            for grammar in grammars:
                keys = grammar_keys(grammar)
                if keys is None:
                    counts["invalid_grammars"] += 1; continue
                target, shape = keys
                self.targets[target].add(source); counts["targets"] += 1
                self.structures[shape].add(source + ("#training" if training else "")); counts["structures"] += 1
        self.sources.append({"source": source, "role": role, "training": training, **counts})

    def gap(self, source: str, reason: str) -> None:
        self.gaps.append({"source": source, "reason": reason})

    def result(self) -> dict[str, Any]:
        def records(values: dict[str, set[str]]) -> list[dict[str, Any]]:
            return [{"key": key, "sources": sorted(sources)} for key, sources in sorted(values.items())]
        training_structures = {key: sources for key, sources in self.structures.items()
                               if any(source.endswith("#training") for source in sources)}
        return {
            "schema": "nlp-historical-exposure-v1",
            "policy": {
                "exact_overlap": "normalized wording or canonical grammar identity encountered in any source",
                "structural_overlap": "parameter-abstract AST structure; training_structure is limited to exact reconstructed training populations",
                "unavailable_sources": "reported in gaps and never treated as empty",
            },
            "counts": {"normalized_wordings": len(self.wordings), "canonical_targets": len(self.targets),
                       "all_structures": len(self.structures), "training_structures": len(training_structures),
                       "example_ids": len(self.examples), "challenge_or_ancestor_ids": len(self.challenges),
                       "sources": len(self.sources), "gaps": len(self.gaps)},
            "sources": self.sources, "gaps": self.gaps,
            "normalized_wordings": records(self.wordings), "canonical_targets": records(self.targets),
            "structures": records(self.structures), "training_structures": records(training_structures),
            "example_ids": records(self.examples), "challenge_or_ancestor_ids": records(self.challenges),
        }


def audit_candidate(manifest: dict[str, Any], *, text: str, grammar: str,
                    challenge_ids: Iterable[str] = ()) -> dict[str, Any]:
    indexes = {name: {row["key"]: row["sources"] for row in manifest[name]}
               for name in ("normalized_wordings", "canonical_targets", "structures",
                            "training_structures", "challenge_or_ancestor_ids")}
    keys = grammar_keys(grammar)
    target, shape = keys if keys else (None, None)
    ids = sorted({cid for cid in challenge_ids if cid} & set(indexes["challenge_or_ancestor_ids"]))
    wording = normalized_wording(text)
    return {"exact_wording_overlap": indexes["normalized_wordings"].get(wording, []),
            "exact_target_overlap": indexes["canonical_targets"].get(target, []) if target else [],
            "structural_overlap": indexes["structures"].get(shape, []) if shape else [],
            "training_structural_overlap": indexes["training_structures"].get(shape, []) if shape else [],
            "challenge_ancestry_overlap": ids, "grammar_valid": keys is not None,
            "eligible_exact": bool(keys and not indexes["normalized_wordings"].get(wording)
                                   and not indexes["canonical_targets"].get(target) and not ids)}


def build_historical_exposure(repository_root: Path) -> dict[str, Any]:
    root = repository_root.resolve(); registry_root = root / "data/registry"
    snapshot = load_registry(registry_root); builder = ExposureBuilder()
    examples = {row["example_id"]: row for row in snapshot.examples}
    variants = {row["text_variant_id"]: row for row in snapshot.text_variants}
    annotations = {row["annotation_id"]: row for row in snapshot.annotations}

    def resolved(member: dict[str, Any]) -> dict[str, Any] | None:
        example = examples.get(member.get("example_id"));
        if not example: return None
        variant = variants.get(example["text_variant_id"]); annotation = annotations.get(example["annotation_id"])
        if not variant or not annotation: return None
        target = {"status": annotation["status"], "grammar_version": annotation.get("grammar_version", "1.1.0"),
                  "rules": [annotation["grammar"]] if annotation.get("grammar") else [],
                  "assumptions": annotation.get("assumptions") or [], "reason": annotation.get("reason") or ""}
        return {**example, "text": variant["text"], "target": target}

    for dataset in snapshot.datasets:
        source = f'registry:{dataset["dataset_id"]}'
        try:
            if dataset.get("collection_kind") == "evaluation_collection":
                _, rows = resolve_evaluation_collection(snapshot, dataset["dataset_id"])
                builder.add(source, rows, role="historical_evaluation", training=False)
            else:
                _, splits = resolve_dataset_release(snapshot, dataset["dataset_id"], nlp_machine_checked=True)
                for split, rows in splits.items():
                    builder.add(source + ":" + split, rows, role="historical_release", training=split == "train")
        except (KeyError, TypeError, ValueError) as error:
            fallback = [row for member in dataset.get("examples", []) if (row := resolved(member))]
            builder.add(source + ":fallback", fallback, role="historical_release", training=False)
            builder.gap(source, f"release resolution failed; indexed resolvable membership without training attribution: {error}")

    roster_path = root / "artifacts/synthesis/compositional/final-v2/qwen-constrained-evaluation/final-held-out-core/selection.json"
    if roster_path.is_file():
        roster = json.loads(roster_path.read_text(encoding="utf-8"))["roster"]
        for item in roster:
            if item["name"].startswith("corrective"):
                plan_path = root / "artifacts/synthesis/compositional/final-v2/targeted-refinement-v1/training-plan.json"
                if plan_path.is_file():
                    plan = json.loads(plan_path.read_text(encoding="utf-8"))
                    builder.add("checkpoint:" + item["name"], (entry["row"] for entry in plan["training"]),
                                role="exact_checkpoint_training", training=True)
                else: builder.gap(str(plan_path.relative_to(root)), "corrective training plan unavailable")
            else:
                checkpoint = root / item["checkpoint"]
                config_path = checkpoint.parent / "configuration.json"
                if not config_path.is_file():
                    builder.gap(item["checkpoint"], "checkpoint composition configuration unavailable"); continue
                config = json.loads(config_path.read_text(encoding="utf-8")).get("dataset_composition", {})
                for source in config.get("training_sources", []):
                    dataset_id = source.get("dataset_id")
                    try:
                        _, splits = resolve_dataset_release(snapshot, dataset_id, nlp_machine_checked=True)
                        builder.add(f'checkpoint:{item["name"]}:{dataset_id}', splits["train"],
                                    role="exact_checkpoint_training", training=True)
                    except (KeyError, TypeError, ValueError) as error:
                        builder.gap(f'{item["name"]}:{dataset_id}', f"training population unavailable: {error}")
    else: builder.gap(str(roster_path.relative_to(root)), "frozen checkpoint roster unavailable")

    patterns = ("candidate-inventory.json", "selected-targets.json", "examples.json", "test.json",
                "validation.json", "train.json", "preview.json")
    seen_paths: set[Path] = set()
    for base in (root / "artifacts/synthesis", root / "artifacts/nlp/.archive"):
        if not base.is_dir(): continue
        for pattern in patterns:
            for path in base.rglob(pattern):
                if path in seen_paths or "tokenizer" in path.parts: continue
                seen_paths.add(path)
                try:
                    payload = json.loads(path.read_text(encoding="utf-8"))
                    rows = list(_walk(payload))
                    builder.add("archive:" + path.relative_to(root).as_posix(), rows,
                                role="archived_development", training=path.name == "train.json")
                except (OSError, json.JSONDecodeError) as error:
                    builder.gap(path.relative_to(root).as_posix(), str(error))
    result = builder.result()
    result["registry_relationships"] = {
        "challenge_ancestry": [{"challenge_id": row["challenge_id"], "root_id": row.get("root_id"),
                                "parent_id": row.get("parent_id")} for row in snapshot.challenges],
        "text_variants": [{"text_variant_id": row["text_variant_id"], "challenge_id": row["challenge_id"],
                           "source_variant_id": row.get("source_variant_id"), "variant_type": row.get("variant_type")}
                          for row in snapshot.text_variants],
        "example_links": [{"example_id": row["example_id"], "challenge_id": row.get("challenge_id"),
                           "root_id": row.get("root_id"), "text_variant_id": row.get("text_variant_id"),
                           "annotation_id": row.get("annotation_id"), "parent_example_id": row.get("parent_example_id")}
                          for row in snapshot.examples],
    }
    inaccessible_export = root / "artifacts/nlp/exports/challenge-grammar-v1"
    try:
        list(inaccessible_export.iterdir())
    except OSError:
        result["gaps"].append({"source": "artifacts/nlp/exports/challenge-grammar-v1",
                               "reason": "tracked historical export is unavailable or unreadable in this checkout"})
        result["counts"]["gaps"] = len(result["gaps"])
    return result
