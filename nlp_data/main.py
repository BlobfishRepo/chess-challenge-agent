#!/usr/bin/env python3
"""Menu-driven management of Chess Challenge NLP data and annotations."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys
from typing import Callable

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from data_collection.terminal import error as error_text, heading, muted, primary, success, warning  # noqa: E402
from chess_app.nlp.annotation_cli import load_annotations  # noqa: E402
from chess_app.nlp.contracts import GRAMMAR_VERSION, TranslationResult  # noqa: E402
from chess_app.grammar import FunctionCall, Rule  # noqa: E402
from chess_app.nlp.dataset import load_prepared, load_wording_prepared, prepare_dataset  # noqa: E402
from chess_app.nlp.io import read_json  # noqa: E402
from chess_app.nlp.export_examples import export_examples  # noqa: E402
from chess_app.nlp.paths import (NLP_ARTIFACT_ROOT, ORIGINAL_CHALLENGES,  # noqa: E402
                                 REALISTIC_ANNOTATIONS, discover_datasets, inventory,
                                 repository_path, resolve_repository_path)
from chess_app.nlp.synthetic import (SyntheticConfig, coverage_report, generate_examples,  # noqa: E402
                                     validate_synthetic_rows, write_generated_dataset, write_splits)
from chess_app.registry.menu import RegistryMenu  # noqa: E402
from chess_app.registry.annotation_review import (  # noqa: E402
    collected_review_items, filter_review_items, run_registry_review)
from chess_app.registry.storage import load_registry  # noqa: E402

Input = Callable[[str], str]


def select_preparation_rows(rows: list[dict], mode: str) -> tuple[list[dict], list[dict]]:
    """Select annotation records without allowing declared evaluation holdouts to leak."""
    holdouts = [row for row in rows if row.get("evaluation_holdout") is True]
    available = [row for row in rows if row.get("evaluation_holdout") is not True]
    def has_valid_grammar(row: dict) -> bool:
        try:
            result = TranslationResult.from_dict(row.get("target"))
            return result.status == "translated" and bool(result.grammar) and not result.assumptions
        except (ValueError, TypeError, KeyError):
            return False
    if mode == "human-translated":
        selected = [row for row in available if row.get("human_reviewed") is True
                    and has_valid_grammar(row)]
    elif mode == "any-grammar":
        selected = [row for row in available if has_valid_grammar(row)]
    elif mode == "all-labels":
        selected = available
    else:
        raise ValueError("Unknown preparation selection mode")
    return selected, holdouts


def format_main_menu(*, stream=None) -> str:
    return (
        "\n" + heading("Chess Challenge NLP Data Manager", stream=stream) + "\n\n"
        + primary("1. Review and annotate challenges", stream=stream) + "\n"
        + "2. Show NLP data inventory\n"
        + "3. Generate or preview synthetic examples\n"
        + "4. Validate or inspect a dataset\n"
        + "5. Build a prepared dataset (legacy materialized workflow)\n"
        + "6. Create a controlled synthetic split (legacy materialized workflow)\n"
        + "7. View dataset manifests and lifecycle\n"
        + "8. Export challenge + grammar examples (legacy compatibility)\n"
        + "9. Show non-destructive cleanup candidates\n"
        + muted("10. Exit", stream=stream) + "\n"
        + primary("11. Central challenge registry and provenance", stream=stream)
    )


class NLPDataManager:
    def __init__(self, input_func: Input = input, output_func: Callable[[str], None] = print):
        self.input = input_func
        self.output = output_func

    def ask(self, prompt: str, default: str = "") -> str:
        suffix = f" [{default}]" if default else ""
        value = self.input(prompt + suffix + ": ").strip()
        return value or default

    def confirm(self, prompt: str) -> bool:
        return self.input(prompt + " [y/N]: ").strip().casefold() == "y"

    def pause(self) -> None:
        try: self.input("Press Enter to return to the main menu.")
        except (EOFError, KeyboardInterrupt): pass

    def show_inventory(self) -> None:
        report = inventory()
        self.output(heading("Original sources"))
        for item in report["sources"]:
            self.output(f"- {item['path']}: {item['authority']} ({'present' if item['exists'] else 'missing'})")
        self.output(heading("Editable annotations"))
        for item in report["annotations"]:
            self.output(f"- {item['path']}: {item.get('records', '-')} records; {item['authority']}")
        self.output(heading("Generated data and experiments"))
        for item in report["artifacts"]:
            self.output(f"- {item['path']}: {item['classification']}, {item['lifecycle']}, {item['files']} files")

    def annotate(self) -> None:
        reviewer = self.ask("Reviewer identifier")
        if not reviewer: raise ValueError("Reviewer identifier cannot be empty")
        snapshot = load_registry(REPOSITORY_ROOT / "data" / "registry")
        rows = collected_review_items(snapshot, ORIGINAL_CHALLENGES)
        self.output("Filter: 1 next unreviewed, 2 human-reviewed, 3 status, 4 unsupported/ambiguous priority, 5 ID, 6 text search, 7 all")
        choice = self.ask("Select filter", "1")
        mode = ""
        value = ""
        if choice == "1": mode = "unreviewed"
        elif choice == "2": mode = "reviewed"
        elif choice == "3":
            mode = "status"; value = self.ask("Status (translated/unsupported/ambiguous)")
            if value not in {"translated", "unsupported", "ambiguous"}: raise ValueError("Unknown annotation status")
        elif choice == "4": mode = "rejections"
        elif choice == "5": mode = "id"; value = self.ask("Challenge ID")
        elif choice == "6": mode = "search"; value = self.ask("Description contains")
        elif choice == "7": mode = "all"
        else: raise ValueError("Unknown annotation filter")
        selected = filter_review_items(rows, mode=mode, value=value)
        statuses = Counter(item.current.get("status") if item.current else "unannotated" for item in selected)
        self.output(f"Selected {len(selected)} records: {dict(statuses)}")
        report = run_registry_review(REPOSITORY_ROOT / "data" / "registry", ORIGINAL_CHALLENGES,
                                     reviewer, items=selected, input_func=self.input, output=self.output)
        self.output(json.dumps(report, indent=2))

    def synthetic(self) -> None:
        mode = self.ask("1 preview without writing, 2 generate to a new directory", "1")
        count = int(self.ask("Example count", "25")); seed = int(self.ask("Random seed", "2026"))
        paraphrases = int(self.ask("Paraphrases per target", "3"))
        config = SyntheticConfig.from_dict({"count": count, "seed": seed,
                                            "paraphrases_per_target": paraphrases})
        if mode == "1":
            rows, rejected = generate_examples(config)
            report = coverage_report(rows, rejected)
            self.output(json.dumps({"coverage": report, "sample": [
                {"text": row["text"], "grammar": TranslationResult.from_dict(row["target"]).grammar}
                for row in rows[:5]]}, indent=2, ensure_ascii=False))
            return
        if mode != "2": raise ValueError("Choose preview or generate")
        output = resolve_repository_path(self.ask("New output directory", "artifacts/nlp/synthetic-new"))
        self.output(f"Will create {repository_path(output)} with count={count}, seed={seed}, grammar={GRAMMAR_VERSION}.")
        if self.confirm("Generate now?"):
            self.output(json.dumps(write_generated_dataset(output, config), indent=2))

    def _choose_dataset(self) -> Path:
        entries = [entry for entry in discover_datasets() if entry.exists]
        for number, entry in enumerate(entries, 1):
            self.output(f"{number}. {entry.path} [{entry.classification}; {entry.lifecycle}]")
        value = self.ask("Dataset number or repository-relative path")
        if value.isdigit() and 1 <= int(value) <= len(entries): return resolve_repository_path(entries[int(value) - 1].path)
        return resolve_repository_path(value)

    @staticmethod
    def _dataset_rows(path: Path) -> list[dict]:
        if (path / "examples.json").is_file(): return read_json(path / "examples.json")
        rows = []
        for name in ("train", "validation", "test"):
            split = path / f"{name}.json"
            if split.is_file(): rows.extend(read_json(split))
        if not rows: raise ValueError("No examples.json or train/validation/test files found")
        return rows

    @staticmethod
    def _coverage(rows: list[dict]) -> dict:
        rules, operators = Counter(), Counter()
        translated = 0
        def walk(node):
            if isinstance(node, Rule):
                rules[node.kind] += 1
                for argument in node.args: walk(argument)
            elif isinstance(node, FunctionCall):
                operators[node.name] += 1
                for argument in node.args: walk(argument)
        for row in rows:
            result = TranslationResult.from_dict(row["target"])
            if result.status != "translated": continue
            translated += 1
            for rule in result.compile().rules: walk(rule)
        return {"examples": len(rows), "translated": translated,
                "provenance": dict(Counter(row.get("provenance", "unknown") for row in rows)),
                "rule_family_distribution": dict(sorted(rules.items())),
                "operator_distribution": dict(sorted(operators.items()))}

    def validate_or_inspect(self) -> None:
        path = self._choose_dataset(); operation = self.ask("1 validate, 2 inspect sample, 3 coverage", "1")
        rows = self._dataset_rows(path)
        if operation == "1":
            if all(row.get("provenance") in {"deterministic_synthetic", "external_paraphrase"} for row in rows):
                report = validate_synthetic_rows(rows)
            else:
                metadata = read_json(path / "manifest.json")
                loader = load_wording_prepared if metadata.get("protocol") == "known_meaning_wording_v1" else load_prepared
                manifest, splits = loader(path)
                report = {"manifest": manifest, "counts": {key: len(value) for key, value in splits.items()}}
            self.output(json.dumps(report, indent=2, ensure_ascii=False))
        elif operation == "2":
            limit = int(self.ask("Sample size", "5"))
            sample = [{"id": row["example_id"], "provenance": row["provenance"], "text": row["text"],
                       "target": row["target"]} for row in rows[:limit]]
            self.output(json.dumps(sample, indent=2, ensure_ascii=False))
        elif operation == "3": self.output(json.dumps(self._coverage(rows), indent=2, ensure_ascii=False))
        else: raise ValueError("Unknown dataset operation")

    def prepare(self) -> None:
        annotation_path = resolve_repository_path(self.ask("Annotation file", repository_path(REALISTIC_ANNOTATIONS)))
        rows = load_annotations(annotation_path)
        self.output("Select records to include:")
        self.output("1. Human-reviewed records with grammar only")
        self.output("2. Any training-ready grammar (human or machine-checked; unresolved assumptions excluded)")
        self.output("3. All labels, including unsupported and ambiguous classifications")
        self.output("4. Any training-ready annotation grammar + synthetic dataset")
        selection = self.ask("Selection", "2")
        mode = {"1": "human-translated", "2": "any-grammar", "3": "all-labels",
                "4": "combined-grammar-synthetic"}.get(selection)
        if mode is None: raise ValueError("Please enter 1, 2, 3, or 4")
        annotation_mode = "any-grammar" if mode == "combined-grammar-synthetic" else mode
        selected, holdouts = select_preparation_rows(rows, annotation_mode)
        if not selected: raise ValueError("No records match the selected preparation mode")
        annotation_selected_count = len(selected)
        input_sources = [{"path": repository_path(annotation_path), "kind": "annotations",
                          "count": len(selected), "selection": annotation_mode}]
        if mode == "combined-grammar-synthetic":
            synthetic_path = resolve_repository_path(self.ask(
                "Generated synthetic source directory", "artifacts/nlp/.archive/synthetic-demo-v4"))
            synthetic_rows = self._dataset_rows(synthetic_path)
            validate_synthetic_rows(synthetic_rows)
            duplicate_ids = {row["example_id"] for row in selected} & {row["example_id"] for row in synthetic_rows}
            if duplicate_ids: raise ValueError(f"Duplicate IDs across inputs: {sorted(duplicate_ids)[:5]}")
            selected = selected + synthetic_rows
            input_sources.append({"path": repository_path(synthetic_path), "kind": "synthetic_generated",
                                  "count": len(synthetic_rows)})
        provenance = Counter(row["provenance"] for row in selected)
        status = Counter(row["target"]["status"] for row in selected)
        default_output = ("artifacts/nlp/prepared-combined-new" if mode == "combined-grammar-synthetic"
                          else "artifacts/nlp/prepared-reviewed-v1")
        output = resolve_repository_path(self.ask("New prepared dataset directory", default_output))
        seed = int(self.ask("Split seed", "2026"))
        self.output(json.dumps({"sources": input_sources, "selection_mode": mode,
                    "selected": len(selected), "annotation_records_selected": annotation_selected_count,
                    "excluded_by_selection": len(rows) - annotation_selected_count - len(holdouts),
                    "excluded_human_evaluation_holdouts": len(holdouts), "provenance": dict(provenance),
                    "status": dict(status), "grammar_version": GRAMMAR_VERSION,
                    "split_strategy": "connected groups; approximately 70/15/15; no ID/text/meaning leakage"}, indent=2))
        if not self.confirm("Build this dataset in the new directory?"): return
        # Explicit evaluation holdouts are never passed to the splitter, preventing
        # silent leakage into its training partition.
        manifest = prepare_dataset(selected, output, seed, ORIGINAL_CHALLENGES,
                                   metadata={"selection_mode": mode, "input_sources": input_sources,
                                             "evaluation_holdouts_excluded": len(holdouts),
                                             "combined_resplit": mode == "combined-grammar-synthetic"})
        self.output(json.dumps(manifest, indent=2))

    def split(self) -> None:
        source = self._choose_dataset(); rows = self._dataset_rows(source)
        protocol = self.ask("Protocol (unseen-wording/unseen-parameters/unseen-combinations/unseen-structures)", "unseen-structures")
        seed = int(self.ask("Split seed", "2026"))
        output = resolve_repository_path(self.ask("New split output directory", "artifacts/nlp/synthetic-split-new"))
        self.output(f"Source={repository_path(source)}, examples={len(rows)}, protocol={protocol}, seed={seed}")
        if self.confirm("Create split?"): self.output(json.dumps(write_splits(rows, output, protocol, seed), indent=2))

    def manifests(self) -> None:
        for entry in discover_datasets():
            self.output(f"\n{entry.path}\n  class={entry.classification}; lifecycle={entry.lifecycle}; manifest={entry.manifest or 'none'}")
            if entry.manifest:
                data = read_json(resolve_repository_path(entry.manifest))
                summary = {key: data.get(key) for key in ("grammar_version", "protocol", "human_reviewed", "limitations") if key in data}
                self.output("  " + json.dumps(summary, ensure_ascii=False))

    def cleanup(self) -> None:
        candidates = inventory()["cleanup_candidates"]
        self.output(warning("Nothing will be deleted by this manager."))
        for item in candidates:
            path = resolve_repository_path(item["path"])
            self.output(f"- {item['path']} ({'present' if path.exists() else 'already absent'}): {item['reason']}")
        self.output("After explicit approval, remove an exact candidate with PowerShell Remove-Item -Recurse -LiteralPath '<path>'.")

    def export(self) -> None:
        source = resolve_repository_path(self.ask("Annotation file", repository_path(REALISTIC_ANNOTATIONS)))
        self.output("1. All records with valid grammar (human and machine annotations)")
        self.output("2. Human-reviewed grammar records only")
        selection = self.ask("Selection", "1")
        if selection not in {"1", "2"}: raise ValueError("Please enter 1 or 2")
        output = resolve_repository_path(self.ask(
            "New export directory", "artifacts/nlp/exports/challenge-grammar-v1"))
        report = export_examples(source, output, human_only=selection == "2")
        self.output(json.dumps({"output": repository_path(output), **report}, indent=2))

    def registry(self) -> None:
        RegistryMenu(REPOSITORY_ROOT, input_func=self.input, output_func=self.output).run()

    def run(self) -> int:
        actions = {"1": self.annotate, "2": self.show_inventory, "3": self.synthetic,
                   "4": self.validate_or_inspect, "5": self.prepare, "6": self.split,
                   "7": self.manifests, "8": self.export, "9": self.cleanup, "11": self.registry}
        while True:
            self.output(format_main_menu())
            try: choice = self.input("Select an option: ").strip()
            except (EOFError, KeyboardInterrupt): self.output("\nExiting."); return 0
            if choice == "10": self.output("Exiting."); return 0
            action = actions.get(choice)
            if action is None: self.output(warning("Please enter a number from 1 to 10, or 11 for the registry.")); continue
            try: action()
            except (OSError, ValueError, KeyError, TypeError) as error:
                self.output(error_text(f"[ERROR] {error}", stream=sys.stderr))
            self.pause()


def main(input_func: Input = input) -> int:
    return NLPDataManager(input_func=input_func).run()


if __name__ == "__main__":
    raise SystemExit(main())
