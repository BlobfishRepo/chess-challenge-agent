"""Numbered terminal interface for the centralized registry."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from chess_app.nlp.io import read_json, write_json
from data_collection.terminal import heading, muted, primary, warning
from .datasets import create_dataset_release, register_dataset
from .duplicates import duplicate_report
from .migration import apply_migration, build_migration_plan
from .operations import add_annotation, add_challenge, add_paraphrase
from .storage import RegistryPaths, load_registry
from .validation import validate_registry
from .viewer import export_viewer
from .bridge import build_registry_prepared, collection_sync_plan, sync_collection_files
from .releases import write_dataset_reference
from .bulk import import_annotations, load_annotation_batch
from .synthetic import ingest_synthetic_rows, plan_human_seeded_rows


class RegistryMenu:
    def __init__(self, repository_root: Path, input_func: Callable[[str], str] = input,
                 output_func: Callable[[str], None] = print):
        self.repository_root = repository_root; self.registry_root = repository_root / "data" / "registry"
        self.input = input_func; self.output = output_func

    def ask(self, prompt: str, default: str = "") -> str:
        value = self.input(prompt + (f" [{default}]" if default else "") + ": ").strip(); return value or default
    def confirm(self, prompt: str) -> bool: return self.input(prompt + " [y/N]: ").strip().casefold() == "y"
    def snapshot(self): return load_registry(self.registry_root)

    def browse(self) -> None:
        snapshot = self.snapshot(); query = self.ask("Challenge ID or text search").casefold()
        rows = [row for row in snapshot.challenges if query in row["challenge_id"].casefold() or query in row["challenge_text"].casefold()]
        for row in rows[:50]:
            children = [item["challenge_id"] for item in snapshot.challenges if item.get("parent_id") == row["challenge_id"]]
            self.output(json.dumps({**row, "children": children}, indent=2, ensure_ascii=False))
        self.output(f"Matches: {len(rows)}" + (" (showing first 50)" if len(rows) > 50 else ""))

    def add(self) -> None:
        snapshot = self.snapshot(); paths = RegistryPaths(self.registry_root)
        kind = self.ask("1 independent challenge, 2 semantic modification, 3 paraphrase", "1")
        if kind == "3":
            cid = self.ask("Existing challenge ID"); source = self.ask("Source text variant ID (optional)") or None
            row = add_paraphrase(snapshot, paths, cid, self.ask("Paraphrase text"), source_variant_id=source)
        elif kind in {"1", "2"}:
            parent = self.ask("Immediate parent challenge ID") if kind == "2" else None
            row, _ = add_challenge(snapshot, paths, self.ask("Challenge text"), source="user_authored",
                                   generation_method="manually_modified" if parent else "manually_authored", parent_id=parent)
        else: raise ValueError("Choose 1, 2, or 3")
        self.output(json.dumps(row, indent=2, ensure_ascii=False))

    def annotations(self) -> None:
        snapshot = self.snapshot(); paths = RegistryPaths(self.registry_root)
        cid = self.ask("Challenge ID"); variants = [row for row in snapshot.text_variants if row["challenge_id"] == cid]
        for row in variants: self.output(f"{row['text_variant_id']}: {row['text']}")
        vid = self.ask("Text variant ID"); self.output("Paste one-line canonical CHALLENGE(...) grammar.")
        grammar = self.ask("Grammar"); reviewed = self.confirm("Mark explicitly human-reviewed?")
        reviewer = self.ask("Reviewer identifier") if reviewed else None
        row = add_annotation(snapshot, paths, cid, vid, grammar, provenance="human_annotation" if reviewed else "agent_annotation",
                             reviewer=reviewer, human_reviewed=reviewed)
        self.output(json.dumps(row, indent=2, ensure_ascii=False))

    def datasets(self) -> None:
        snapshot = self.snapshot()
        operation = self.ask("1 register grouped release, 2 extend legacy FLAN dataset, 3 write ID-only trainer reference", "1")
        if operation == "3":
            dataset_id = self.ask("Registry dataset ID")
            output = self.repository_root / self.ask("New reference directory", f"artifacts/nlp/registry-{dataset_id.lower()}")
            manifest = write_dataset_reference(output, self.registry_root, dataset_id, self.repository_root)
            self.output(json.dumps({"dataset_id": dataset_id, "output": str(output),
                                    "registry_manifest_hash": manifest["registry_manifest_hash"]}, indent=2))
            return
        if operation == "2":
            base_id = self.ask("Base registry dataset ID", "DS000001")
            base = next((row for row in snapshot.datasets if row["dataset_id"] == base_id), None)
            if base is None or not base.get("source_path"): raise ValueError("Base dataset has no usable source path")
            raw_ids = self.ask("New EX IDs, comma-separated")
            ids = [value.strip().upper() for value in raw_ids.split(",") if value.strip()]
            if not ids: raise ValueError("At least one new registry example ID is required")
            output = self.repository_root / self.ask("New prepared dataset directory", "artifacts/nlp/flan-registry-v1")
            seed = int(self.ask("Split seed", "2026"))
            manifest, release = build_registry_prepared(
                snapshot, base_dataset_path=self.repository_root / base["source_path"], base_dataset_id=base_id,
                output=output, registry_paths=RegistryPaths(self.registry_root), seed=seed, new_example_ids=ids)
            self.output(json.dumps({"dataset_id": release["dataset_id"], "output": str(output),
                                    "preparation": manifest["preparation"], "splits": manifest["splits"]}, indent=2))
            return
        if operation != "1": raise ValueError("Choose 1 or 2")
        seed = int(self.ask("Split seed", "2026"))
        release = create_dataset_release(snapshot, seed=seed)
        self.output(json.dumps({"dataset_id": release["dataset_id"], "examples": len(release["examples"]),
                               "manifest_hash": release["manifest_hash"]}, indent=2))
        if self.confirm("Register this immutable dataset release?"):
            register_dataset(snapshot, release, RegistryPaths(self.registry_root).datasets)

    def usage(self) -> None:
        snapshot = self.snapshot()
        self.output(json.dumps({"datasets": snapshot.datasets, "runs": snapshot.runs, "artifacts": snapshot.artifacts}, indent=2))

    def export(self) -> None:
        snapshot = self.snapshot(); include = self.confirm("Include synthetic challenges?")
        path = self.repository_root / self.ask("New export directory", "data/registry/exports/centralized-viewer-v1")
        self.output(json.dumps(export_viewer(snapshot, path, include_synthetic=include), indent=2))

    def validate(self) -> None:
        snapshot = self.snapshot(); report = validate_registry(snapshot, self.repository_root)
        report["duplicates"] = duplicate_report(snapshot)
        path = self.registry_root / "integrity_report.json"; write_json(path, report)
        self.output(json.dumps({**report, "report_path": str(path.relative_to(self.repository_root))}, indent=2, ensure_ascii=False))

    def migrate(self) -> None:
        plan = build_migration_plan(self.repository_root)
        self.output(json.dumps({"mode": "dry_run", **plan.report}, indent=2, ensure_ascii=False))
        if self.confirm("Apply this migration atomically to data/registry?"):
            report = apply_migration(self.repository_root, self.registry_root)
            self.output(json.dumps(report, indent=2, ensure_ascii=False))

    def sync_collection(self) -> None:
        source_rows = json.loads((self.repository_root / "data/challenges.json").read_text(encoding="utf-8-sig"))
        plan = collection_sync_plan(self.snapshot(), source_rows)
        self.output(json.dumps({"mode": "dry_run", **plan}, indent=2, ensure_ascii=False))
        if self.confirm("Apply this incremental collection sync?"):
            self.output(json.dumps(sync_collection_files(self.repository_root), indent=2, ensure_ascii=False))

    def import_annotation_batch(self) -> None:
        relative = self.ask("Annotation batch JSON or JSONL")
        path = Path(relative)
        if not path.is_absolute():
            path = self.repository_root / path
        rows = load_annotation_batch(path)
        batch_id = self.ask("Stable batch ID", path.stem)
        _, report = import_annotations(self.snapshot(), rows, batch_id=batch_id)
        self.output(json.dumps({"mode": "dry_run", **report}, indent=2, ensure_ascii=False))
        if report["invalid_count"]:
            self.output(warning("Invalid rows will not be imported."))
        if report["created_count"] and self.confirm("Apply valid annotation rows to the registry?"):
            _, applied = import_annotations(self.snapshot(), rows, batch_id=batch_id, apply=True,
                                            registry_root=self.registry_root)
            self.output(json.dumps({"mode": "applied", **applied}, indent=2, ensure_ascii=False))

    def synthetic_ingestion(self) -> None:
        operation = self.ask("1 ingest existing synthesizer output, 2 select from human-reviewed seeds", "1")
        relative = self.ask("Synthetic examples JSON", "artifacts/nlp/.archive/synthetic-demo-v4/examples.json")
        path = Path(relative)
        if not path.is_absolute():
            path = self.repository_root / path
        rows = read_json(path)
        if operation == "2":
            annotation_ids = [value.strip().upper() for value in self.ask(
                "Human-reviewed annotation IDs, comma-separated").split(",") if value.strip()]
            selected, support = plan_human_seeded_rows(self.snapshot(), rows, annotation_ids)
            self.output(json.dumps(support, indent=2, ensure_ascii=False))
            rows = selected
            if not rows:
                return
        elif operation != "1":
            raise ValueError("Choose 1 or 2")
        run_id = self.ask("Stable synthetic run ID", path.parent.name)
        _, report = ingest_synthetic_rows(self.snapshot(), rows, run_id=run_id)
        self.output(json.dumps({"mode": "dry_run", **report}, indent=2, ensure_ascii=False))
        if report["created_count"] and self.confirm("Apply synthetic rows to the registry?"):
            _, applied = ingest_synthetic_rows(self.snapshot(), rows, run_id=run_id, apply=True,
                                               registry_root=self.registry_root)
            self.output(json.dumps({"mode": "applied", **applied}, indent=2, ensure_ascii=False))

    def run(self) -> None:
        actions = {"1": self.browse, "2": self.add, "3": self.annotations, "4": self.datasets,
                   "5": self.usage, "6": self.export, "7": self.validate, "8": self.migrate,
                   "9": self.sync_collection, "10": self.import_annotation_batch,
                   "11": self.synthetic_ingestion}
        while True:
            self.output("\n" + heading("Central Challenge Registry") + "\n\n" +
                        "1. Browse / search challenges\n2. Add challenge, modification, or paraphrase\n"
                        "3. Manage grammar annotations\n4. Create a grouped dataset release\n"
                        "5. Inspect dataset usage and artifacts\n" + primary("6. Export Centralized Viewer") + "\n"
                        "7. Validate registry integrity and duplicates\n8. Legacy migration dry-run / apply\n"
                        "9. Synchronize data-collection changes\n"
                        "10. Import annotation batch\n11. Ingest existing synthetic data\n" + muted("0. Back"))
            choice = self.input("Select an option: ").strip()
            if choice == "0": return
            action = actions.get(choice)
            if action is None: self.output(warning("Please enter a number from 0 to 11.")); continue
            try: action()
            except (ValueError, OSError, KeyError, TypeError) as error: self.output(f"[ERROR] {error}")
            self.input("Press Enter to continue.")
