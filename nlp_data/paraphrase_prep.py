"""Prepare a balanced, reviewable paraphrase batch without touching the registry."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from chess_app.nlp.deterministic import FAMILIES, export_paraphrases, generate, validate_batch
from chess_app.registry.storage import load_registry


def select_sources(snapshot, seed=2026, per_family=7, per_root=3):
    """Prefer two source variants per family, then balance scope and roots."""
    independent = generate(snapshot, count=100000, seed=seed, per_family=100000)["examples"]
    derived = generate(snapshot, count=100000, seed=seed, per_family=100000,
                       per_source=100000, variants=True)["examples"]
    candidates = independent + derived
    random.Random(seed).shuffle(candidates)
    by_family = defaultdict(list)
    for row in candidates: by_family[row["template_id"]].append(row)
    selected, roots, grammars = [], Counter(), set()
    counts, scopes, methods = Counter(), Counter(), Counter()
    # Round-robin families so numerical parameter families do not dominate.
    for _ in range(per_family):
        for family in FAMILIES:
            available = []
            for rank, row in enumerate(by_family[family]):
                root = (row.get("source") or {}).get("root_id")
                if row["grammar"] in grammars or (root and roots[root] >= per_root): continue
                is_variant = row["generation_method"] == "approved_variant"
                priority = 0 if is_variant and methods[(family, "approved_variant")] < 2 else 1
                available.append((priority, scopes[(family, row["scope"])], roots[root] if root else 0, rank, row))
            if not available: continue
            row = min(available, key=lambda item: item[:4])[-1]
            root = (row.get("source") or {}).get("root_id")
            selected.append(row); grammars.add(row["grammar"]); counts[family] += 1
            scopes[(family, row["scope"])] += 1; methods[(family, row["generation_method"])] += 1
            if root: roots[root] += 1
    report = {"seed": seed, "per_family_cap": per_family, "per_source_root_cap": per_root,
              "selected": len(selected), "families": dict(sorted(counts.items())),
              "methods": dict(sorted(Counter(r["generation_method"] for r in selected).items())),
              "scopes": dict(sorted(Counter(r["scope"] for r in selected).items())),
              "source_roots": dict(sorted(roots.items())), "unique_grammars": len(grammars)}
    batch = {"schema": "deterministic-batch-v1", "examples": selected, "report": report}
    validate_batch(batch)
    return batch


def prepare(snapshot, seed=2026):
    batch = select_sources(snapshot, seed)
    preview = []
    for family in FAMILIES:
        rows = [r for r in batch["examples"] if r["template_id"] == family]
        if rows: preview.append(rows[0])
    small = {"schema": "deterministic-batch-v1", "examples": preview,
             "report": {"purpose": "one example per selected family", "source_seed": seed}}
    return batch, export_paraphrases(batch, 3), small, export_paraphrases(small, 3)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args(argv)
    batch, export, preview, preview_export = prepare(load_registry(ROOT / "data/registry"), args.seed)
    if args.apply:
        args.output_dir.mkdir(parents=False, exist_ok=False)
        for filename, content in (("sources.json", batch), ("export.json", export),
                                  ("preview-sources.json", preview), ("preview-export.json", preview_export)):
            with (args.output_dir / filename).open("x", encoding="utf-8", newline="\n") as stream:
                json.dump(content, stream, ensure_ascii=False, indent=2); stream.write("\n")
    print(json.dumps(batch["report"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
