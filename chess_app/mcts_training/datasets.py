"""Resolve pinned registry memberships to formal full-game challenge schedules."""

from pathlib import Path

import chess

from chess_app.core import ChessGame
from chess_app.grammar import challenge_text
from chess_app.registry.releases import resolve_dataset_release
from chess_app.registry.storage import load_registry
from chess_app.rl.challenges import ChallengeSpec
from chess_app.rl.observations import encode_observation


SPLITS = ("train", "validation", "test")
DEFAULT_REGISTRY = Path("data/registry")


def load_datasets(selectors, registry=DEFAULT_REGISTRY):
    snapshot = load_registry(registry)
    splits = {split: {} for split in SPLITS}
    release_refs = []
    root_splits, grammar_splits = {}, {}
    seen_releases = set()
    for selector in selectors:
        matches = [r for r in snapshot.datasets if r["dataset_id"] == selector]
        if not matches:
            matches = [r for r in snapshot.datasets if (r.get("name") or "").casefold() == selector.casefold()]
        if len(matches) != 1:
            raise ValueError(f"Expected one release for {selector!r}; use its dataset ID if names are ambiguous")
        release = matches[0]
        dataset_id = release["dataset_id"]
        if dataset_id in seen_releases:
            continue
        seen_releases.add(dataset_id)
        manifest, rows = resolve_dataset_release(snapshot, dataset_id)
        release_refs.append({"dataset_id": dataset_id, "name": manifest["name"],
                             "manifest_hash": manifest["registry_manifest_hash"],
                             "ordinary_chess_baseline": (release.get("generation_config") or {}).get("ordinary_chess_baseline")})
        for split, examples in rows.items():
            for example in examples:
                cid = example["challenge_id"]
                target = example["target"]
                if target["status"] != "translated" or target.get("assumptions"):
                    raise ValueError(f"{dataset_id}/{example['example_id']} has no unambiguous formal grammar")
                grammar, = target["rules"]
                spec = ChallengeSpec(cid, grammar)
                grammar = challenge_text(spec.challenge)
                for owners, key in ((root_splits, example["root_id"]), (grammar_splits, grammar)):
                    if owners.setdefault(key, split) != split:
                        raise ValueError(f"Cross-split overlap for {cid}: {owners[key]} and {split}")
                if not spec.rules:
                    raise ValueError(f"{cid}: ordinary chess must be supplied as a separate baseline")
                if grammar not in splits[split]:
                    for color in (chess.WHITE, chess.BLACK):
                        game = ChessGame(spec.challenge, color)
                        if game.is_over:
                            raise ValueError(f"{cid} is terminal before the first move")
                        encode_observation(game.snapshot())
                    splits[split][grammar] = {"name": cid, "grammar": grammar, "sources": []}
                splits[split][grammar]["sources"].append({
                    "dataset_id": dataset_id,
                    **{key: example[key] for key in ("example_id", "challenge_id", "root_id", "annotation_id", "text_variant_id")},
                })
    for split, entries in splits.items():
        names = [row["name"] for row in entries.values()]
        if len(set(names)) != len(names):
            raise ValueError(f"{split}: a challenge ID identifies multiple distinct grammars")
    return {"schema": "registry-full-game-v1", "datasets": release_refs,
            "splits": {split: list(entries.values()) for split, entries in splits.items()},
            "include_standard_chess": True}


def split_specs(document, split, *, baseline=True):
    rows = document["splits"][split]
    baseline_only_experiment = (document.get("experiment_scope") in {"standard", "core-small"}
                                and document.get("include_standard_chess") and baseline)
    if not rows and not baseline_only_experiment:
        raise ValueError(f"No registered challenges in the {split} split")
    specs = tuple(ChallengeSpec(row["name"], row["grammar"]) for row in rows)
    if baseline and document.get("include_standard_chess"):
        specs += (ChallengeSpec("standard", "CHALLENGE()"),)
    return specs
