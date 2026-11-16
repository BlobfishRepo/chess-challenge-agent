"""Interactive human review backed by the central challenge registry."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

from chess_app.nlp.contracts import normalize_text
from chess_app.nlp.dataset import eligible
from chess_app.nlp.io import read_json
from .operations import add_annotation, revise_annotation
from .storage import RegistryPaths, RegistrySnapshot, load_registry

Input = Callable[[str], str]
Output = Callable[[str], None]


@dataclass(frozen=True)
class ReviewItem:
    challenge_id: str
    text_variant_id: str
    text: str
    annotations: tuple[dict[str, Any], ...]

    @property
    def human_reviewed(self) -> bool:
        return any(row.get("human_reviewed") is True for row in self.annotations)

    @property
    def current(self) -> dict[str, Any] | None:
        active = [row for row in self.annotations if row.get("annotation_state") == "active"]
        if len(active) == 1: return active[0]
        if not active and len(self.annotations) == 1: return self.annotations[0]
        return None


def collected_review_items(snapshot: RegistrySnapshot, challenge_source: Path) -> list[ReviewItem]:
    """Join eligible collected challenges to their canonical registry variants."""
    source = read_json(challenge_source)
    if not isinstance(source, list): raise ValueError("Challenge source must be a JSON array")
    eligible_ids = {row["challengeId"] for row in source if isinstance(row, dict) and eligible(row)}
    variants_by_challenge: dict[str, list[dict]] = {}
    for row in snapshot.text_variants:
        variants_by_challenge.setdefault(row["challenge_id"], []).append(row)
    annotations_by_variant: dict[str, list[dict]] = {}
    for row in snapshot.annotations:
        annotations_by_variant.setdefault(row.get("text_variant_id"), []).append(row)
    items = []
    challenges = {row["challenge_id"]: row for row in snapshot.challenges}
    for challenge_id in sorted(eligible_ids):
        challenge = challenges.get(challenge_id)
        if challenge is None: raise ValueError(f"Eligible challenge missing from registry: {challenge_id}")
        expected = normalize_text(challenge["challenge_text"])
        matches = [row for row in variants_by_challenge.get(challenge_id, [])
                   if row.get("variant_type") == "canonical" and normalize_text(row["text"]) == expected]
        if len(matches) != 1:
            raise ValueError(f"{challenge_id}: expected exactly one matching canonical text variant")
        variant = matches[0]
        annotations = tuple(sorted(annotations_by_variant.get(variant["text_variant_id"], []),
                                   key=lambda row: row["annotation_id"]))
        items.append(ReviewItem(challenge_id, variant["text_variant_id"], variant["text"], annotations))
    return items


def filter_review_items(items: list[ReviewItem], *, mode: str, value: str = "") -> list[ReviewItem]:
    if mode == "unreviewed": return [item for item in items if not item.human_reviewed]
    if mode == "reviewed": return [item for item in items if item.human_reviewed]
    if mode == "status":
        return [item for item in items if item.current is not None and item.current.get("status") == value]
    if mode == "rejections":
        return [item for item in items if item.current is not None
                and item.current.get("status") in {"unsupported", "ambiguous"}]
    if mode == "id": return [item for item in items if item.challenge_id == value.upper()]
    if mode == "search": return [item for item in items if value.casefold() in item.text.casefold()]
    if mode == "all": return list(items)
    raise ValueError("Unknown registry annotation filter")


def _choose_prior(item: ReviewItem, input_func: Input, output: Output) -> str | None:
    if not item.annotations: return None
    current = item.current
    if current is not None:
        value = input_func(
            f"Revise {current['annotation_id']} (Enter), or type 'new' for an independent annotation: ").strip()
        return None if value.casefold() == "new" else current["annotation_id"]
    output("Several legacy annotations exist; their order will not be inferred:")
    for row in item.annotations:
        output(f"  {row['annotation_id']}: {row.get('status')} [{row.get('review_status', 'legacy')}]")
    while True:
        value = input_func("Annotation ID to revise, 'new', or 'skip': ").strip()
        if value.casefold() == "skip": return "skip"
        if value.casefold() == "new": return None
        if value in {row["annotation_id"] for row in item.annotations}: return value
        output("Choose one of the displayed annotation IDs, new, or skip.")


def run_registry_review(registry_root: Path, challenge_source: Path, reviewer: str, *,
                        items: list[ReviewItem] | None = None,
                        input_func: Input = input, output: Output = print) -> dict[str, int | bool]:
    """Review selected items, saving each confirmed annotation immediately."""
    if not reviewer.strip(): raise ValueError("Reviewer identifier cannot be empty")
    snapshot = load_registry(registry_root)
    selected = items if items is not None else collected_review_items(snapshot, challenge_source)
    completed = skipped = 0
    quit_early = False
    for position, selected_item in enumerate(selected, 1):
        # Reload so every save and revision choice observes the latest registry.
        snapshot = load_registry(registry_root)
        item = next(row for row in collected_review_items(snapshot, challenge_source)
                    if row.challenge_id == selected_item.challenge_id)
        output("")
        output(f"[{position}/{len(selected)}] {item.challenge_id} ({item.text_variant_id})")
        output(item.text)
        for row in item.annotations:
            output(f"  {row['annotation_id']}: status={row.get('status')} "
                   f"state={row.get('annotation_state', 'legacy')} review={row.get('review_status', 'legacy')}")
        action = input_func("Enter=annotate/revise, s=skip, q=quit: ").strip().casefold()
        if action in {"q", ":quit"}: quit_early = True; break
        if action in {"s", "skip"}: skipped += 1; continue
        prior = _choose_prior(item, input_func, output)
        if prior == "skip": skipped += 1; continue
        choice = input_func("Status (1=translated, 2=unsupported, 3=ambiguous, 0=cancel): ").strip()
        status = {"1": "translated", "2": "unsupported", "3": "ambiguous"}.get(choice)
        if status is None:
            skipped += 1; continue
        grammar = reason = ""
        if status == "translated": grammar = input_func("Canonical CHALLENGE(...) grammar: ").strip()
        else: reason = input_func("Reason: ").strip()
        notes = input_func("Review notes (optional): ").strip()
        summary = grammar if status == "translated" else reason
        output(f"Proposed {status}: {summary}")
        if input_func("Save this human-reviewed annotation? [y/N]: ").strip().casefold() != "y":
            skipped += 1; continue
        paths = RegistryPaths(registry_root)
        kwargs = dict(status=status, reason=reason, provenance="human_annotation",
                      reviewer=reviewer.strip(), human_reviewed=True, notes=notes)
        if prior is None:
            add_annotation(snapshot, paths, item.challenge_id, item.text_variant_id,
                           grammar or None, **kwargs)
        else:
            revise_annotation(snapshot, paths, prior, grammar or None, **kwargs)
        completed += 1
        output(f"Saved {item.challenge_id}.")
    return {"selected": len(selected), "completed": completed, "skipped": skipped,
            "quit_early": quit_early}
