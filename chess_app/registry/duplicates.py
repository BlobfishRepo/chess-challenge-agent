"""Conservative duplicate diagnostics; semantic candidates are never auto-merged."""

from __future__ import annotations

from difflib import SequenceMatcher
from itertools import combinations

from chess_app.nlp.contracts import normalize_text
from .storage import RegistrySnapshot


def duplicate_report(snapshot: RegistrySnapshot, threshold: float = .86) -> dict:
    exact: dict[str, list[str]] = {}
    for row in snapshot.text_variants:
        exact.setdefault(normalize_text(row["text"]), []).append(row["text_variant_id"])
    exact_groups = [sorted(ids) for ids in exact.values() if len(ids) > 1]
    canonical = [row for row in snapshot.text_variants if row.get("variant_type") == "canonical"]
    near = []
    for left, right in combinations(canonical, 2):
        if left["challenge_id"] == right["challenge_id"]: continue
        score = SequenceMatcher(None, normalize_text(left["text"]), normalize_text(right["text"])).ratio()
        if score >= threshold:
            near.append({"left_challenge_id": left["challenge_id"], "right_challenge_id": right["challenge_id"],
                         "similarity": round(score, 4), "review_status": "candidate_only"})
    return {"exact_duplicate_variant_groups": exact_groups, "near_duplicate_challenge_candidates": near,
            "semantic_duplicates": "manual review required; no automatic merges"}
