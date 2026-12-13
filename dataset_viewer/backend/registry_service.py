from __future__ import annotations

from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
import re
from typing import Any, Iterable

from chess_app.grammar import challenge_text, parse_challenge, validate_challenge
from chess_app.registry.ids import challenge_id_parts
from chess_app.registry.storage import RegistrySnapshot, load_registry
from chess_app.registry.drafts import eligible_examples


_NUMERIC_QUERY = re.compile(r"^(?:CH)?0*(\d{1,6})(?:-0*(\d{1,4}))?$", re.IGNORECASE)
_ID_QUERY = re.compile(r"(?:ch)?[0-9]*(?:-[0-9]*)?", re.IGNORECASE)
_WORD = re.compile(r"[^\W_]+")
_COMMON = frozenset("a an the to of in on and or is are you your do must with".split())


def _word_similarity(query: str, word: str) -> float:
    if query == word:
        return 1.
    if len(query) >= 2 and word.startswith(query):
        return .86
    if len(query) >= 3 and query in word:
        return .78
    if min(len(query), len(word)) < 4 or abs(len(query) - len(word)) > 3:
        return 0.
    ratio = SequenceMatcher(None, query, word).ratio()
    return .8 * ratio if ratio >= .75 else 0.


def _text_relevance(phrase: str, keywords: list[str], text: str, words: set[str]) -> float:
    if phrase == text:
        return 4.
    if phrase in text:
        return 3.
    matches = [max((_word_similarity(query, word) for word in words), default=0.)
               for query in keywords]
    coverage = sum(matches) / len(matches)
    return coverage * 2 if coverage >= .4 and any(matches) else 0.


def active_annotations(annotations: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Resolve active revisions per wording while retaining legacy records with no revision metadata."""
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in annotations:
        groups[str(row.get("text_variant_id") or "")].append(row)
    resolved = []
    for rows in groups.values():
        explicit = [row for row in rows if row.get("annotation_state") == "active"]
        resolved.extend(explicit or [row for row in rows if row.get("annotation_state") != "superseded"])
    return resolved


def normalize_challenge_search(value: str) -> tuple[str, str | None] | None:
    match = _NUMERIC_QUERY.fullmatch(value.strip())
    if not match:
        return None
    root = f"CH{int(match.group(1)):06d}"
    suffix = f"{int(match.group(2)):04d}" if match.group(2) is not None else None
    return root, suffix


def coverage_for(annotations: Iterable[dict[str, Any]]) -> dict[str, Any]:
    rows = active_annotations(annotations)
    translated = []
    rejected = []
    for row in rows:
        if row.get("status") == "translated" and row.get("grammar"):
            try:
                validate_challenge(parse_challenge(row["grammar"]))
                translated.append(row)
            except (TypeError, ValueError):
                pass
        elif row.get("status") in {"ambiguous", "unsupported"}:
            rejected.append(row)
    reviewed = any(row.get("human_reviewed") is True and row.get("review_status") == "approved" for row in rows)
    if translated:
        status = "translated"
    elif rejected:
        status = "ambiguous_or_unsupported"
    else:
        status = "missing"
    return {"coverage_status": status, "has_valid_translation": bool(translated),
            "has_rejected_annotation": bool(rejected), "human_reviewed": reviewed,
            "unreviewed": any(row.get("human_reviewed") is not True for row in rows),
            "active_annotation_count": len(rows)}


class RegistryService:
    """Read model for registry data; future writes can remain behind this boundary."""
    def __init__(self, registry_root: Path):
        self.registry_root = registry_root
        self.reload()

    def reload(self) -> None:
        self.snapshot: RegistrySnapshot = load_registry(self.registry_root)
        self.challenges = {row["challenge_id"]: row for row in self.snapshot.challenges}
        self.variants: dict[str, list[dict]] = defaultdict(list)
        self.annotations_by_challenge: dict[str, list[dict]] = defaultdict(list)
        self.annotations_by_variant: dict[str, list[dict]] = defaultdict(list)
        self.examples_by_challenge: dict[str, list[dict]] = defaultdict(list)
        self.example_memberships: dict[str, list[dict]] = defaultdict(list)
        self.memberships_by_challenge: dict[str, list[dict]] = defaultdict(list)
        for row in self.snapshot.text_variants:
            self.variants[row["challenge_id"]].append(row)
        for row in self.snapshot.annotations:
            self.annotations_by_challenge[row["challenge_id"]].append(row)
            self.annotations_by_variant[row["text_variant_id"]].append(row)
        examples = {row["example_id"]: row for row in self.snapshot.examples}
        for row in self.snapshot.examples:
            self.examples_by_challenge[row["challenge_id"]].append(row)
        for dataset in self.snapshot.datasets:
            for member in dataset.get("examples", []):
                membership = {"dataset_id": dataset["dataset_id"], "split": member.get("split"),
                              "example_id": member.get("example_id"),
                              "split_strategy": dataset.get("split_strategy")}
                self.example_memberships[member.get("example_id")].append(membership)
                example = examples.get(member.get("example_id"))
                if example:
                    self.memberships_by_challenge[example["challenge_id"]].append(membership)
        self._gameplay_catalog = self._build_gameplay_catalog(examples)

    def _build_gameplay_catalog(self, examples: dict[str, dict]):
        # Exclude entire test families, even when a sibling or the same challenge
        # appears in another release's training split.
        protected_roots = set()
        for dataset in self.snapshot.datasets:
            for member in dataset.get("examples", []):
                if member.get("split") == "test":
                    example = examples.get(member.get("example_id"), {})
                    cid = example.get("challenge_id") or member.get("challenge_id")
                    if cid:
                        protected_roots.add(challenge_id_parts(cid)[0])
        catalog = []
        for cid, record in self.challenges.items():
            if record["root_id"] in protected_roots:
                continue
            text = (record.get("challenge_text") or "").strip()
            if not text:
                continue
            primary_ids = {item["text_variant_id"] for item in self.variants[cid]
                           if item.get("variant_type") == "canonical" and item.get("text", "").strip() == text}
            annotations = active_annotations(row for row in self.annotations_by_challenge[cid]
                                             if row.get("text_variant_id") in primary_ids)
            reference = None
            for row in sorted(annotations, key=lambda item: (
                    item.get("review_status") != "approved", item.get("annotation_id") or "")):
                if row.get("status") != "translated" or not row.get("grammar"):
                    continue
                try:
                    reference = challenge_text(validate_challenge(parse_challenge(row["grammar"])))
                except (TypeError, ValueError):
                    continue
                break
            words = _WORD.findall(text.casefold())
            catalog.append(({"challenge_id": cid, "text": text,
                             "has_valid_translation": reference is not None,
                             "reference_grammar": reference},
                            " ".join(words), set(words)))
        return tuple(catalog)

    def gameplay_challenges(self, query: str = "", *, offset: int = 0, limit: int = 30,
                            grammar_only: bool = True) -> dict:
        query = query.strip().casefold()
        id_query = bool(query and _ID_QUERY.fullmatch(query))
        normalized = normalize_challenge_search(query) if id_query else None
        exact = "-".join(part for part in normalized if part).casefold() if normalized else None
        tokens = _WORD.findall(query)
        keywords = [token for token in tokens if token not in _COMMON] or tokens
        phrase = " ".join(tokens)
        ranked = []
        for item, text, words in self._gameplay_catalog:
            if grammar_only and not item["has_valid_translation"]:
                continue
            cid = item["challenge_id"].casefold()
            supported = int(item["has_valid_translation"])
            if not query:
                rank = (0, 0, supported)
            elif id_query and query not in {"-", "ch-"}:
                fragment = query.removeprefix("ch")
                if cid == exact or cid == query:
                    rank = (3, 0, supported)
                elif fragment in cid.removeprefix("ch") or (exact and cid.startswith(exact + "-")):
                    rank = (2, int(cid.removeprefix("ch").startswith(fragment)), supported)
                else:
                    continue
            elif keywords and (relevance := _text_relevance(phrase, keywords, text, words)):
                rank = (1, relevance + .2 * supported, supported)
            else:
                continue
            ranked.append((rank, text or item["text"].casefold(), item))
        ranked.sort(key=lambda row: (*(-value for value in row[0]), row[2]["challenge_id"]))
        unique = {}
        for _, wording, item in ranked:
            unique.setdefault(wording, item)
        rows = list(unique.values())
        return {"count": len(rows), "items": rows[offset:offset + limit]}

    def datasets(self) -> list[dict[str, Any]]:
        return [{"dataset_id": row["dataset_id"], "created_at": row.get("created_at"),
                 "grammar_version": row.get("grammar_version"), "split_strategy": row.get("split_strategy"),
                 "split_mode": row.get("split_mode", "train_validation_test"),
                 "count": len(row.get("examples", [])),
                 "collection_kind": row.get("collection_kind", "training_release"),
                 "evaluation_role": row.get("evaluation_role"), "name": row.get("name"),
                 "description": row.get("description"), "purpose": row.get("purpose"),
                 "tags": row.get("tags", []),
                 "split_counts": {name: sum(member.get("split") == name for member in row.get("examples", []))
                                  for name in ("train", "validation", "test", "unassigned")}}
                for row in self.snapshot.datasets]

    def _row(self, challenge: dict[str, Any]) -> dict[str, Any]:
        cid = challenge["challenge_id"]
        root, suffix = challenge_id_parts(cid)
        variants = self.variants[cid]
        memberships = self.memberships_by_challenge[cid]
        coverage = coverage_for(self.annotations_by_challenge[cid])
        return {"challenge_id": cid, "root_id": challenge["root_id"], "parent_id": challenge.get("parent_id"),
                "root_number": int(root[2:]), "derived_suffix": suffix, "is_derived": suffix is not None,
                "description": challenge.get("challenge_text", ""), "source": challenge.get("source"),
                "status": challenge.get("status"), "generation_method": challenge.get("generation_method"),
                "variant_count": len(variants),
                "paraphrase_count": sum(row.get("variant_type") == "paraphrase" for row in variants),
                "example_count": len(self.examples_by_challenge[cid]),
                "dataset_count": len({row["dataset_id"] for row in memberships}),
                "memberships": memberships, **coverage}

    def list_challenges(self, *, search: str = "", dataset_id: str | None = None,
                        split: str | None = None, coverage: str | None = None,
                        review: str | None = None, membership: str | None = None,
                        performance: str | None = None, performance_keys: set[str] | None = None,
                        performance_statuses: dict[str, str] | None = None) -> list[dict[str, Any]]:
        rows = [self._row(row) for row in self.snapshot.challenges]
        if performance_statuses is not None:
            for row in rows:
                row["performance_status"] = performance_statuses.get(row["challenge_id"])
        query = search.strip()
        normalized = normalize_challenge_search(query) if query else None
        if query:
            folded = query.casefold()
            def matches(row: dict) -> bool:
                if normalized:
                    root, suffix = normalized
                    return row["root_id"] == root and (suffix is None or row["challenge_id"] == f"{root}-{suffix}")
                if folded in row["challenge_id"].casefold() or folded in row["description"].casefold():
                    return True
                return any(folded in variant.get("text", "").casefold() for variant in self.variants[row["challenge_id"]])
            rows = [row for row in rows if matches(row)]
        if dataset_id:
            rows = [row for row in rows if any(item["dataset_id"] == dataset_id for item in row["memberships"])]
        if split:
            rows = [row for row in rows if any(item["split"] == split and (not dataset_id or item["dataset_id"] == dataset_id)
                                              for item in row["memberships"])]
        if coverage:
            rows = [row for row in rows if row["coverage_status"] == coverage]
        if review == "reviewed": rows = [row for row in rows if row["human_reviewed"]]
        if review == "unreviewed": rows = [row for row in rows if row["unreviewed"]]
        if membership == "included": rows = [row for row in rows if row["dataset_count"] > 0]
        if membership == "excluded": rows = [row for row in rows if row["dataset_count"] == 0]
        if performance and performance_keys is not None:
            rows = [row for row in rows if f"{row['challenge_id']}:{performance}" in performance_keys]
        return sorted(rows, key=lambda row: (row["root_number"], row["derived_suffix"] or 0))

    def detail(self, challenge_id: str) -> dict[str, Any]:
        if challenge_id not in self.challenges:
            raise KeyError(challenge_id)
        challenge = self.challenges[challenge_id]
        family_ids = sorted(row["challenge_id"] for row in self.snapshot.challenges
                            if row["root_id"] == challenge["root_id"])
        variants = []
        for variant in self.variants[challenge_id]:
            annotations = []
            for annotation in self.annotations_by_variant[variant["text_variant_id"]]:
                annotations.append({**annotation,
                    "reward_machine": visualize_annotation(annotation)})
            variants.append({**variant, "annotations": annotations})
        eligibility = {row["example_id"]: row for row in eligible_examples(self.snapshot, challenge_id)}
        examples = [{**row, "memberships": self.example_memberships[row["example_id"]],
                     "eligible_for_curation": eligibility.get(row["example_id"], {}).get("eligible", False),
                     "ineligibility_reason": eligibility.get(row["example_id"], {}).get("ineligibility_reason")}
                    for row in self.examples_by_challenge[challenge_id]]
        annotation_ids = {row["annotation_id"] for row in self.annotations_by_challenge[challenge_id]}
        reviews = [row for row in self.snapshot.annotation_reviews if row.get("annotation_id") in annotation_ids]
        grammar_groups: dict[str, dict[str, Any]] = {}
        canonical_variant_ids = {row["text_variant_id"] for row in variants if row.get("variant_type") == "canonical"}
        for annotation in active_annotations(self.annotations_by_challenge[challenge_id]):
            if (annotation.get("status") != "translated"
                    or not annotation.get("grammar")):
                continue
            try:
                canonical = challenge_text(validate_challenge(parse_challenge(annotation["grammar"])))
            except (TypeError, ValueError):
                continue
            group = grammar_groups.setdefault(canonical, {"grammar": canonical, "annotations": [],
                "reward_machine": visualize_annotation({**annotation, "grammar": canonical})})
            group["annotations"].append({key: annotation.get(key) for key in (
                "annotation_id", "text_variant_id", "review_status", "human_reviewed", "reviewer",
                "provenance", "annotator", "annotation_state", "revision_number")})
        grammars = list(grammar_groups.values())
        for group in grammars:
            group["annotations"].sort(key=lambda row: (
                row.get("review_status") != "approved",
                row.get("text_variant_id") not in canonical_variant_ids,
                row.get("annotation_id") or ""))
        grammars.sort(key=lambda group: (
            not any(row.get("review_status") == "approved" for row in group["annotations"]),
            not any(row.get("text_variant_id") in canonical_variant_ids for row in group["annotations"]),
            group["grammar"]))
        grammar_summary = {"primary": grammars[0] if grammars else None, "alternatives": grammars[1:],
                           "distinct_count": len(grammars), "disagreement": len(grammars) > 1}
        return {"challenge": {**challenge, **self._row(challenge)}, "family_ids": family_ids,
                "variants": variants, "examples": examples,
                "memberships": self.memberships_by_challenge[challenge_id], "reviews": reviews,
                "grammar_summary": grammar_summary}

    def inference_input(self, challenge_id: str, text_variant_id: str | None = None) -> tuple[str, dict | None]:
        detail = self.detail(challenge_id)
        variants = detail["variants"]
        if text_variant_id:
            variant = next((row for row in variants if row["text_variant_id"] == text_variant_id), None)
            if variant is None: raise ValueError("Text variant does not belong to the challenge")
            text = variant["text"]
        else:
            variant = next((row for row in variants if row.get("variant_type") == "canonical"), None)
            text = detail["challenge"]["challenge_text"]
        ground = None
        if variant:
            ground = next((row for row in active_annotations(variant["annotations"])
                           if row.get("status") == "translated"
                           and row.get("grammar")), None)
        return text, ground


def visualize_annotation(annotation: dict[str, Any]) -> dict[str, Any] | None:
    if annotation.get("status") != "translated": return None
    from dataset_viewer.backend.reward_adapter import visualize_grammar
    return visualize_grammar(annotation.get("grammar"))
