"""Deterministic target-level export and future realization import support."""

from collections import defaultdict
from difflib import SequenceMatcher

from chess_app.nlp.contracts import text_hash
from chess_app.nlp.deterministic_profiles import normalized_wording


def batch_targets(export, batch_size=100):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    targets = export["targets"]
    # Contrastive families remain contiguous because exports sort by this key.
    groups = defaultdict(list)
    order = []
    for row in targets:
        key = row.get("contrast_family") or "target:" + row["target_id"]
        if key not in groups:
            order.append(key)
        groups[key].append(row)
    batches, current = [], []
    for key in order:
        group = groups[key]
        if current and len(current) + len(group) > batch_size:
            batches.append(current); current = []
        current.extend(group)
    if current:
        batches.append(current)
    return [{"schema": "target-realization-export-v1", "batch_index": index,
             "batch_id": text_hash("\n".join(row["target_id"] + row["grammar_sha256"] for row in rows)),
             "response_schema": {"target_id": "string", "grammar_sha256": "string",
                                 "wordings": ["string"], "semantic_concerns": ["string"]},
             "targets": rows} for index, rows in enumerate(batches, 1)]


def import_target_wordings(export, response, *, near_duplicate_threshold=.92):
    """Validate a response without changing registry or split membership."""
    sources = {row["target_id"]: row for row in export["targets"]}
    accepted, rejected, flags = [], [], []
    seen = {normalized_wording(text) for row in sources.values()
            for text in (row.get("controlled_description"), row.get("natural_deterministic")) if text}
    for item in response.get("targets", []):
        target = sources.get(item.get("target_id"))
        if target is None:
            rejected.append({"target_id": item.get("target_id"), "reason": "unknown_target"}); continue
        if item.get("grammar_sha256") != target["grammar_sha256"]:
            rejected.append({"target_id": item["target_id"], "reason": "stale_source_hash"}); continue
        local = set()
        for wording in item.get("wordings", []):
            norm = normalized_wording(wording)
            if not norm or norm in seen or norm in local:
                rejected.append({"target_id": item["target_id"], "wording": wording,
                                 "reason": "duplicate_wording"}); continue
            comparisons = list(seen | local)
            if any(SequenceMatcher(None, norm, prior).ratio() >= near_duplicate_threshold
                   for prior in comparisons):
                flags.append({"target_id": item["target_id"], "wording": wording,
                              "reason": "near_duplicate_wording"})
            local.add(norm)
            accepted.append({"target_id": item["target_id"], "grammar": target["grammar"],
                             "grammar_sha256": target["grammar_sha256"], "wording": wording,
                             "wording_sha256": text_hash(wording), "training_eligible": False,
                             "review_status": "pending_semantic_review",
                             "contrast_family": target.get("contrast_family"),
                             "contrast_memberships": target.get("contrast_memberships", []),
                             "provisional_split": target.get("provisional_split"),
                             "provenance": {"schema": response.get("schema"),
                                            "batch_id": response.get("batch_id")}})
        seen.update(local)
        for concern in item.get("semantic_concerns", []):
            flags.append({"target_id": item["target_id"], "reason": "semantic_concern",
                          "detail": concern})
    return {"schema": "target-realization-import-review-v1", "accepted": accepted,
            "rejected": rejected, "flags": flags}
