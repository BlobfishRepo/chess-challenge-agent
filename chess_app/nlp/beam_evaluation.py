"""Score ranked translations after generation using the historical meaning key."""

from collections.abc import Iterable
from math import ceil
from statistics import mean, median
from time import perf_counter

from chess_app.nlp.constrained_evaluation import _assess
from chess_app.nlp.contracts import TranslationResult, meaning_key


def assess_ranked(candidates: list[dict], reference: TranslationResult) -> dict:
    seen = set()
    first_correct = None
    details = []
    for rank, candidate in enumerate(candidates, 1):
        translated = candidate["translation"]
        parsed = TranslationResult.from_dict(translated) if translated else None
        status = parsed.status if parsed else "invalid"
        executable = status == "translated"
        if executable:
            try:
                parsed.compile()
            except ValueError:
                executable = False
        same = bool(parsed and meaning_key(parsed) == meaning_key(reference))
        syntax = _assess(candidate["raw_generation"], reference.grammar)
        key = meaning_key(parsed) if executable else None
        duplicate = executable and key in seen
        if executable:
            seen.add(key)
            if same and not duplicate and first_correct is None:
                first_correct = rank
        details.append({**candidate, "rank": rank, "status": status, "executable": executable,
                        "status_correct": status == reference.status,
                        "canonical_match": same,
                        "syntax_valid": syntax.get("syntax_valid", False),
                        "static_valid": syntax.get("static_valid", False),
                        "duplicate_executable": duplicate})
    if first_correct is None and reference.status != "translated":
        first_correct = next((c["rank"] for c in details if c["canonical_match"]), None)
    return {"candidates": details, "first_correct_rank": first_correct,
            "distinct_executable": len(seen)}


def ranked_metrics(rows: list[dict]) -> dict:
    tops = [row["candidates"][0] for row in rows]
    latency = sorted(row["latency_seconds"] for row in rows)
    if not latency:
        raise ValueError("Ranked evaluation requires at least one example")
    return {"examples": len(rows), "top1_exact": sum(c["canonical_match"] for c in tops),
            "oracle_exact": sum(row["first_correct_rank"] is not None for row in rows),
            "top1_status_correct": sum(c["status_correct"] for c in tops),
            "top1_syntax_valid": sum(c["syntax_valid"] for c in tops),
            "top1_static_valid": sum(c["static_valid"] for c in tops),
            "top1_executable": sum(c["executable"] for c in tops),
            "top1_truncated": sum(c["truncated"] for c in tops),
            "top1_incomplete": sum(not c["finished"] for c in tops),
            "returned_candidates": sum(len(row["candidates"]) for row in rows),
            "candidate_incomplete": sum(not c["finished"] for row in rows for c in row["candidates"]),
            "candidate_truncated": sum(c["truncated"] for row in rows for c in row["candidates"]),
            "duplicate_executable_candidates": sum(c["duplicate_executable"] for row in rows for c in row["candidates"]),
            "mean_distinct_executable": mean(row["distinct_executable"] for row in rows),
            "latency_mean_seconds": mean(latency), "latency_median_seconds": median(latency),
            "latency_p95_seconds": latency[ceil(.95 * len(latency)) - 1],
            "summed_inference_seconds": sum(latency)}


def evaluate_ranked(translator, rows: Iterable[dict], *, width: int, count: int) -> dict:
    started = perf_counter()
    details = []
    for row in rows:
        before = perf_counter()
        candidates = translator.inspect_candidates(row["text"], beam_width=width, candidate_count=count)
        elapsed = perf_counter() - before
        reference = TranslationResult.from_dict(row["target"])
        details.append({"example_id": row["example_id"], "text": row["text"],
                        "expected": reference.to_dict(), "latency_seconds": elapsed,
                        **assess_ranked(candidates, reference)})
    return {"beam_width": width, "candidate_count": count, "details": details,
            "metrics": {**ranked_metrics(details), "evaluation_seconds": perf_counter() - started},
            "limitations": "Oracle exact match uses reference labels only after ranked inference."}
