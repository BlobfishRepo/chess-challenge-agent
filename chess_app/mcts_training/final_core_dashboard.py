"""Read the immutable final benchmark and aggregate its small progress files."""

from collections import Counter
from functools import lru_cache
import json

from chess_app.mcts_training.core_stockfish_report import MODES


FIGURES = {
    "/final/policy-training.pdf": ("training-report-*", "policy-training.pdf"),
    "/final/value-calibration.pdf": ("training-report-*", "value-calibration.pdf"),
    **{f"/stockfish/{mode}/outcomes.pdf": ("eval-report-*", f"{mode}-outcomes.pdf") for mode in MODES},
    **{f"/final/{mode}-adherence.pdf": ("eval-report-*", f"{mode}-adherence.pdf")
       for mode in MODES if mode != "standard"},
}


def latest_figures(root):
    figures = {}
    for route, (pattern, name) in FIGURES.items():
        options = []
        for path in root.glob(f"{pattern}/{name}"):
            try:
                options.append((path.stat().st_mtime_ns, path))
            except OSError:
                continue
        if options:
            figures[route] = max(options)[1]
    return figures


@lru_cache(maxsize=4)
def final_manifest(root, _modified):
    from chess_app.mcts_training.final_core_benchmark import scheduled_games

    suite = json.loads((root / "benchmark.json").read_text(encoding="utf-8"))
    planned = {}
    for mode in MODES:
        planned[mode] = Counter((condition["split"], rung["label"], candidate["label"])
                                for _, _, condition, candidate, rung, *_ in scheduled_games(suite, mode))
    return suite, planned


def read_final_progress(root):
    suite, plans = final_manifest(root, (root / "benchmark.json").stat().st_mtime_ns)
    figures = latest_figures(root)
    results = []
    count_fields = ("win", "draw", "loss", "truncated", "candidate_rule_losses", "opponent_rule_losses")
    for mode, plan in plans.items():
        merged = {key: Counter() for key in plan}
        statuses = Counter()
        for path in (root / "shards" / mode).glob("*/progress.json"):
            try:
                shard = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            statuses[shard["status"]] += 1
            for row in shard["cells"]:
                key = (row["split"], row["opponent"], row["candidate"])
                if key in merged:
                    merged[key].update({field: row.get(field, 0) for field in count_fields})
        cells = []
        recorded = cutoffs = 0
        for (split, opponent, candidate), expected in plan.items():
            count = merged[split, opponent, candidate]
            finished = sum(count[field] for field in ("win", "draw", "loss"))
            cutoffs += count["truncated"]
            recorded += finished + count["truncated"]
            cells.append({"split": split, "opponent": opponent, "candidate": candidate,
                          "planned": expected, "pending": expected - finished - count["truncated"],
                          "score": (count["win"] + .5 * count["draw"]) / finished if finished else None,
                          **{field: count[field] for field in count_fields}})
        planned = sum(plan.values())
        status = ("complete" if recorded == planned else "running" if statuses["running"] else
                  "waiting" if not statuses else "incomplete" if statuses["error"] or statuses["paused"] else "in progress")
        results.append({"mode": mode, "status": status, "planned": planned, "recorded": recorded, "truncated": cutoffs,
                        "final_benchmark": True, "shards_complete": statuses["complete"],
                        "shards_planned": suite["shards_per_mode"], "cells": cells,
                        "chart_ready": f"/stockfish/{mode}/outcomes.pdf" in figures,
                        "adherence_ready": f"/final/{mode}-adherence.pdf" in figures})
    return results
