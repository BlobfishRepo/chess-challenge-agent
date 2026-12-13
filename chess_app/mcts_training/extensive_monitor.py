"""Development-only loss and playing checks; no test data or replay writes."""
from collections import Counter
from dataclasses import asdict, replace
from functools import partial
import json
import math
from time import perf_counter

import torch

from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.full_game import pgn_text
from chess_app.mcts_training.full_game_value import spaced_samples, trajectory_key
from chess_app.mcts_training.parallel_games import GameRequest, freeze_model, GameCollector
from chess_app.mcts_training.train import sample_predictions
from chess_app.mcts_training.learning_protocol import trajectory_digest
from chess_app.mcts_training.validation import summarize_search


class SliceBudget:
    def __init__(self, parent, seconds):
        self.parent = parent
        self.deadline = perf_counter() + parent.remaining(seconds)

    @property
    def training_done(self):
        return self.parent.training_done or perf_counter() >= self.deadline

    def remaining(self, limit):
        return min(self.parent.remaining(limit), max(0., self.deadline - perf_counter()))


def collect_value_cohort(model, specs, config, args, output, budget, collector, *,
                         directory_name="value-validation", excluded=None, purpose="value_development"):
    """Freeze a complete cohort; retry missing games with reserved fresh seeds."""
    directory = output / directory_name
    directory.mkdir(parents=True)
    cohort_budget = SliceBudget(budget, args.value_validation_seconds)
    slots = [(spec, color) for _ in range(args.value_validation_games // 2)
             for spec in sorted(specs, key=lambda item: bool(item.rules)) for color in (True, False)]
    tries = [0] * len(slots)
    filled, cohort, seen = set(), [], set()
    with (directory / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (directory / "games.pgn").open("x", encoding="utf-8") as pgn:
        while not cohort_budget.training_done:
            jobs, indices = [], {}
            for index, (spec, color) in enumerate(slots):
                if index in filled or tries[index] >= args.value_validation_attempts:
                    continue
                seed = args.value_validation_seed + index * args.value_validation_attempts + tries[index]
                tries[index] += 1
                jobs.append(GameRequest(spec.name, spec.text, color, seed))
                indices[seed] = index
            if not jobs:
                break
            for job, samples, record in collector.collect(model, config, jobs, device=args.device,
                    max_plies=args.development_max_plies, game_seconds=args.value_validation_game_seconds,
                    budget=cohort_budget, forbidden_groups=set()):
                record.update(challenge=job.name, grammar=job.grammar, split=purpose)
                key = trajectory_key(record)
                overlap = trajectory_digest(record) in (excluded or set())
                eligible = record["outcome"] == "completed" and bool(samples) and key not in seen and not overlap
                record["seen_training_trajectory"] = overlap
                record["value_development_eligible"] = eligible
                if eligible:
                    seen.add(key)
                    filled.add(indices[job.seed])
                    cohort.append({"challenge": job.name, "color": job.color, "challenged_color": job.color,
                        "seed": job.seed, "moves": record["moves"], "return": record["reward_diagnostics"]["terminal_return"],
                        "samples": spaced_samples(samples)})
                stream.write(json.dumps(record, allow_nan=False) + "\n")
                stream.flush()
                pgn.write(pgn_text(record, event="Frozen reference development; never optimized"))
                pgn.flush()
                print(f"Value development: {len(filled)}/{len(slots)} slots; {job.name}, "
                      f"{record['outcome']}, {len(record['moves'])} plies", flush=True)
    atomic_json(directory / "cohort.json", {"planned_games": len(slots), "completed_labeled_games": len(cohort),
        "missing_slots": [{"challenge": spec.name, "color": "white" if color else "black", "attempts": tries[i]}
                          for i, (spec, color) in enumerate(slots) if i not in filled],
        "games": [{key: value for key, value in game.items() if key != "samples"} for game in cohort],
        "optimization_samples": 0})
    return cohort


def fixed_loss(model, cohort, *, device, conditions, minimum_games=12):
    groups = {}
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for game in cohort:
                samples = game["samples"]
                logits, values, mask, target = sample_predictions(model, samples, device)
                logp = logits.masked_fill(~mask, -1e9).log_softmax(1)
                ce = -(target * logp).sum(1).mean().item()
                entropy = -(target * target.clamp_min(1e-30).log()).sum(1).mean().item()
                labels = torch.tensor([sample.value for sample in samples], device=device)
                mse = (values - labels).square().mean().item()
                groups.setdefault(game["challenge"], []).append((ce, max(0., ce - entropy), mse, game["color"]))
    finally:
        model.train(was_training)
    means = [tuple(sum(row[i] for row in rows) / len(rows) for i in range(3)) for rows in groups.values()]
    adequate = len(cohort) >= minimum_games and all(
        name in groups and {row[3] for row in groups[name]} == {True, False} for name in conditions)
    values = [sum(row[i] for row in means) / len(means) if means else None for i in range(3)]
    return {"cross_entropy": values[0], "policy_kl": values[1], "value_mse": values[2],
            "loss": values[1] + values[2] if means else None, "adequate": adequate,
            "games": len(cohort), "conditions": len(groups),
            "missing_color_conditions": [name for name in conditions if name not in groups
                or {row[3] for row in groups[name]} != {True, False}],
            "aggregation": "equal positions per game, games per condition, then conditions; fixed reference targets"}


class StopMonitor:
    def __init__(self, *, burn_in=1000, loss_patience=3, strength_patience=5,
                 loss_tolerance=.2, score_delta=.05, max_inadequate_probes=2, state=None):
        self.settings = dict(burn_in=burn_in, loss_patience=loss_patience,
            strength_patience=strength_patience, loss_tolerance=loss_tolerance, score_delta=score_delta,
            max_inadequate_probes=max_inadequate_probes)
        self.state = state if state is not None else {
            "best_loss": None, "loss_bad_checks": 0, "lr_reduced": False,
            "best_score": None, "best_ordinary_score": None, "strength_bad_checks": 0,
            "adequate_loss_checks": 0, "adequate_strength_checks": 0, "stop_reason": None,
            "coverage_bad_checks": 0}

    def loss_check(self, report, attempts):
        if not report["adequate"]:
            return {"action": "insufficient_loss_coverage"}
        value = report["loss"]
        if value is None or not math.isfinite(value):
            raise RuntimeError("Nonfinite fixed development loss")
        state = self.state
        state["adequate_loss_checks"] += 1
        if state["best_loss"] is None or value < state["best_loss"]:
            state["best_loss"] = value
        bad = value > max(state["best_loss"], .001) * (1 + self.settings["loss_tolerance"])
        state["loss_bad_checks"] = state["loss_bad_checks"] + 1 if bad and attempts >= self.settings["burn_in"] else 0
        if state["loss_bad_checks"] >= self.settings["loss_patience"]:
            state["loss_bad_checks"] = 0
            if not state["lr_reduced"]:
                state["lr_reduced"] = True
                return {"action": "halve_learning_rate"}
            state["stop_reason"] = "persistent_development_loss_regression"
            return {"action": "stop"}
        return {"action": "continue"}

    def strength_check(self, report, attempts):
        if report.get("stage_interrupted"):
            return {"action": "stage_interrupted", "new_best": False}
        if not report["adequate"]:
            self.state["coverage_bad_checks"] = self.state.get("coverage_bad_checks", 0) + 1
            if self.state["coverage_bad_checks"] >= self.settings["max_inadequate_probes"]:
                self.state["stop_reason"] = "development_playing_coverage_unavailable"
            return {"action": "insufficient_playing_coverage", "new_best": False}
        state = self.state
        state["coverage_bad_checks"] = 0
        state["adequate_strength_checks"] += 1
        score, ordinary = report["score"], report["ordinary_score"]
        improved = state["best_score"] is None or (
            score > state["best_score"] + self.settings["score_delta"]
            and ordinary >= state["best_ordinary_score"] - .05)
        if improved:
            state.update(best_score=score, best_ordinary_score=ordinary, strength_bad_checks=0)
        elif attempts >= self.settings["burn_in"]:
            state["strength_bad_checks"] += 1
        if state["strength_bad_checks"] >= self.settings["strength_patience"]:
            state["stop_reason"] = "development_playing_score_plateau"
        return {"action": "stop" if state["stop_reason"] else "continue", "new_best": improved}


def playing_probe(model, initial, specs, config, args, output, index, budget, *, seed, collector=None):
    """Parallel balanced pairs, with per-cell cutoff diagnostics and strict coverage."""
    if collector is None:
        with GameCollector(getattr(args, "game_workers", 1)) as workers:
            return playing_probe(model, initial, specs, config, args, output, index, budget,
                                 seed=seed, collector=workers)
    from chess_app.mcts_training.development_matches import play_pair
    directory = output / "development" / f"probe-{index:04d}"
    directory.mkdir(parents=True)
    probe_budget = SliceBudget(budget, args.probe_seconds)
    candidate_config = replace(config, simulations=args.probe_simulations, move_seconds=args.probe_move_seconds)
    reference_config = replace(candidate_config, ab_depth=0)
    candidate_bytes, initial_bytes = freeze_model(model), freeze_model(initial)
    cells, tasks, task_cells = [], [], []
    # Round-robin color pairs cover every condition/reference before repeats.
    for spec in specs:
        count = args.ordinary_probe_games if not spec.rules else args.probe_games
        for reference in ("parent", "heuristic"):
            cells.append({"challenge": spec.name, "reference": reference, "planned": count, "episodes": []})
    for pair in range(max(cell["planned"] for cell in cells) // 2):
        for cell_index, cell in enumerate(cells):
            if pair * 2 >= cell["planned"]:
                continue
            spec = specs[cell_index // 2]
            tasks.append(({"name": spec.name, "grammar": spec.text, "reference": cell["reference"],
                "candidate": candidate_bytes, "initial": initial_bytes, "device": args.device,
                "config": candidate_config, "seed": seed + (cell_index // 2) * 100 + pair * 2,
                "max_plies": getattr(args, "development_max_plies", args.max_plies),
                "game_seconds": args.probe_game_seconds}, probe_budget.deadline))
            task_cells.append(cell_index)
    function = partial(play_pair, serial_budget=probe_budget) if collector.workers == 1 else play_pair
    with (directory / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (directory / "games.pgn").open("x", encoding="utf-8") as pgn:
        for task_index, result in collector.run_tasks(function, tasks, budget=probe_budget, label="Development pairs"):
            if result is None:
                continue
            cell = cells[task_cells[task_index]]
            spec = specs[task_cells[task_index] // 2]
            episodes = result["episodes"]
            if any(row["agent_error"] for row in episodes):
                raise RuntimeError("Development candidate returned an invalid move")
            for row in episodes:
                row.update(reference=cell["reference"], grammar=spec.text, challenged_color=row["color"] == "white")
                row["winner"] = (None if row["outcome"] in {"draw", "truncated"} else
                                 row["challenged_color"] if row["outcome"] == "win" else not row["challenged_color"])
                stream.write(json.dumps(row, allow_nan=False) + "\n")
                pgn.write(pgn_text(row, event=f"Development {index}: {cell['reference']}"))
            stream.flush()
            pgn.flush()
            cell["episodes"].extend(episodes)
            print(f"Development {index}: {sum(len(c['episodes']) for c in cells)}/"
                  f"{sum(c['planned'] for c in cells)} games returned", flush=True)
            atomic_json(directory / "progress.json", {"planned": sum(c["planned"] for c in cells),
                "played": sum(len(c["episodes"]) for c in cells), "complete": False})
    ordinary, challenge = [], []
    for cell, spec in zip(cells, [spec for spec in specs for _ in range(2)]):
        rows = cell.pop("episodes")
        cutoffs = sum(row["outcome"] == "truncated" for row in rows)
        score = sum(1 if row["outcome"] == "win" else .5 if row["outcome"] == "draw" else 0 for row in rows) / cell["planned"]
        reasons = []
        if len(rows) != cell["planned"] or any(row["reason"] == "run_stop_requested" for row in rows):
            reasons.append("incomplete scheduled attempts")
        if cutoffs / cell["planned"] > args.max_probe_cutoff_fraction:
            reasons.append("excess unresolved cutoffs")
        cell.update(played=len(rows), cutoffs=cutoffs, score=score, adequate=not reasons,
            search_statistics=summarize_search(rows),
            inadequate_reasons=reasons, cutoff_reasons=dict(Counter(row["reason"] for row in rows
                if row["outcome"] == "truncated")))
        (challenge if spec.rules else ordinary).append(score)
    mean = lambda values: sum(values) / len(values) if values else None
    ordinary_score, challenge_score = mean(ordinary), mean(challenge)
    report = {"index": index, "seed": seed, "cells": cells, "planned": sum(c["planned"] for c in cells),
              "played": sum(c["played"] for c in cells), "ordinary_score": ordinary_score,
              "challenge_score": challenge_score, "score": mean([v for v in (ordinary_score, challenge_score) if v is not None]),
              "adequate": bool(cells) and all(cell["adequate"] for cell in cells),
              "candidate_search": asdict(candidate_config), "reference_search": asdict(reference_config),
              "game_workers": collector.workers,
              "stage_interrupted": budget.training_done,
              "scope": "adaptive development check; cutoffs count zero for conservative score; no Elo claim",
              "training_samples": 0}
    atomic_json(directory / "report.json", report)
    atomic_json(directory / "progress.json", {"planned": report["planned"], "played": report["played"], "complete": True})
    return report
