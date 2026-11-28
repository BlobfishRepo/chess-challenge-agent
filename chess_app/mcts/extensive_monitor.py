"""Development-only loss and playing checks; no test data or replay writes."""
from dataclasses import asdict, replace
import json
import math
from time import perf_counter

import torch

from chess_app.mcts.extensive_state import atomic_json
from chess_app.mcts.full_game import pgn_text
from chess_app.mcts.full_game_value import spaced_samples, trajectory_key
from chess_app.mcts.parallel_games import GameRequest
from chess_app.mcts.network import NeuralEvaluator
from chess_app.mcts.search import MCTSAgent
from chess_app.mcts.train import sample_predictions
from chess_app.mcts.validation import evaluate_matches


def collect_value_cohort(model, specs, config, args, output, budget, collector):
    """Parallel frozen-reference games, independent of training and its replay."""
    directory = output / "value-validation"
    directory.mkdir()
    parent_budget = budget
    end = perf_counter() + min(args.value_validation_seconds, budget.remaining(args.value_validation_seconds))

    class CohortBudget:
        deadline = end

        @property
        def training_done(self):
            return parent_budget.training_done or perf_counter() >= end

        def remaining(self, limit):
            return min(parent_budget.remaining(limit), max(0., end - perf_counter()))

    # Ordinary chess starts early; color pairs and every condition are reserved
    # before dispatch. The same reference policy/config/seeds serve both arms.
    jobs = []
    for repeat in range(args.value_validation_games // 2):
        for spec in sorted(specs, key=lambda item: bool(item.rules)):
            for color in (True, False):
                jobs.append(GameRequest(spec.name, spec.text, color, args.value_validation_seed + len(jobs)))
    cohort, seen = [], set()
    with (directory / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (directory / "games.pgn").open("x", encoding="utf-8") as pgn:
        for job, samples, record in collector.collect(model, config, jobs, device=args.device,
                max_plies=args.max_plies, game_seconds=args.value_validation_game_seconds,
                budget=CohortBudget(), forbidden_groups=set()):
            record.update(challenge=job.name, grammar=job.grammar, split="value_development")
            key = trajectory_key(record)
            eligible = record["outcome"] == "completed" and bool(samples) and key not in seen
            record["value_development_eligible"] = eligible
            if eligible:
                seen.add(key)
                cohort.append({"challenge": job.name, "color": job.color, "challenged_color": job.color,
                    "seed": job.seed, "moves": record["moves"], "return": record["reward_diagnostics"]["terminal_return"],
                    "samples": spaced_samples(samples)})
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            pgn.write(pgn_text(record, event="Frozen reference development; never optimized"))
            pgn.flush()
            print(f"Value development: {job.name}, {record['outcome']}, {len(record['moves'])} plies", flush=True)
    atomic_json(directory / "cohort.json", {"planned_games": len(jobs), "completed_labeled_games": len(cohort),
        "games": [{key: value for key, value in game.items() if key != "samples"} for game in cohort], "optimization_samples": 0})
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
            "aggregation": "equal positions per game, games per condition, then conditions; fixed reference targets"}


class StopMonitor:
    def __init__(self, *, burn_in=1000, loss_patience=3, strength_patience=5,
                 loss_tolerance=.2, score_delta=.05, state=None):
        self.settings = dict(burn_in=burn_in, loss_patience=loss_patience,
            strength_patience=strength_patience, loss_tolerance=loss_tolerance, score_delta=score_delta)
        self.state = state if state is not None else {
            "best_loss": None, "loss_bad_checks": 0, "lr_reduced": False,
            "best_score": None, "best_ordinary_score": None, "strength_bad_checks": 0,
            "adequate_loss_checks": 0, "adequate_strength_checks": 0, "stop_reason": None}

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
        if not report["adequate"]:
            return {"action": "insufficient_playing_coverage", "new_best": False}
        state = self.state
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


def playing_probe(model, initial, specs, config, args, output, index, budget, *, seed):
    """Balanced fixed-reference matches; only validation challenges and standard."""
    directory = output / "development" / f"probe-{index:04d}"
    directory.mkdir(parents=True)
    end = perf_counter() + min(args.probe_seconds, budget.remaining(args.probe_seconds))
    stopped = lambda: budget.training_done or perf_counter() >= end
    # Both players have the same wall-time ceiling and simulation safety cap.
    candidate_config = replace(config, simulations=args.probe_simulations, move_seconds=args.probe_move_seconds)
    reference_config = replace(candidate_config, ab_depth=0)
    candidate = NeuralEvaluator(model, device=args.device)
    parent = NeuralEvaluator(initial, device=args.device)
    cells, planned, played = [], 0, 0
    ordinary, challenge = [], []
    rows = []
    with (directory / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (directory / "games.pgn").open("x", encoding="utf-8") as pgn:
        for condition, spec in enumerate(specs):
            count = args.ordinary_probe_games if not spec.rules else args.probe_games
            for reference in ("parent", "heuristic"):
                planned += count
                if stopped():
                    cells.append({"challenge": spec.name, "reference": reference, "planned": count,
                                  "played": 0, "cutoffs": 0, "score": None, "adequate": False})
                    continue
                result = evaluate_matches(
                    lambda game_seed: MCTSAgent(candidate_config, candidate, seed=game_seed), (spec,),
                    opponent_factory=lambda game_seed, ref=reference: MCTSAgent(reference_config,
                        parent if ref == "parent" else None, seed=game_seed),
                    opponent=reference, games=count, seed=seed + condition * 100,
                    max_plies=args.max_plies, max_seconds=args.probe_game_seconds,
                    stop_requested=stopped, verbose=True)
                episodes = result["episodes"]
                if any(row["agent_error"] for row in episodes):
                    raise RuntimeError("Development candidate returned an invalid move")
                cutoffs = sum(row["outcome"] == "truncated" for row in episodes)
                score = sum(1 if row["outcome"] == "win" else .5 if row["outcome"] == "draw" else 0 for row in episodes) / count
                adequate = result["evaluation_complete"] and cutoffs / count <= args.max_probe_cutoff_fraction
                cells.append({"challenge": spec.name, "reference": reference, "planned": count,
                              "played": len(episodes), "cutoffs": cutoffs, "score": score, "adequate": adequate})
                (challenge if spec.rules else ordinary).append(score)
                played += len(episodes)
                for row in episodes:
                    row.update(reference=reference, grammar=spec.text, challenged_color=row["color"] == "white")
                    row["winner"] = (None if row["outcome"] in {"draw", "truncated"} else
                                     row["challenged_color"] if row["outcome"] == "win" else not row["challenged_color"])
                    stream.write(json.dumps(row, allow_nan=False) + "\n")
                    pgn.write(pgn_text(row, event=f"Development {index}: {reference}"))
                    rows.append(row)
                stream.flush()
                pgn.flush()
    mean = lambda values: sum(values) / len(values) if values else None
    ordinary_score, challenge_score = mean(ordinary), mean(challenge)
    report = {"index": index, "seed": seed, "cells": cells, "planned": planned, "played": played,
              "ordinary_score": ordinary_score, "challenge_score": challenge_score,
              "score": mean([value for value in (ordinary_score, challenge_score) if value is not None]),
              "adequate": bool(cells) and all(cell["adequate"] for cell in cells),
              "candidate_search": asdict(candidate_config), "reference_search": asdict(reference_config),
              "scope": "adaptive development check; cutoffs count zero for conservative score; no Elo claim",
              "training_samples": 0}
    atomic_json(directory / "report.json", report)
    return report
