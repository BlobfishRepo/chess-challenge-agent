"""Completed-game value replay and a development-only search-blend gate.

The fixed reference-policy cohort is held out by game, not by board: standard
opening positions necessarily overlap. Its outcomes depend on that reference
policy, so prediction fit is a development diagnostic, not a strength estimate.
"""
from collections import Counter, defaultdict
import json
from time import perf_counter

from chess_app.core import ChessGame
from chess_app.mcts_training.full_game import pgn_text, schedule
from chess_app.mcts_training.io import write_json


def spaced_samples(samples, limit=32):
    if len(samples) <= limit:
        return list(samples)
    return [samples[i * (len(samples) - 1) // (limit - 1)] for i in range(limit)]


def trajectory_key(record):
    return record["challenge"], record["challenged_color"], tuple(record["moves"])


def retain_value_game(pools, name, samples, record, capacity=128, *, sampling="uniform"):
    if record["outcome"] != "completed" or not samples:
        return False
    if any(s.value not in (-1., 0., 1.) or s.target_kind != "terminal_outcome" for s in samples):
        raise ValueError("Completed value games require real terminal outcomes")
    if sampling not in ("uniform", "uniform_and_tail"):
        raise ValueError("Unknown value replay sampling")
    selected = spaced_samples(samples)
    if sampling == "uniform_and_tail":
        # An explicit 50/50 mixture: uniformly spaced game positions and the
        # final 32 plies. Repeated positions implement the mixture weights.
        selected += spaced_samples(samples[-32:])
    pools.setdefault(name, []).append(selected)
    # Bounded per condition; uniform condition/game/position sampling.
    pools[name] = pools[name][-capacity:]
    return True


def collect_validation(model, specs, config, args, output, budget, forbidden_groups):
    from chess_app.mcts_training.five_challenge import inference_evaluator
    from chess_app.mcts_training.search import MCTSAgent
    from chess_app.mcts_training.train import collect_game

    cohort = []
    seen = set()
    path = output / "value-validation"
    path.mkdir()
    deadline = perf_counter() + args.value_validation_seconds
    # This evaluator/model remains frozen throughout cohort collection.
    evaluator = inference_evaluator(model, args.device)
    with (path / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (path / "games.pgn").open("x", encoding="utf-8") as pgn:
        for index in range(len(specs) * args.value_validation_games):
            if budget.training_done or perf_counter() >= deadline:
                break
            spec, color = schedule(index, specs)
            seed = args.value_validation_seed + index
            stop = lambda: budget.training_done or perf_counter() >= deadline
            samples, record = collect_game(ChessGame(spec.challenge, color),
                MCTSAgent(config, evaluator, seed=seed), max_plies=args.max_plies,
                seed=seed, max_seconds=min(budget.remaining(args.value_validation_game_seconds),
                                          max(.001, deadline - perf_counter())),
                knowledge=True, progress=True, keep_cutoff_policy=False,
                stop_requested=stop, forbidden_groups=forbidden_groups)
            record.update(challenge=spec.name, grammar=spec.text, split="value_development",
                          reference="initial frozen policy; heuristic search; root exploration in first 20 plies")
            key = trajectory_key(record)
            record["value_development_eligible"] = record["outcome"] == "completed" and bool(samples) and key not in seen
            if record["value_development_eligible"]:
                seen.add(key)
            stream.write(json.dumps(record, allow_nan=False) + "\n")
            stream.flush()
            pgn.write(pgn_text(record, event="Held-out value development"))
            pgn.flush()
            if record["value_development_eligible"]:
                cohort.append({"challenge": spec.name, "color": color, "seed": seed,
                               "moves": record["moves"], "challenged_color": color,
                               "return": record["reward_diagnostics"]["terminal_return"],
                               "samples": spaced_samples(samples)})
            print(f"Value development {index+1}/{len(specs)*args.value_validation_games}: "
                  f"{spec.name}, {record['outcome']}, {len(record['moves'])} plies", flush=True)
    write_json(path / "cohort.json", {"planned_games": len(specs) * args.value_validation_games,
        "completed_labeled_games": len(cohort), "seed": args.value_validation_seed,
        "scope": __doc__, "optimization_samples": 0,
        "games": [{k: v for k, v in game.items() if k != "samples"} for game in cohort]})
    return cohort


def gate_decision(report, conditions, *, train_games, previous_weight, cap=.25,
                  step=.05, min_train_games=24, min_dev_games=12, tolerance=.05,
                  min_condition_games=0):
    reasons = []
    if train_games < min_train_games:
        reasons.append("insufficient completed training games")
    if report["games"] < min_dev_games:
        reasons.append("insufficient completed development games")
    if report["decisive_games"] < 4:
        reasons.append("fewer than four decisive development games")
    for name in conditions:
        rows = report["by_challenge"].get(name)
        if min_condition_games and (not rows or rows["games"] < min_condition_games):
            reasons.append(f"insufficient completed development games for {name}")
        if not rows or min(rows["colors"].values(), default=0) < 1 or len(rows["colors"]) != 2:
            reasons.append(f"missing completed development color coverage: {name}")
        elif rows["neural_mse"] > rows["heuristic_mse"] + tolerance:
            reasons.append(f"value regression on {name}")
    if report["neural_mse"] is None or not (
            report["neural_mse"] + .01 < min(report["heuristic_mse"], report["zero_mse"])):
        reasons.append("neural error must beat heuristic and zero baselines by 0.01")
    if report["proposed_blend_mse"] is None or report["proposed_blend_mse"] > report["heuristic_mse"]:
        reasons.append("proposed blend does not improve development error")
    return {"passed": not reasons, "reasons": reasons,
            "weight": min(cap, previous_weight + step) if not reasons else 0.}


def check_values(model, cohort, conditions, *, device, train_games, cap=.25,
                 min_train_games=24, min_dev_games=12, apply_gate=True, min_condition_games=0):
    import torch
    from chess_app.mcts_training.train import sample_predictions

    previous = model.value_neural_weight
    proposed = min(cap, previous + .05)
    groups = defaultdict(list)
    bins = defaultdict(list)
    predictions_all, targets_all = [], []
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            for game in cohort:
                samples = game["samples"]
                # sample_predictions trains/evaluates the raw neural head, not
                # the search blend. All labels are from the side to move.
                _, values, _, _ = sample_predictions(model, samples, device)
                values = values.cpu().tolist()
                targets = [s.value for s in samples]
                predictions_all.extend(values)
                targets_all.extend(targets)
                heuristic = [s.base_value for s in samples]
                blend = [(1-proposed)*h + proposed*v for h, v in zip(heuristic, values)]
                mean = lambda xs: sum(xs) / len(xs)
                mse = lambda predictions: mean([(v-z)**2 for v, z in zip(predictions, targets)])
                groups[game["challenge"]].append({"neural_mse": mse(values), "heuristic_mse": mse(heuristic),
                    "zero_mse": mse([0.] * len(values)), "proposed_blend_mse": mse(blend),
                    "neural_mae": mean([abs(v-z) for v, z in zip(values, targets)]),
                    "color": game["color"]})
                for prediction, target in zip(values, targets):
                    bins[min(9, max(0, int((prediction + 1) * 5)))].append((prediction, target))
    finally:
        model.train(was_training)
    keys = ("neural_mse", "heuristic_mse", "zero_mse", "proposed_blend_mse", "neural_mae")
    by_challenge = {name: {**{key: sum(r[key] for r in rows)/len(rows) for key in keys},
        "games": len(rows), "colors": dict(Counter("white" if r["color"] else "black" for r in rows))}
        for name, rows in groups.items()}
    report = {key: sum(r[key] for r in by_challenge.values())/len(by_challenge) if by_challenge else None for key in keys}
    report.update(games=len(cohort), decisive_games=sum(g["return"] != 0 for g in cohort),
        by_challenge=by_challenge, previous_weight=previous, proposed_weight=proposed,
        aggregation="equal games within each condition, then equal conditions; fixed reference-policy development outcomes",
        calibration=[{"bin": key, "count": len(rows), "prediction": sum(v for v, _ in rows)/len(rows),
                      "outcome": sum(z for _, z in rows)/len(rows)} for key, rows in sorted(bins.items())])
    if predictions_all:
        mean = sum(predictions_all) / len(predictions_all)
        report["prediction_statistics"] = {"positions": len(predictions_all), "mean": mean,
            "std": (sum((v-mean)**2 for v in predictions_all)/len(predictions_all))**.5,
            "mean_abs": sum(abs(v) for v in predictions_all)/len(predictions_all),
            "near_zero_fraction": sum(abs(v) < .05 for v in predictions_all)/len(predictions_all),
            "target_counts": {str(z): targets_all.count(z) for z in (-1., 0., 1.)}}
    else:
        report["prediction_statistics"] = None
    report["value_parameterization"] = getattr(model, "value_parameterization", "direct")
    report["gate"] = gate_decision(report, conditions, train_games=train_games,
        previous_weight=previous, cap=cap, min_train_games=min_train_games, min_dev_games=min_dev_games,
        min_condition_games=min_condition_games)
    report["gate"]["applied"] = apply_gate
    if apply_gate:
        model.value_neural_weight = report["gate"]["weight"]
    return report
