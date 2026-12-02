"""Calibrate search values on fresh current-policy games, never replay labels."""
from copy import copy

from chess_app.mcts_training.extensive_monitor import collect_value_cohort
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.full_game_value import check_values
from chess_app.mcts_training.learning_protocol import trajectory_digest


def calibrate_values(model, specs, args, output, budget, collector, state, config):
    index = state.get("calibration_index", 0)
    settings = copy(args)
    settings.value_validation_games = args.calibration_games
    settings.value_validation_attempts = args.calibration_attempts
    settings.value_validation_seconds = args.calibration_seconds
    settings.value_validation_seed = (args.calibration_seed + index * len(specs)
                                     * args.calibration_games * args.calibration_attempts)
    directory = f"value-calibration/check-{index:04d}"
    previous_weight = model.value_neural_weight
    cohort = collect_value_cohort(model, specs, config, settings, output, budget, collector,
        directory_name=directory, excluded=set(state.get("training_trajectory_hashes", [])),
        purpose="on_policy_calibration_never_optimized")
    report = check_values(model, cohort, [spec.name for spec in specs], device=args.device,
        train_games=state["value_train_games"], min_dev_games=len(specs)*args.calibration_minimum_games,
        min_condition_games=args.calibration_minimum_games,
        apply_gate=not budget.training_done)
    if budget.training_done:
        model.value_neural_weight = previous_weight
        report["gate"].update(applied=False, stage_interrupted=True, weight=previous_weight)
    state["calibration_index"] = index + 1
    state["last_calibration_attempt"] = state["attempts"]
    heldout = set(state.get("heldout_trajectory_hashes", []))
    heldout.update(trajectory_digest(game) for game in cohort)
    state["heldout_trajectory_hashes"] = sorted(heldout)
    report.update(index=index, attempts=state["attempts"], source="fresh on-policy training-condition games",
        planned_games_per_condition=args.calibration_games, minimum_games_per_condition=args.calibration_minimum_games,
        seed=settings.value_validation_seed, optimization_samples=0,
        aggregation="equal games within each condition, then equal conditions; fresh current-policy outcomes",
        scope="equal condition/game means; fresh current-policy outcomes, not frozen unseen-rule outcomes; adaptive calibration")
    atomic_json(output / directory / "gate.json", report)
    return report
