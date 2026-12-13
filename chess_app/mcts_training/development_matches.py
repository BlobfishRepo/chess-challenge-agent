"""Frozen, color-paired evaluation tasks for the persistent pipe workers."""
from dataclasses import replace
from time import perf_counter


def play_pair(task, deadline, serial_budget=None):
    from chess_app.mcts_training import parallel_games
    from chess_app.mcts_training.network import NeuralEvaluator
    from chess_app.mcts_training.parallel_games import restore_model
    from chess_app.mcts_training.search import MCTSAgent
    from chess_app.mcts_training.validation import evaluate_matches
    from chess_app.rl.challenges import ChallengeSpec

    def stopped():
        stop = parallel_games._worker_stop
        return ((stop is not None and stop.is_set()) or perf_counter() >= deadline
                or (serial_budget is not None and serial_budget.training_done))

    if stopped():
        return None
    candidate = NeuralEvaluator(restore_model(task["candidate"], task["device"]), device=task["device"])
    parent = (NeuralEvaluator(restore_model(task["initial"], task["device"]), device=task["device"])
              if task["reference"] == "parent" else None)
    reference_config = task["config"] if task.get("parent_same_search") and parent is not None else replace(task["config"], ab_depth=0)
    return evaluate_matches(
        lambda seed: MCTSAgent(task["config"], candidate, seed=seed),
        (ChallengeSpec(task["name"], task["grammar"]),),
        opponent_factory=lambda seed: MCTSAgent(reference_config, parent, seed=seed),
        opponent=task["reference"], games=2, seed=task["seed"],
        max_plies=task["max_plies"], max_seconds=task["game_seconds"],
        stop_requested=stopped, verbose=False)
