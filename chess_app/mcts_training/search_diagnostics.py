"""Measure completed search work without changing weights or adding replay."""
from dataclasses import asdict, replace

from chess_app.core import ChessGame
from chess_app.mcts_training.network import NeuralEvaluator
from chess_app.mcts_training.search import MCTSAgent


def benchmark_search(model, initial, config, *, device, budget=None):
    training = model.training, initial.training
    try:
        return _benchmark(model, initial, config, device=device, budget=budget)
    finally:
        model.train(training[0])
        initial.train(training[1])


def _benchmark(model, initial, config, *, device, budget=None):
    rows = []
    positions = {"initial": (), "developed": ("e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6")}
    for name, opening in positions.items():
        for mode, search in (("fixed_simulations", replace(config, simulations=64, move_seconds=0)),
                             ("fixed_time", replace(config, simulations=4096, move_seconds=.5))):
            for role, network in (("heuristic", None), ("initial", initial), ("candidate", model)):
                if budget is not None and budget.training_done:
                    return {"complete": False, "rows": rows}
                game = ChessGame("CHALLENGE()", True)
                for move in opening:
                    game.submit_move(move)
                # The heuristic control always uses pure MCTS, as in playing probes.
                actual = replace(search, ab_depth=0) if network is None else search
                evaluator = NeuralEvaluator(network, device=device) if network is not None else None
                result = MCTSAgent(actual, evaluator, seed=9127, novelty=None, novelty_weight=0.).search(game)
                rows.append({"position": name, "mode": mode, "role": role,
                    "config": asdict(actual), "move": result.move, "simulations": result.simulations,
                    "seconds": result.seconds, "simulations_per_second": result.simulations / max(result.seconds, 1e-9),
                    "diagnostics": result.diagnostics})
    return {"complete": True, "rows": rows,
            "scope": "throughput on two standard positions; no outcomes, optimization or strength claim"}
