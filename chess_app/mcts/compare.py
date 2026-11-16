"""Paired games against a parent checkpoint and heuristic MCTS, with explicit cutoffs."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from chess_app.mcts.io import suite_fingerprint, write_json
from chess_app.mcts.network import (NeuralEvaluator, load_checkpoint, value_evaluator_name,
                                    value_neural_weight, with_value_blend)
from chess_app.mcts.search import MCTSAgent, SearchConfig
from chess_app.mcts.validation import evaluate_matches
from chess_app.rl.challenges import PRESETS, load_challenges
from chess_app.rl.mate_positions import load_suite


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--games", type=int, default=40, help="Total games per opponent, balanced by color.")
    parser.add_argument("--challenge", choices=sorted(PRESETS), action="append")
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--max-plies", type=int, default=400)
    parser.add_argument("--max-game-seconds", type=float, default=300)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7301501)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--value-neural-weight", type=float,
                        help="Override only the candidate's search blend in memory; never changes checkpoint files.")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise ValueError("comparison output already exists; choose a new file")
    if args.threads < 1 or args.games < 2 or args.games % 2:
        raise ValueError("positive threads and an even game count >=2 are required")
    if args.candidate.resolve() == args.parent.resolve():
        raise ValueError("candidate and parent must be different checkpoint files")
    challenges = load_challenges(args.challenge or ["standard"])
    if args.games < 2 * len(challenges):
        raise ValueError("need at least one paired-color game pair per challenge")
    config = SearchConfig(simulations=args.simulations)
    expected = suite_fingerprint(load_suite(args.suite))
    torch.set_num_threads(args.threads)
    models = {}
    for name, path in (("candidate", args.candidate), ("parent", args.parent)):
        model, checkpoint = load_checkpoint(path, device=args.device)
        if checkpoint.get("metadata", {}).get("suite_sha256") != expected:
            raise ValueError(f"{name} does not match the supplied original validation split")
        models[name] = model
    if args.value_neural_weight is not None:
        models["candidate"] = with_value_blend(models["candidate"], args.value_neural_weight)
    candidate = NeuralEvaluator(models["candidate"], device=args.device)
    parent = NeuralEvaluator(models["parent"], device=args.device)
    factory = lambda seed: MCTSAgent(config, candidate, seed=seed)
    opponents = {
        "parent": lambda seed: MCTSAgent(config, parent, seed=seed),
        "heuristic": lambda seed: MCTSAgent(config, seed=seed),
    }
    report = {"candidate": str(args.candidate), "parent": str(args.parent),
              "value_evaluators": {name: value_evaluator_name(model) for name, model in models.items()},
              "value_neural_weights": {name: value_neural_weight(model) for name, model in models.items()},
              "candidate_blend_override": args.value_neural_weight,
              "simulations": args.simulations, "max_game_seconds": args.max_game_seconds,
              "seed": args.seed, "matches": {}, "playing_strength_validated": False,
              "scope": "Paired development comparisons; no automatic promotion or Elo claim."}
    for name, opponent in opponents.items():
        print(f"Comparing candidate ({value_evaluator_name(models['candidate'])}, "
              f"neural weight={value_neural_weight(models['candidate'])}) against {name}", flush=True)
        matches = evaluate_matches(factory, challenges, games=args.games, max_plies=args.max_plies,
                                   max_seconds=args.max_game_seconds, opening_plies=args.opening_plies,
                                   seed=args.seed, opponent=name, opponent_factory=opponent)
        report["matches"][name] = matches
        print(f"{name}: {matches['summary']}", flush=True)
    write_json(args.output, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
