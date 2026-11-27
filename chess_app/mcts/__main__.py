"""Separate MCTS entry point: benchmark, train, evaluate, and gate validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import math
from pathlib import Path

import chess

from chess_app.core import ChessGame
from chess_app.mcts.search import MCTSAgent, SearchConfig, config_from_args


def add_search(parser):
    parser.add_argument("--simulations", type=int, default=64)
    parser.add_argument("--search-depth", type=int, default=64)
    parser.add_argument("--rollout-policy", choices=("policy", "heuristic", "challenge"), action="append",
                        help="Optional root continuation policies; repeat for a multi-policy mean.")
    parser.add_argument("--rollout-depth", type=int, default=6, help="Extra plies after each candidate root move.")
    parser.add_argument("--rollout-candidates", type=int, default=3)
    parser.add_argument("--rollout-weight", type=float, default=1.)
    parser.add_argument("--rm-progress-weight", type=float, default=0.,
                        help="Bounded root-rollout progress advice; exact game rewards remain unchanged.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--max-game-seconds", type=float, default=60.0,
                        help="Wall-time cutoff per training/evaluation game, checked between searches.")


def add_challenges(parser):
    from chess_app.rl.challenges import PRESETS

    parser.add_argument("--challenge", choices=sorted(PRESETS), action="append")
    parser.add_argument("--rules-file", type=Path, action="append")
    parser.add_argument("--fen", help="Optional starting position for full-game training/evaluation.")


def add_training(parser):
    parser.add_argument("--novelty-weight", type=float, default=0.,
                        help="Training-only real-visit novelty in [0,.25], decayed linearly to zero.")
    parser.add_argument("--policy-validation", type=Path,
                        help="Fixed teacher NPZ validation split; exclude its board groups from new optimization.")
    parser.add_argument("--checkpoint-eval-every", type=int, default=0,
                        help="Benchmark the initial checkpoint, each Nth iteration, and final iteration; 0 disables.")
    parser.add_argument("--checkpoint-eval-games", type=int, default=40, help="Standard games per frozen opponent.")
    parser.add_argument("--checkpoint-challenge-games", type=int, default=22,
                        help="Total challenge games per opponent; 0 skips challenge benchmarks.")
    parser.add_argument("--checkpoint-eval-seed", type=int, default=8301601)
    parser.add_argument("--checkpoint-eval-seconds", type=float, default=300)
    parser.add_argument("--training-plots", action="store_true",
                        help="Export dashboard, CSV and publication figures after each iteration; requires plotting extras.")
    parser.add_argument("--require-heuristic-values", action="store_true",
                        help="Refuse a checkpoint with learned/blended position values; the neural policy still trains.")
    parser.add_argument("--learn-value", action="store_true",
                        help="Convert a v4 policy checkpoint to a full neural value evaluator; requires outcome warm-up on first conversion.")
    parser.add_argument("--value-replay", type=Path,
                        help="Existing training experience.jsonl; completed games calibrate the value head without changing the policy.")
    parser.add_argument("--value-warmup-epochs", type=int, default=5)
    parser.add_argument("--value-neural-weight", type=float,
                        help="Search blend in [0,1]: 0=heuristic values, 1=neural values. "
                             "The value head always learns its full prediction; omitted preserves the checkpoint.")
    parser.add_argument("--knowledge-residual", action="store_true", help="Start with fixed heuristic scores and zero learned corrections.")
    parser.add_argument("--teacher-replay", type=Path, help="Retain training-only teacher corpus during self-play; inherited on resume.")
    parser.add_argument("--inference-device", default=None,
                        help="Device for self-play and diagnostics; defaults to --device. "
                             "Use cpu with --device cuda when small sequential searches are faster on CPU.")
    parser.add_argument("--output", type=Path, required=True, help="NEW directory; existing outputs are refused.")
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--games-per-iteration", type=int, default=32)
    parser.add_argument("--bootstrap-iterations", type=int, default=1,
                        help="Initial heuristic-MCTS teacher iterations, then neural-MCTS self-play.")
    parser.add_argument("--curriculum", choices=("mixed", "mates", "games", "short"), default="mixed")
    parser.add_argument("--max-plies", type=int, default=160)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--replay-size", type=int, default=10000)
    parser.add_argument("--mate-positions", type=int, default=100)
    parser.add_argument("--dataset-seed", type=int, default=2026)
    parser.add_argument("--suite", type=Path, help="Existing verified mate-position split to reuse.")
    parser.add_argument("--resume", type=Path, help="Restore MCTS weights/optimizer into a NEW run.")


def add_evaluation(parser, *, pipeline=False):
    if not pipeline:
        parser.add_argument("--output", type=Path, required=True, help="NEW report file.")
        parser.add_argument("--agent", choices=("heuristic", "neural", "policy", "ppo", "random", "material"), default="heuristic")
        parser.add_argument("--model", type=Path)
        parser.add_argument("--suite", type=Path, help="Use a training run's saved positions.json for disjoint diagnostics.")
        parser.add_argument("--max-plies", type=int, default=200)
    parser.add_argument("--games", type=int, default=40, help="Games PER opponent, even; gate requires >=40.")
    parser.add_argument("--eval-seed", type=int, default=100000)
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--opponent", choices=("random", "material"), default="material")


def make_factory(args):
    from chess_app.rl.opponents import make_opponent

    config = config_from_args(args)
    if args.agent in {"neural", "policy"}:
        if args.model is None:
            raise ValueError("--model is required for neural/policy agents")
        import torch
        from chess_app.mcts.network import NeuralEvaluator, load_checkpoint, value_evaluator_name

        torch.set_num_threads(args.threads)
        model, document = load_checkpoint(args.model, device=args.device)
        evaluator = NeuralEvaluator(model, device=args.device)
        evaluator.suite_sha256 = document.get("metadata", {}).get("suite_sha256")
        evaluator.value_evaluator = value_evaluator_name(model)
        return lambda seed: evaluator if args.agent == "policy" else MCTSAgent(config, evaluator, seed=seed)
    if args.agent == "ppo":
        if args.model is None:
            raise ValueError("--model is required for PPO comparison")
        from chess_app.agents.ppo_agent import PPOAgent

        agent = PPOAgent.load(args.model, device=args.device)
        return lambda seed: agent
    if args.model is not None:
        raise ValueError("--model applies only to neural, policy, or PPO agents")
    if args.agent in {"random", "material"}:
        return lambda seed: make_opponent(args.agent, seed)
    return lambda seed: MCTSAgent(config, seed=seed)


def benchmark(args) -> dict:
    from chess_app.rl.challenges import PRESETS

    config = config_from_args(args)
    cases = [("standard", ChessGame()), ("no_queen", ChessGame(PRESETS["no_queen"], chess.WHITE)),
             ("temporal", ChessGame(PRESETS["capture_within_20"], chess.WHITE))]
    rows = []
    for name, game in cases:
        result = MCTSAgent(config, seed=args.seed).search(game)
        rows.append({"challenge": name, "move": result.move, "seconds": result.seconds,
                     "simulations": result.simulations, "simulations_per_second": result.simulations / result.seconds})
        print(f"{name}: {result.seconds:.3f}s/move; {result.simulations / result.seconds:.1f} simulations/s", flush=True)
    return {"configuration": asdict(config), "evaluator": "heuristic", "cases": rows,
            "includes_root_terminal_scan": True,
            "scope": "three opening states; full-game and neural throughput may differ"}


def validate(args, factory) -> dict:
    from chess_app.mcts.validation import evaluate_mates, evaluate_matches, strength_gate
    from chess_app.rl.challenges import load_challenges
    from chess_app.rl.mate_positions import generate_suite, load_suite

    if args.model is not None and args.suite is None:
        raise ValueError("checkpoint validation requires --suite from its training run, preserving the held-out split")
    suite = load_suite(args.suite) if args.suite else generate_suite(100, 2026)
    if args.agent in {"neural", "policy"}:
        from chess_app.mcts.io import suite_fingerprint

        candidate = factory(args.eval_seed)
        evaluator = candidate.evaluator if args.agent == "neural" else candidate
        if evaluator.suite_sha256 != suite_fingerprint(suite):
            raise ValueError("validation suite does not match the checkpoint's original split")
    tactics = evaluate_mates(factory(args.eval_seed), suite.test)
    policy_only = (evaluate_mates(factory(args.eval_seed).evaluator, suite.test)
                   if args.agent == "neural" else None)
    matches = {}
    for opponent in ("random", "material"):
        matches[opponent] = evaluate_matches(factory, load_challenges(["standard"]), opponent=opponent,
                                             games=args.games, max_plies=args.max_plies, seed=args.eval_seed,
                                             opening_plies=args.opening_plies, max_seconds=args.max_game_seconds)
    challenge_matches = None
    if args.challenge or args.rules_file or getattr(args, "registry_schedule", None):
        challenges = selected_challenges(args, "validation")
        challenge_matches = evaluate_matches(factory, challenges, opponent=args.opponent,
                                             games=max(args.games, 2 * len(challenges)), max_plies=args.max_plies,
                                             seed=args.eval_seed + 10000, fen=args.fen, opening_plies=0,
                                             max_seconds=args.max_game_seconds)
    gate = strength_gate(tactics, matches)
    if challenge_matches and (challenge_matches["summary"]["agent_errors"] or
                              challenge_matches["summary"]["challenge_failures"]):
        gate["passed"] = gate["ready_to_scale"] = False
        gate["reasons"].append("Challenge evaluation contains failures; inspect those games before scaling.")
    return {"agent": args.agent, "model": str(args.model) if args.model else None,
            "value_evaluator": (evaluator.value_evaluator if args.agent in {"neural", "policy"}
                                else "heuristic" if args.agent == "heuristic" else None),
            "policy_only_scope": ("heuristic foundation plus learned correction, without search"
                                  if args.agent == "neural" and getattr(factory(args.eval_seed).evaluator.model, "move_head", None) is not None
                                  else "network without search" if policy_only else None),
            "search": {"simulations": args.simulations, "max_depth": args.search_depth},
            "max_game_seconds": args.max_game_seconds,
            "evaluation_seed": args.eval_seed, "tactics": tactics, "matches": matches,
            "policy_only_tactics": policy_only,
            "challenge_matches": challenge_matches, "gate": gate,
            "comparison": "Heuristic and neural MCTS use the same simulation budget; compare wall time too.",
            "scope": "development validation against weak baselines; no Elo/engine-strength claim"}


def selected_challenges(args, split):
    from chess_app.rl.challenges import load_challenges
    if getattr(args, "registry_schedule", None):
        from chess_app.mcts.datasets import split_specs
        return split_specs(args.registry_schedule, split)
    return load_challenges(args.challenge or ([] if args.rules_file else ["standard"]), args.rules_file)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    bench = commands.add_parser("benchmark")
    add_search(bench)
    bench.add_argument("--output", type=Path, required=True)
    audit = commands.add_parser("data-status")
    audit.add_argument("--output", type=Path)
    train = commands.add_parser("train")
    add_search(train)
    add_challenges(train)
    add_training(train)
    pipeline = commands.add_parser("pipeline")
    add_search(pipeline)
    add_challenges(pipeline)
    add_training(pipeline)
    add_evaluation(pipeline, pipeline=True)
    for name in ("evaluate", "validate"):
        command = commands.add_parser(name)
        add_search(command)
        add_challenges(command)
        add_evaluation(command)
    for command in (train, pipeline, *[commands.choices[name] for name in ("evaluate", "validate")]):
        command.add_argument("--dataset", action="append", help="Registered release name or ID; repeat to combine")
        command.add_argument("--registry", type=Path, default=Path("data/registry"))
    commands.choices["evaluate"].add_argument("--split", choices=("train", "validation", "test"), default="test")
    args = parser.parse_args(argv)
    from chess_app.mcts.io import write_json

    try:
        if args.command == "data-status":
            from chess_app.mcts.validation import data_status

            report = data_status(Path(__file__).resolve().parents[2])
            if args.output:
                write_json(args.output, report)
            print(json.dumps(report, indent=2))
            return 0
        config_from_args(args)
        if getattr(args, "dataset", None):
            from chess_app.mcts.datasets import load_datasets
            if args.challenge or args.rules_file or args.fen:
                raise ValueError("--dataset cannot be combined with presets, rules files or custom starting positions")
            if args.command in {"train", "pipeline"} and (
                args.curriculum != "games" or args.teacher_replay or args.value_replay
            ):
                raise ValueError("Registered training requires --curriculum games and excludes unscoped external replay")
            args.registry_schedule = load_datasets(args.dataset, args.registry)
        if args.threads < 1:
            raise ValueError("threads must be positive")
        if not math.isfinite(args.max_game_seconds) or args.max_game_seconds <= 0:
            raise ValueError("max-game-seconds must be finite and positive")
        if getattr(args, "fen", None) and not chess.Board(args.fen).is_valid():
            raise ValueError("fen must describe a valid standard-chess position")
        if args.command in {"train", "pipeline"}:
            if not math.isfinite(args.novelty_weight) or not 0 <= args.novelty_weight <= .25:
                raise ValueError("novelty-weight must be finite and in [0,.25]")
            if args.checkpoint_eval_every < 0:
                raise ValueError("checkpoint-eval-every cannot be negative")
            if (args.checkpoint_eval_games < 2 or args.checkpoint_eval_games % 2
                    or args.checkpoint_challenge_games < 0 or args.checkpoint_challenge_games % 2):
                raise ValueError("checkpoint evaluation needs even game counts (standard >=2; challenges >=0)")
            if not math.isfinite(args.checkpoint_eval_seconds) or args.checkpoint_eval_seconds <= 0:
                raise ValueError("checkpoint-eval-seconds must be finite and positive")
            for key in ("iterations", "games_per_iteration", "epochs", "batch_size", "replay_size", "max_plies"):
                if getattr(args, key) < 1:
                    raise ValueError(f"{key.replace('_', '-')} must be positive")
            if args.bootstrap_iterations < 0 or not 0 < args.learning_rate < 1:
                raise ValueError("bootstrap-iterations must be nonnegative; learning-rate must be in (0, 1)")
            if args.value_warmup_epochs < 0:
                raise ValueError("value-warmup-epochs cannot be negative")
            if args.value_replay is not None and not args.learn_value:
                raise ValueError("--value-replay requires --learn-value")
        if args.command in {"evaluate", "validate", "pipeline"}:
            if args.games < 2 or args.games % 2 or args.max_plies < 1:
                raise ValueError("games must be even and >=2; max-plies must be positive")
            if args.opening_plies < 0:
                raise ValueError("opening-plies must be nonnegative")
        if args.command == "benchmark":
            if args.output.exists():
                raise ValueError("report already exists")
            write_json(args.output, benchmark(args))
            return 0
        if args.command in {"train", "pipeline"}:
            from chess_app.mcts.train import run_training
            challenges = selected_challenges(args, "train")
            if args.command == "train":
                summary = run_training(args, challenges)
                print(json.dumps({"output": str(args.output), "optimizer_updates": summary["optimizer_updates"],
                                  "completed_games": summary["completed_games"], "truncated_games": summary["truncated_games"],
                                  "training_signal": summary["training_signal"],
                                  "value_evaluator": summary["value_evaluator"],
                                  "value_neural_weight": summary["value_neural_weight"],
                                  "initial_policy_only_mate_accuracy": summary["initial_policy_only"]["accuracy"],
                                  "final_policy_only_mate_accuracy": summary["final_policy_only"]["accuracy"],
                                  "playing_strength_validated": False}, indent=2))
                return 0
            from copy import copy
            from chess_app.mcts.validation import data_status

            args.output.mkdir(parents=True, exist_ok=False)
            write_json(args.output / "data_status.json", data_status(Path(__file__).resolve().parents[2]))
            write_json(args.output / "benchmark.json", benchmark(args))
            training_args = copy(args)
            training_args.output = args.output / "training"
            run_training(training_args, challenges)
            evaluation_args = copy(args)
            evaluation_args.device = args.inference_device or args.device
            evaluation_args.agent = "neural"
            evaluation_args.model = training_args.output / "final.pt"
            evaluation_args.suite = training_args.output / "positions.json"
            report = validate(evaluation_args, make_factory(evaluation_args))
            write_json(args.output / "validation.json", report)
            print(json.dumps(report["gate"], indent=2))
            return 0 if report["gate"]["passed"] else 2
        if args.output.exists():
            raise ValueError("report already exists")
        factory = make_factory(args)
        if args.command == "evaluate":
            from chess_app.mcts.validation import evaluate_matches
            challenges = selected_challenges(args, args.split)
            registry_schedule = getattr(args, "registry_schedule", None)
            if registry_schedule and (args.games < 2 * len(challenges) or args.games % (2 * len(challenges))):
                raise ValueError(f"Use --games as a positive multiple of {2 * len(challenges)} to cover all conditions and colors")
            report = evaluate_matches(factory, challenges,
                                      opponent=args.opponent, games=args.games, max_plies=args.max_plies,
                                      seed=args.eval_seed, opening_plies=args.opening_plies, fen=args.fen,
                                      max_seconds=args.max_game_seconds)
            if registry_schedule:
                report.update(dataset_schedule=registry_schedule, dataset_split=args.split)
            write_json(args.output, report)
            print(json.dumps(report["summary"], indent=2))
            return 0
        report = validate(args, factory)
        write_json(args.output, report)
        print(json.dumps(report["gate"], indent=2))
        return 0 if report["gate"]["passed"] else 2
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
