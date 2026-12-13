"""Freeze the final RL agent and run resumable, color-paired Core match shards."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from shutil import copy2
from types import SimpleNamespace

import torch

from chess_app.mcts_training.core_stockfish_eval import make_plan, run, schedule
from chess_app.mcts_training.core_stockfish_report import MODES
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.ladder import file_hash


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def mode_plan(suite, mode):
    plan = dict(suite["plan"], mode=mode)
    if mode == "standard":
        plan["conditions"] = [{"name": "standard", "split": "standard", "grammar": "CHALLENGE()"}]
    return plan


def scheduled_games(suite, mode, shard=None):
    plan = mode_plan(suite, mode)
    opponents = plan["rungs"]
    for task in schedule(plan):
        game_id, _, _, _, rung, pair, *_ = task
        if shard is not None and pair % suite["shards_per_mode"] != shard:
            continue
        if suite["design"] == "shared":
            condition_index = int(game_id.split("-")[1])
            if rung != opponents[(condition_index + pair) % len(opponents)]:
                continue
        yield task


def shard_plan(suite, mode, shard):
    plan = mode_plan(suite, mode)
    tasks = list(scheduled_games(suite, mode, shard))
    cells = defaultdict(Counter)
    for _, _, condition, _, rung, *_ in tasks:
        cells[condition["split"]][rung["label"]] += 1
    plan.update(shard=shard, design=suite["design"],
                planned_by_rung={split: dict(rows) for split, rows in cells.items()})
    return plan, tasks


def prepare(args):
    source = args.training_run.resolve(strict=True)
    summary = read_json(source / "summary.json")
    if summary.get("policy_outcome_rl_verified") is not True:
        raise ValueError("Choose the completed RL run whose summary verifies terminal policy updates")
    required = ("initial.pt", "final.pt", "configuration.json", "summary.json", "history.csv", "experience.jsonl")
    for name in required:
        if not (source / name).is_file():
            raise FileNotFoundError(source / name)
    nnue = args.nnue.resolve(strict=True)
    stockfish = args.stockfish.resolve(strict=True)
    if nnue == stockfish:
        raise ValueError("Supply separate static NNUE and Stockfish search executables")
    plan = make_plan(SimpleNamespace(registry=args.registry, mode="candidate-only", policy_only=False,
                                     run=source, trained="final", nnue=nnue, stockfish=stockfish,
                                     nodes=5000, simulations=256, game_seconds=args.game_seconds,
                                     max_plies=1536, pairs=args.games // 2, seed=args.seed))
    trained = dict(next(candidate for candidate in plan["candidates"] if candidate["label"] == "Trained"))
    if trained["residual"] is not None:
        raise ValueError("This benchmark expects the final policy-only RL checkpoint")
    plan["candidates"] = [trained]
    if not args.no_rollout:
        plan["rungs"].append({"label": "MCTS rollout", "kind": "mcts-rollout", "simulations": 64, "plies": 8})
    root = args.output.resolve()
    archived_training = root / "training"
    root.mkdir(parents=True, exist_ok=False)
    archived_training.mkdir()
    files = [source / name for name in required] + sorted(source.glob("iteration-*.json"))
    for path in files:
        copy2(path, archived_training / path.name)
    for name in ("initial.pt", "final.pt"):
        if file_hash(archived_training / name) != plan["input_hashes"][str(source / name)]:
            raise ValueError(f"Checkpoint changed while copying {name}")
    trained["policy"] = str(archived_training / "final.pt")
    plan["input_hashes"] = {str(nnue): plan["input_hashes"][str(nnue)],
                            str(stockfish): plan["input_hashes"][str(stockfish)],
                            trained["policy"]: plan["input_hashes"][str(source / "final.pt")]}
    suite = {"design": args.design, "games": args.games, "shards_per_mode": args.shards_per_mode,
             "original_training": str(source), "plan": plan}
    suite["planned"] = {mode: sum(1 for _ in scheduled_games(suite, mode)) for mode in MODES}
    atomic_json(root / "benchmark.json", suite)
    print(json.dumps(suite["planned"], indent=2))
    print(f"Submit Slurm array 0-{len(MODES) * args.shards_per_mode - 1} for {root}")


def verify_inputs(plan):
    for path, digest in plan["input_hashes"].items():
        if file_hash(path) != digest:
            raise ValueError(f"Benchmark input changed: {path}")
    package = Path(__file__).resolve().parents[1]
    for path, digest in plan["source_hashes"].items():
        if file_hash(package / path) != digest:
            raise ValueError(f"Benchmark source changed: {path}. Use the original checkout.")


def run_shard(root, index, workers, seconds):
    suite = read_json(root / "benchmark.json")
    mode_index, shard = divmod(index, suite["shards_per_mode"])
    if not 0 <= mode_index < len(MODES):
        raise ValueError("Slurm array index is outside the configured suite")
    mode = MODES[mode_index]
    plan, tasks = shard_plan(suite, mode, shard)
    verify_inputs(plan)
    torch.set_num_threads(1)
    return run(plan, root / "shards" / mode / f"{shard:02d}", workers, seconds,
               selected_tasks=tasks, export_results=False)


def status(root):
    suite = read_json(root / "benchmark.json")
    for mode, planned in suite["planned"].items():
        rows = [read_json(path) for path in (root / "shards" / mode).glob("*/progress.json")]
        recorded = sum(row["recorded"] for row in rows)
        cutoffs = sum(row["truncated"] for row in rows)
        shards = sum(row["status"] == "complete" for row in rows)
        print(f"{mode}: {recorded:,}/{planned:,} recorded, {cutoffs:,} cutoffs, "
              f"{shards}/{suite['shards_per_mode']} shards complete")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="command", required=True)
    launch = subs.add_parser("prepare")
    for name in ("training-run", "nnue", "stockfish", "output"):
        launch.add_argument(f"--{name}", type=Path, required=True)
    launch.add_argument("--design", choices=("crossed", "shared"), required=True,
                        help="Games per rule and opponent, or total games per rule spread across opponents")
    launch.add_argument("--games", type=int, default=50)
    launch.add_argument("--shards-per-mode", type=int, default=25)
    launch.add_argument("--game-seconds", type=int, default=900)
    launch.add_argument("--seed", type=int, default=2481207000)
    launch.add_argument("--registry", type=Path, default=Path("data/registry"))
    launch.add_argument("--no-rollout", action="store_true")
    worker = subs.add_parser("run-shard")
    worker.add_argument("--index", type=int, required=True)
    worker.add_argument("--workers", type=int, default=12)
    worker.add_argument("--seconds", type=int, default=85800)
    for command in (worker, subs.add_parser("status"), subs.add_parser("report"), subs.add_parser("training-report")):
        command.add_argument("--root", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        if args.games < 2 or args.games % 2 or not 1 <= args.shards_per_mode <= args.games // 2:
            parser.error("Use an even game count and at most one shard per color pair")
        if args.game_seconds < 1 or args.seed < 0:
            parser.error("Game time must be positive and the seed nonnegative")
        prepare(args)
    elif args.command == "run-shard":
        if args.index < 0 or min(args.workers, args.seconds) < 1:
            parser.error("Invalid shard index, worker count, or runtime")
        return run_shard(args.root, args.index, args.workers, args.seconds)
    elif args.command == "status":
        status(args.root)
    else:
        from chess_app.mcts_training.final_core_report import evaluation_report, training_report
        report = evaluation_report if args.command == "report" else training_report
        report(args.root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
