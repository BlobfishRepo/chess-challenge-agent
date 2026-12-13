"""Run a frozen Stockfish benchmark over all 70 Core challenges."""

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from itertools import zip_longest
import json
import os
from pathlib import Path
import random
from time import perf_counter

import chess
import chess.engine
import torch

from chess_app.mcts_training import parallel_games
from chess_app.mcts_training.core_stockfish_report import MODES, export, progress
from chess_app.mcts_training.datasets import SPLITS, load_datasets
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.frozen_nnue import FrozenNNUEEvaluator
from chess_app.mcts_training.ladder import OPENINGS, file_hash
from chess_app.mcts_training.research_matches import RootGuidedMCTSAgent, evaluator
from chess_app.mcts_training.rm_residual import RMResidualEvaluator, restore
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import SearchConfig
from chess_app.mcts_training.validation import evaluate_matches
from chess_app.rl.challenges import ChallengeSpec


BASE_OPTIONS = {"Threads": 1, "Hash": 16, "UCI_LimitStrength": True}


class StockfishOpponent:
    def __init__(self, engine, nodes, p, seed):
        self.engine = engine
        self.limit = chess.engine.Limit(nodes=nodes)
        self.p = p
        self.rng = random.Random(seed)
        self.game = object()

    def choose_move(self, state):
        allowed = sorted(state.compliant_moves)
        if not allowed:
            raise ValueError("Stockfish was asked to move in a terminal position")
        if self.p < 1 and self.rng.random() >= self.p:
            return self.rng.choice(allowed)
        root_moves = [chess.Move.from_uci(move) for move in allowed] if len(allowed) < len(state.legal_moves) else None
        result = self.engine.play(state.board(), self.limit, game=self.game, root_moves=root_moves)
        if result.move is None or result.move.uci() not in allowed:
            raise RuntimeError("Stockfish returned a move outside the allowed set")
        return result.move.uci()


@lru_cache(maxsize=2)
def candidate_evaluator(policy, residual, nnue):
    model = evaluator(policy, policy_mode="root", ordinary_actor_context=True)
    frozen = FrozenNNUEEvaluator(model, nnue, 400.)
    return RMResidualEvaluator(frozen, restore(Path(residual).read_bytes())) if residual else frozen


def play_game(task, deadline):
    game_id, mode, condition, candidate, rung, pair, color, seed, options = task
    stop = parallel_games._worker_stop

    def stopped():
        return perf_counter() >= deadline or (stop is not None and stop.is_set())

    if stopped():
        return None
    model = candidate_evaluator(candidate["policy"], candidate["residual"], options["nnue"])
    config = SearchConfig(simulations=options["simulations"], move_seconds=0, reuse_tree=True,
                          solve_tree=True, minimax_weight=.25)
    openings = [OPENINGS[pair % len(OPENINGS)][1].split()] if mode == "standard" else None
    with ExitStack() as resources:
        if rung.get("kind") == "mcts-rollout":
            from chess_app.mcts_training.rollout_opponent import rollout_opponent
            opponent_factory = lambda player_seed: rollout_opponent(rung, player_seed)
        else:
            engine = resources.enter_context(chess.engine.SimpleEngine.popen_uci(options["stockfish"], timeout=30))
            engine.configure({**BASE_OPTIONS, "UCI_Elo": rung["elo"]})
            opponent_factory = lambda player_seed: StockfishOpponent(engine, options["nodes"], rung["p"], player_seed)
        result = evaluate_matches(
            lambda _: RootGuidedMCTSAgent(config, model, seed=seed),
            (ChallengeSpec(condition["name"], condition["grammar"]),),
            opponent=rung["label"], opponent_factory=opponent_factory,
            games=1, candidate_color=color, both_constrained=mode == "both-constrained", allow_terminal_start=True,
            seed=seed, max_plies=options["max_plies"], max_seconds=options["game_seconds"],
            stop_requested=stopped, verbose=False, opening_sequences=openings,
        )
    if not result["episodes"] or result["episodes"][0]["reason"] == "run_stop_requested":
        return None
    row = result["episodes"][0]
    if row["agent_error"]:
        raise RuntimeError(f"{game_id}: {condition['name']} {candidate['label']}: {row['agent_error']}")
    row.update(game_id=game_id, mode=mode, split=condition["split"], grammar=condition["grammar"],
               candidate=candidate["label"], opponent=rung["label"], pair=pair, challenged_color=color,
               winner=color if row["outcome"] == "win" else not color if row["outcome"] == "loss" else None)
    return row


def make_plan(args):
    dataset = load_datasets(["DS000008"], args.registry)
    conditions = [dict(row, split=split) for split in SPLITS for row in dataset["splits"][split]]
    if Counter(row["split"] for row in conditions) != {"train": 50, "validation": 10, "test": 10}:
        raise ValueError("Core DS000008 must resolve to 50 train, 10 validation and 10 test rules")
    if args.policy_only:
        conditions = [dict(row, seed_index=index) for index, row in enumerate(conditions)
                      if row["split"] == "test"]
    elif args.mode == "standard":
        conditions = [{"name": "standard", "split": "standard", "grammar": "CHALLENGE()"}]
    with chess.engine.SimpleEngine.popen_uci(str(args.stockfish), timeout=30) as engine:
        elo = engine.options["UCI_Elo"]
        if not (elo.min <= 1500 < 1800 <= elo.max and elo.min < 1500):
            raise ValueError(f"Engine advertises UCI_Elo {elo.min}–{elo.max}, incompatible with this ladder")
        engine.configure({**BASE_OPTIONS, "UCI_Elo": elo.min})
        engine_id = dict(engine.id)
    rungs = [{"label": label, "elo": elo.min, "p": p} for label, p in
             (("Min / 50%", .5), ("Min / 75%", .75), ("Min / 90%", .9))]
    rungs += [{"label": str(rating), "elo": rating, "p": 1.} for rating in (elo.min, 1500, 1800)]
    if getattr(args, "uci_elo_only", False):
        rungs = [dict(rung, schedule_index=index) for index, rung in enumerate(rungs) if rung["p"] == 1.]
    hashes = {str(path): file_hash(path) for path in (args.nnue, args.stockfish)}
    candidates = []
    for label, stem in (("Initial", "initial"), ("Trained", args.trained)):
        policy = args.run / f"{stem}.pt"
        residual = args.run / f"rm-{stem}.pt"
        hashes[str(policy)] = file_hash(policy)
        metadata = torch.load(policy, map_location="cpu", weights_only=True).get("metadata", {})
        expected = metadata.get("rm_residual_sha256")
        if not args.policy_only:
            if expected or residual.is_file():
                hashes[str(residual)] = file_hash(residual)
                if label == "Trained" and hashes[str(residual)] != expected:
                    raise ValueError(f"Policy/RM residual checkpoint mismatch: {policy}")
            elif label == "Trained" and candidates[0]["residual"]:
                raise ValueError(f"Missing trained RM residual: {residual}")
        if metadata.get("frozen_nnue_sha256") not in (None, hashes[str(args.nnue)]):
            raise ValueError("Frozen NNUE helper does not match the checkpoint")
        candidates.append({"label": label, "policy": str(policy),
                           "residual": str(residual) if str(residual) in hashes else None})
    options = {"nnue": str(args.nnue), "stockfish": str(args.stockfish), "nodes": args.nodes,
               "simulations": args.simulations, "game_seconds": args.game_seconds, "max_plies": args.max_plies}
    package = Path(__file__).resolve().parents[1]
    sources = [*sorted((package / "mcts_training").glob("*.py")),
               *sorted((package / "grammar").glob("*.py")), package / "core/game.py",
               package / "rl/observations.py"]
    pairs = args.standard_pairs if args.mode == "standard" else args.pairs
    return {"mode": args.mode, "policy_only": args.policy_only,
            "dataset": dataset["datasets"][0], "conditions": conditions, "pairs": pairs,
            "candidates": candidates, "rungs": rungs, "options": options, "seed": args.seed,
            "engine": {"id": engine_id, "uci_elo_min": elo.min, "uci_elo_max": elo.max, "options": BASE_OPTIONS},
            "input_hashes": hashes, "source_hashes": {path.relative_to(package).as_posix(): file_hash(path) for path in sources}}


def schedule(plan):
    by_split = defaultdict(list)
    for index, condition in enumerate(plan["conditions"]):
        by_split[condition["split"]].append((condition.get("seed_index", index), condition))
    conditions = [item for group in zip_longest(*by_split.values()) for item in group if item is not None]
    for pair in range(plan["pairs"]):
        for condition_index, condition in conditions:
            seed = plan["seed"] + condition_index * 10000 + pair
            for rung_index, rung in enumerate(plan["rungs"]):
                for candidate_index, candidate in enumerate(plan["candidates"]):
                    for color in (chess.WHITE, chess.BLACK):
                        original_rung = rung.get("schedule_index", rung_index)
                        game_id = f"{pair:04d}-{condition_index:03d}-{original_rung}-{candidate_index}-{int(color)}"
                        yield (game_id, plan["mode"], condition, candidate, rung, pair, color, seed, plan["options"])


@contextmanager
def lock_output(output):
    with (output / "evaluation.lock").open("a+b") as stream:
        try:
            if os.name == "nt":
                import msvcrt
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f"Evaluation already running in {output}") from error
        yield


def run(plan, output, workers, seconds, *, selected_tasks=None, export_results=True):
    output.mkdir(parents=True, exist_ok=True)
    with lock_output(output):
        config_path = output / "configuration.json"
        if config_path.exists():
            if json.loads(config_path.read_text(encoding="utf-8")) != plan:
                raise ValueError(f"Frozen evaluation configuration differs in {output}")
        else:
            atomic_json(config_path, plan)
        games = output / "games"
        games.mkdir(exist_ok=True)
        tasks = list(schedule(plan)) if selected_tasks is None else selected_tasks
        records = []
        pending = []
        for task in tasks:
            path = games / f"{task[0]}.json"
            if path.exists():
                records.append(json.loads(path.read_text(encoding="utf-8")))
            else:
                pending.append(task)
        atomic_json(output / "progress.json", progress(plan, records, "running", workers))
        updated = 0.
        try:
            with RunBudget(seconds) as budget, parallel_games.GameCollector(workers) as collector:
                for _, row in collector.run_tasks(play_game, [(task, budget.deadline) for task in pending],
                                                   budget=budget, label="Core Stockfish games", ordered=False):
                    if row is None:
                        continue
                    atomic_json(games / f"{row['game_id']}.json", row)
                    records.append(row)
                    if perf_counter() - updated > 3.:
                        atomic_json(output / "progress.json", progress(plan, records, "running", workers))
                        print(f"{plan['mode']}: {len(records)}/{len(tasks)} games recorded", flush=True)
                        updated = perf_counter()
            complete = len(records) == len(tasks)
            if complete and export_results:
                export(plan, records, output)
        except Exception:
            atomic_json(output / "progress.json", progress(plan, records, "error", workers))
            raise
        atomic_json(output / "progress.json", progress(plan, records, "complete" if complete else "paused", workers))
        print(f"{plan['mode']}: {len(records)}/{len(tasks)} games recorded in {output}", flush=True)
        return 0 if complete else 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--policy-only", action="store_true",
                        help="Compare initial and final policies on the one-sided Core test split with both RM residuals off")
    parser.add_argument("--uci-elo-only", action="store_true", help="Evaluate the three Elo settings without random mixing")
    for name in ("run", "nnue", "stockfish", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--registry", type=Path, default=Path("data/registry"))
    parser.add_argument("--trained", default="final", help="Checkpoint stem such as final or a frozen numbered snapshot")
    parser.add_argument("--pairs", type=int, default=1, help="Color pairs per Core rule, candidate and rung")
    parser.add_argument("--standard-pairs", type=int, default=10, help="Color pairs per candidate and rung in ordinary chess")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--simulations", type=int, default=256)
    parser.add_argument("--nodes", type=int, default=5000)
    parser.add_argument("--game-seconds", type=int, default=900)
    parser.add_argument("--max-plies", type=int, default=1536)
    parser.add_argument("--seconds", type=int, default=250000, help="Wall budget for this invocation")
    parser.add_argument("--seed", type=int, default=2461206000)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args(argv)
    if args.policy_only and args.mode != "candidate-only":
        parser.error("--policy-only requires --mode candidate-only")
    if min(args.pairs, args.standard_pairs, args.workers, args.simulations, args.nodes,
           args.game_seconds, args.max_plies, args.seconds) < 1 or args.seed < 0:
        parser.error("Counts and budgets must be positive and seed nonnegative")
    if Path(args.trained).name != args.trained or args.trained in ("initial", "latest"):
        parser.error("Choose a frozen trained checkpoint stem such as final or a numbered snapshot")
    for name in ("run", "nnue", "stockfish"):
        setattr(args, name, getattr(args, name).resolve(strict=True))
    if args.nnue == args.stockfish:
        parser.error("Supply separate static NNUE helper and Stockfish opponent executables")
    torch.set_num_threads(1)
    plan = make_plan(args)
    if args.plan_only:
        print(json.dumps(progress(plan, [], "planned", args.workers), indent=2))
        return 0
    return run(plan, args.output, args.workers, args.seconds)


if __name__ == "__main__":
    raise SystemExit(main())
