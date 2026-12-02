"""Frozen paired development matches; separate ordinary/challenge evidence, no Elo."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from chess_app.mcts_training.datasets import load_datasets, split_specs
from chess_app.mcts_training.development_matches import play_pair
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.full_game import pgn_text
from chess_app.mcts_training.learning_protocol import scoped_dataset
from chess_app.mcts_training.network import load_checkpoint
from chess_app.mcts_training.parallel_games import GameCollector, freeze_model
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import SearchConfig


def interval(values, *, bounds=(0., 1.), alpha=.05):
    """Conservative Hoeffding interval; constant samples still have uncertainty."""
    n = len(values)
    mean = sum(values)/n if n else None
    if n < 2:
        return {"pairs": n, "mean": mean, "low": None, "high": None}
    error = (bounds[1]-bounds[0]) * math.sqrt(math.log(2/alpha)/(2*n))
    return {"pairs": n, "mean": mean, "low": max(bounds[0], mean-error), "high": min(bounds[1], mean+error)}


def summarize(records, specs, pairs):
    cells = {}
    pair_scores = {}
    alpha = .05 / (2 * len(specs))
    for spec in specs:
        scores = {role: {} for role in ("parent", "heuristic", "parent_vs_heuristic")}
        cutoffs = 0
        for row in records:
            if row["challenge"] != spec.name:
                continue
            cutoffs += row["outcome"] == "truncated"
            if row["outcome"] == "truncated":
                continue  # unresolved results never become draws or losses
            scores[row["role"]].setdefault(row["pair"], []).append(
                1. if row["outcome"] == "win" else .5 if row["outcome"] == "draw" else 0.)
        complete = {role: {pair: sum(values)/2 for pair, values in rows.items() if len(values) == 2}
                    for role, rows in scores.items()}
        pair_scores[spec.name] = complete
        shared = set(complete["heuristic"]) & set(complete["parent_vs_heuristic"])
        direct = interval(list(complete["parent"].values()), alpha=alpha)
        delta = interval([complete["heuristic"][pair]-complete["parent_vs_heuristic"][pair] for pair in sorted(shared)], bounds=(-1., 1.), alpha=alpha)
        adequate = cutoffs == 0 and all(len(rows) == pairs for rows in complete.values())
        cells[spec.name] = {"kind": "challenge" if spec.rules else "ordinary", "adequate": adequate,
            "cutoffs": cutoffs, "vs_parent": direct, "heuristic_score_delta": delta,
            "candidate_vs_heuristic": interval(list(complete["heuristic"].values())),
            "passed": adequate and pairs >= 30 and direct["low"] > .5 and delta["low"] > 0}
    groups = {}
    applicable = sum(any(bool(spec.rules) == (kind == "challenge") for spec in specs) for kind in ("ordinary", "challenge"))
    for kind in ("ordinary", "challenge"):
        names = [name for name, row in cells.items() if row["kind"] == kind]
        rows = [cells[name] for name in names]
        complete_pairs = [pair for pair in range(pairs) if names and all(
            pair in pair_scores[name][role] for name in names for role in ("parent", "heuristic", "parent_vs_heuristic"))]
        # Equal condition weighting, keeping each color pair intact. Scope-level
        # gains need not require an improvement in an already-solved condition.
        direct = interval([sum(pair_scores[name]["parent"][pair] for name in names)/len(names)
                           for pair in complete_pairs], alpha=.05/(2*max(1, applicable)))
        delta = interval([sum(pair_scores[name]["heuristic"][pair]-pair_scores[name]["parent_vs_heuristic"][pair]
                              for name in names)/len(names) for pair in complete_pairs],
                         bounds=(-1., 1.), alpha=.05/(2*max(1, applicable)))
        no_regression = bool(rows) and all(row["heuristic_score_delta"]["mean"] is not None
                                            and row["heuristic_score_delta"]["mean"] >= -.05 for row in rows)
        adequate = bool(rows) and all(row["adequate"] for row in rows)
        groups[kind] = {"applicable": bool(rows), "conditions": len(rows),
            "adequate": adequate, "vs_parent": direct, "heuristic_score_delta": delta,
            "no_observed_condition_regression": no_regression,
            "passed": adequate and pairs >= 30 and direct["low"] > .5 and delta["mean"] >= 0 and no_regression}
    return {"passed": bool(cells) and all(row["passed"] for row in groups.values() if row["applicable"]),
        "by_condition": cells, "by_scope": groups,
        "scope": "Frozen development confirmation on new seeds; conservative pair-level Hoeffding intervals, separately corrected across scope metrics and condition diagnostics; not Elo or held-out Core test strength",
        "criterion": "Each applicable scope: complete outcomes, >=30 pairs, parent score lower bound >0.5; heuristic delta mean >=0 and no condition mean regression >0.05. Heuristic improvement is established only when its reported lower bound exceeds zero.",
        "training_samples": 0}


def run(args):
    if args.output.exists():
        raise FileExistsError("Confirmation output must be new")
    document, _ = scoped_dataset(load_datasets(["Core"]), args.scope, audit=True)
    specs = split_specs(document, "validation")
    candidate, _ = load_checkpoint(args.candidate, device=args.device)
    parent, _ = load_checkpoint(args.parent, device=args.device)
    candidate_bytes, parent_bytes = freeze_model(candidate), freeze_model(parent)
    config = SearchConfig(simulations=4096, move_seconds=args.move_seconds,
        ab_depth=2 if args.variant == "hybrid" else 0, ab_nodes=64, ab_every=16, ab_seconds=.025)
    args.output.mkdir(parents=True)
    records = []
    started = perf_counter()
    with RunBudget(args.seconds) as budget, GameCollector(args.workers) as collector, \
            (args.output / "games.jsonl").open("x", encoding="utf-8") as stream, \
            (args.output / "games.pgn").open("x", encoding="utf-8") as pgn:
        tasks, identities = [], []
        for pair in range(args.pairs):
            for spec_index, spec in enumerate(specs):
                for role in ("parent", "heuristic", "parent_vs_heuristic"):
                    task = {"name": spec.name, "grammar": spec.text,
                        "reference": "parent" if role == "parent" else "heuristic",
                        "candidate": parent_bytes if role == "parent_vs_heuristic" else candidate_bytes,
                        "initial": parent_bytes, "device": args.device,
                        "config": config,
                        "seed": args.seed + spec_index * 10000 + pair * 2,
                        "max_plies": args.max_plies, "game_seconds": args.game_seconds,
                        "parent_same_search": True}
                    tasks.append((task, budget.deadline))
                    identities.append((spec, pair, role))
        for index, result in collector.run_tasks(play_pair, tasks, budget=budget, label="Confirmation pairs"):
            if result is None:
                continue
            spec, pair, role = identities[index]
            for row in result["episodes"]:
                if row["agent_error"]:
                    raise RuntimeError("Invalid move in confirmation")
                row.update(pair=pair, role=role, grammar=spec.text,
                           challenged_color=row["color"] == "white")
                row["winner"] = (None if row["outcome"] in {"draw", "truncated"} else
                    row["challenged_color"] if row["outcome"] == "win" else not row["challenged_color"])
                records.append(row)
                stream.write(json.dumps(row, allow_nan=False)+"\n")
                pgn.write(pgn_text(row, event="Frozen development confirmation"))
            stream.flush()
            pgn.flush()
            atomic_json(args.output / "progress.json", {"phase": "confirming_strength",
                "played": len(records), "planned": len(tasks)*2, "elapsed_seconds": perf_counter()-started})
    report = summarize(records, specs, args.pairs)
    report.update(candidate=str(args.candidate), parent=str(args.parent), seed=args.seed,
                  candidate_sha256=hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
                  parent_sha256=hashlib.sha256(args.parent.read_bytes()).hexdigest(),
                  pairs_requested=args.pairs, played=len(records), seconds=perf_counter()-started,
                  candidate_search=config.__dict__)
    atomic_json(args.output / "summary.json", report)
    atomic_json(args.output / "progress.json", {"phase": "stopped", **report})
    rows = [{"condition": name, "kind": cell["kind"], "adequate": cell["adequate"], "passed": cell["passed"],
             "cutoffs": cell["cutoffs"], **{prefix+"_"+key: value for prefix in ("vs_parent", "heuristic_score_delta")
                                          for key, value in cell[prefix].items()}}
            for name, cell in report["by_condition"].items()]
    if rows:
        with (args.output / "metrics.csv").open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scope", choices=("standard", "core-small", "core"), required=True)
    parser.add_argument("--variant", choices=("mcts", "hybrid"), required=True)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--move-seconds", type=float, default=.1)
    parser.add_argument("--game-seconds", type=float, default=300)
    parser.add_argument("--max-plies", type=int, default=1024)
    parser.add_argument("--seconds", type=float, default=36000)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=2120000000)
    args = parser.parse_args(argv)
    for key in ("pairs", "workers", "move_seconds", "game_seconds", "max_plies", "seconds"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"Invalid --{key.replace('_', '-')}")
    return 0 if run(args)["passed"] else 3


if __name__ == "__main__":
    raise SystemExit(main())
