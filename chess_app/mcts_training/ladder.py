"""Frozen ordinary-chess ladder, with an explicitly configured Stockfish rung.

All exports are created in a new directory; training and prior results are read-only.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import csv
import hashlib
import json
import math
import subprocess
from pathlib import Path
import shutil
import tarfile
import urllib.request

import chess
import chess.engine

from chess_app.mcts_training.io import write_json
from chess_app.mcts_training.run_budget import RunBudget
from chess_app.mcts_training.search import MCTSAgent, SearchConfig
from chess_app.mcts_training.validation import evaluate_matches
from chess_app.rl.challenges import ChallengeSpec
from chess_app.rl.opponents import make_opponent


STOCKFISH_URL = "https://github.com/official-stockfish/Stockfish/releases/download/sf_18/stockfish-ubuntu-x86-64.tar"
STOCKFISH_SHA256 = "5c6f38b02a4da5f3ffe763f27da6c3e743eebefd92b50cb3661623b96696adff"
OPENINGS = (
    ("Italian", "e2e4 e7e5 g1f3 b8c6 f1c4 g8f6"),
    ("Ruy Lopez", "e2e4 e7e5 g1f3 b8c6 f1b5 a7a6"),
    ("Sicilian", "e2e4 c7c5 g1f3 d7d6 d2d4 c5d4"),
    ("French", "e2e4 e7e6 d2d4 d7d5 b1c3 g8f6"),
    ("Caro-Kann", "e2e4 c7c6 d2d4 d7d5 b1c3 d5e4"),
    ("Scandinavian", "e2e4 d7d5 e4d5 d8d5 b1c3 d5a5"),
    ("Queen's Gambit", "d2d4 d7d5 c2c4 e7e6 b1c3 g8f6"),
    ("King's Indian", "d2d4 g8f6 c2c4 g7g6 b1c3 f8g7"),
    ("English", "c2c4 e7e5 b1c3 g8f6 g2g3 f8b4"),
    ("Reti", "g1f3 d7d5 g2g3 g8f6 f1g2 e7e6"),
)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def setup_stockfish(output):
    """Stream the pinned tar, retaining only its executable and license.

    Hash the entire download before it can be used. Never extract archive paths
    or execute a binary that failed verification. Retain partial files on error.
    """
    output = Path(output)
    executable = output / "stockfish"
    if output.exists():
        if not (output / "download.json").is_file():
            raise ValueError("Incomplete Stockfish setup directory; use --output with a new directory")
        metadata = json.loads((output / "download.json").read_text())
        if metadata["archive_sha256"] != STOCKFISH_SHA256 or file_hash(executable) != metadata["binary_sha256"]:
            raise ValueError("Existing Stockfish directory failed verification; choose a new setup directory")
        print(executable.resolve())
        return executable
    output.mkdir(parents=True, exist_ok=False)
    digest = hashlib.sha256()

    class HashedReader:
        def __init__(self, stream):
            self.stream = stream

        def read(self, size=-1):
            value = self.stream.read(size)
            digest.update(value)
            return value

    print("Downloading pinned Stockfish 18 (about 109 MB)...", flush=True)
    with urllib.request.urlopen(STOCKFISH_URL, timeout=120) as response:
        reader = HashedReader(response)
        with tarfile.open(fileobj=reader, mode="r|") as archive:
            for member in archive:
                if member.isfile() and member.name in {
                    "stockfish/stockfish-ubuntu-x86-64", "stockfish/Copying.txt"
                }:
                    target = executable if member.name.endswith("x86-64") else output / "Copying.txt"
                    with archive.extractfile(member) as source, target.open("xb") as destination:
                        shutil.copyfileobj(source, destination)
        while reader.read(1024 * 1024):
            pass
    if digest.hexdigest() != STOCKFISH_SHA256:
        raise ValueError("Stockfish archive checksum mismatch; partial directory retained and binary must not be used")
    if not executable.is_file():
        raise ValueError("Verified archive did not contain the expected executable")
    executable.chmod(0o750)
    write_json(output / "download.json", {"url": STOCKFISH_URL, "archive_sha256": digest.hexdigest(),
                                         "binary_sha256": file_hash(executable)})
    print(executable.resolve())
    return executable


class StockfishPlayer:
    def __init__(self, engine, nodes):
        self.engine, self.nodes, self.token = engine, nodes, object()

    def choose_move(self, state):
        if state.challenge.rules:
            raise ValueError("Vanilla Stockfish ladder opponent is for ordinary chess only")
        result = self.engine.play(state.board(), chess.engine.Limit(nodes=self.nodes), game=self.token)
        if result.move is None:
            raise RuntimeError("Stockfish returned no move in a nonterminal position")
        return result.move.uci()


def summarize(records):
    counts = Counter(r["outcome"] for r in records)
    n = len(records)
    points = counts["win"] + .5 * counts["draw"]
    return {"games": n, "wins": counts["win"], "draws": counts["draw"],
            "losses": counts["loss"], "cutoffs": counts["truncated"],
            "agent_errors": sum(r.get("agent_error") is not None for r in records),
            "score_completed": points / (n - counts["truncated"]) if n > counts["truncated"] else None,
            "score_lower": points / n if n else None,
            "score_upper": (points + counts["truncated"]) / n if n else None,
            "seconds": sum(r["seconds"] for r in records)}


def export(output, report):
    rows = []
    for candidate, opponents in report["matches"].items():
        for opponent, match in opponents.items():
            rows.append({"candidate": candidate, "opponent": opponent, **match["summary"]})
    with (output / "scores.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Ordinary-chess ladder", "", f"Evaluation complete: {report['evaluation_complete']}.",
             f"Games: {report['played_games']} / {report['planned_games']}.",
             "All games use ordinary chess, without challenge handicaps. All model candidates use the same search budget.",
             "Score = win + half a draw. Score ranges allow each unresolved cutoff to be a loss or win; these are NOT confidence intervals.",
             "Stockfish Skill Level 0 uses deliberate randomization and has no fixed seed interface. This is not a human Elo estimate.", "",
             "| Candidate | Opponent | Games | Wins | Draws | Losses | Cutoffs | Score range |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for row in rows:
        score = "—" if not row["games"] else f"{row['score_lower']:.1%}–{row['score_upper']:.1%}"
        lines.append(f"| {row['candidate']} | {row['opponent']} | {row['games']} | {row['wins']} | {row['draws']} | {row['losses']} | {row['cutoffs']} | {score} |")
    lines += ["", "Ten fixed opening sequences, paired colors; few opening pairs and one training seed limit generalization.",
              "No optimizer is created and checkpoints are unchanged. The heuristic-mcts candidate calibrates the custom opponent against random and Stockfish.",
              "Stockfish and MCTS have different search algorithms/budgets; Stockfish settings are held fixed across candidates."]
    (output / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    plots = output / "plots"
    plots.mkdir(exist_ok=False)
    labels = [f"{r['candidate']} vs {r['opponent']}\n(n={r['games']})" for r in rows]
    with plt.rc_context({"font.size": 9, "pdf.fonttype": 42, "svg.fonttype": "none"}):
        fig, ax = plt.subplots(figsize=(9, max(5, .55*len(rows))), layout="constrained")
        for index, row in enumerate(rows):
            if row["games"]:
                low, high = row["score_lower"], row["score_upper"]
                ax.barh(index, low, color="#2166ac")
                ax.barh(index, high-low, left=low, color="#cbb8dc", hatch="//")
                ax.text(min(high+.015, .98), index, f"{low:.1%}" if low == high else f"{low:.1%}–{high:.1%}",
                        va="center", ha="right" if high > .9 else "left", fontsize=8)
        ax.set_yticks(range(len(rows)), labels)
        ax.invert_yaxis()
        ax.axvline(.5, color="gray", linestyle="--", linewidth=1)
        ax.set(xlim=(0, 1.05), title="Ordinary-chess ladder: scores against fixed opponents",
               xlabel="Score per attempt; hatched range = unresolved cutoffs (not confidence)")
        ax.xaxis.set_major_formatter(PercentFormatter(1))
        for extension in ("pdf", "png", "svg"):
            fig.savefig(plots / f"ladder_scores.{extension}", dpi=220, bbox_inches="tight")
        plt.close(fig)
        fig, ax = plt.subplots(figsize=(9, max(5, .55*len(rows))), layout="constrained")
        left = [0] * len(rows)
        for key, label, color in [("wins", "Wins", "#439676"), ("draws", "Draws", "#bbbbbb"),
                                  ("losses", "Losses", "#ef8a62"), ("cutoffs", "Cutoffs", "#9467bd")]:
            values = [r[key] for r in rows]
            ax.barh(range(len(rows)), values, left=left, label=label, color=color)
            left = [a+b for a, b in zip(left, values)]
        ax.set_yticks(range(len(rows)), labels)
        ax.invert_yaxis()
        ax.set(title="Ordinary-chess outcomes", xlabel="Game attempts")
        ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(.5, 1.08))
        for extension in ("pdf", "png", "svg"):
            fig.savefig(plots / f"ladder_outcomes.{extension}", dpi=220, bbox_inches="tight")
        plt.close(fig)


def run(args):
    from chess_app.mcts_training.network import load_checkpoint, value_neural_weight
    from chess_app.mcts_training.five_challenge import inference_evaluator
    from chess_app.mcts_training.full_game import pgn_text
    import torch

    if args.output.exists():
        raise FileExistsError("Ladder output already exists; choose a new directory")
    for _, sequence in OPENINGS:
        board = chess.Board()
        for move in sequence.split():
            board.push_uci(move)
        if board.is_game_over():
            raise ValueError("Opening suite contains a terminal position")
    torch.set_num_threads(args.threads)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; submit inside a GPU allocation")
    paths = {"parent": args.run / "initial.pt", "checkpoint-727": args.run / "iteration-0727.pt",
             "final": args.run / "final.pt"}
    fingerprints = {name: file_hash(path) for name, path in paths.items()}
    models = {name: load_checkpoint(path, device=args.device)[0] for name, path in paths.items()}
    evaluators = {name: inference_evaluator(model, args.device) for name, model in models.items()}
    config = SearchConfig(simulations=args.simulations, max_depth=args.search_depth)
    conditions = (ChallengeSpec("standard", "CHALLENGE()"),)
    roles = list(paths) + ["heuristic-mcts"]
    matchups = [(role, opponent) for opponent in args.opponents for role in roles
                if not (role == "heuristic-mcts" and opponent == "heuristic-mcts")]
    matches = {role: {opp: {"episodes": []} for r, opp in matchups if r == role} for role in roles}
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "pairs").mkdir()
    protocol = {"schema": "ordinary-chess-ladder-v1", "checkpoints": {
        name: {"path": str(paths[name].resolve()), "sha256": fingerprints[name],
               "neural_search_weight": value_neural_weight(model)} for name, model in models.items()},
        "arguments": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "openings": [{"name": name, "moves": sequence.split()} for name, sequence in OPENINGS],
        "scope": "ordinary chess only; no handicaps, retraining, root noise or novelty; no Elo claim",
        "runtime": {"torch": torch.__version__, "torch_cuda": torch.version.cuda, "device": args.device,
                    "gpu_name": torch.cuda.get_device_name(torch.device(args.device)) if args.device.startswith("cuda") else None},
        "stockfish": None, "matchups": matchups}
    print("Ordinary-chess ladder: no handicaps;", len(matchups)*args.games, "planned games", flush=True)
    print("Frozen models:", json.dumps(protocol["checkpoints"]), flush=True)
    with ExitStack() as stack, RunBudget(args.seconds) as budget:
        engine = None
        if "stockfish-skill0" in args.opponents:
            engine = stack.enter_context(chess.engine.SimpleEngine.popen_uci(str(args.stockfish.resolve()), timeout=30,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)))
            settings = {"Threads": 1, "Hash": 16, "Skill Level": 0, "UCI_LimitStrength": False}
            engine.configure(settings)
            protocol["stockfish"] = {"id": engine.id, "path": str(args.stockfish.resolve()),
                "binary_sha256": file_hash(args.stockfish), "options": settings,
                "nodes_per_move": args.stockfish_nodes, "randomization_seed_controlled": False}
        write_json(args.output / "configuration.json", protocol)
        games_stream = stack.enter_context((args.output / "games.jsonl").open("x", encoding="utf-8"))
        pgn_stream = stack.enter_context((args.output / "games.pgn").open("x", encoding="utf-8"))
        for pair in range(args.games // 2):
            opening_name, opening = OPENINGS[pair % len(OPENINGS)]
            for role, opponent in matchups:
                if budget.training_done:
                    break
                candidate_factory = (lambda seed: MCTSAgent(config, seed=seed)) if role == "heuristic-mcts" else (
                    lambda seed, ev=evaluators.get(role): MCTSAgent(config, ev, seed=seed))
                if opponent == "stockfish-skill0":
                    opponent_factory = lambda seed: StockfishPlayer(engine, args.stockfish_nodes)
                elif opponent == "heuristic-mcts":
                    opponent_factory = lambda seed: MCTSAgent(config, seed=seed)
                else:
                    opponent_factory = lambda seed: make_opponent("random", seed)
                print(f"Pair {pair+1}/{args.games//2}: {role} vs {opponent}; {opening_name}", flush=True)
                match = evaluate_matches(candidate_factory, conditions, games=2,
                    opponent=opponent, opponent_factory=opponent_factory, seed=args.seed+pair*2,
                    opening_sequences=(opening.split(),), max_plies=args.max_plies,
                    max_seconds=args.game_seconds, stop_requested=lambda: budget.training_done)
                for row in match["episodes"]:
                    row.update(candidate=role, opponent=opponent, opening_name=opening_name, pair=pair)
                    matches[role][opponent]["episodes"].append(row)
                    games_stream.write(json.dumps(row) + "\n")
                    row_pgn = {**row, "grammar": "CHALLENGE()", "challenged_color": row["color"] == "white",
                               "winner": None if row["outcome"] in {"draw", "truncated"} else
                               (row["color"] == "white") == (row["outcome"] == "win")}
                    pgn_stream.write(pgn_text(row_pgn, event=f"Ladder: {role} vs {opponent}"))
                games_stream.flush()
                pgn_stream.flush()
                write_json(args.output / "pairs" / f"{pair:03d}-{role}-{opponent}.json", match)
            if budget.training_done:
                break
        for role, opponent in matchups:
            match = matches[role][opponent]
            match["summary"] = summarize(match["episodes"])
        complete = all(len(matches[r][o]["episodes"]) == args.games and
                       not any(g["reason"] == "run_stop_requested" for g in matches[r][o]["episodes"])
                       for r, o in matchups)
        if any(file_hash(paths[name]) != fingerprint for name, fingerprint in fingerprints.items()):
            raise RuntimeError("Checkpoint changed during evaluation")
        report = {"configuration": protocol, "matches": matches, "evaluation_complete": complete,
                  "planned_games": len(matchups)*args.games,
                  "played_games": sum(len(matches[r][o]["episodes"]) for r, o in matchups),
                  "stop_reason": budget.reason}
        write_json(args.output / "results.json", report)
        export(args.output, report)
    print("Saved ladder results:", args.output / "RESULTS.md", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    setup = sub.add_parser("setup-stockfish")
    setup.add_argument("--output", type=Path, default=Path("artifacts/mcts/stockfish-ladder-18-linux-v1"))
    evaluate = sub.add_parser("run")
    evaluate.add_argument("--run", type=Path, required=True)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument("--stockfish", type=Path)
    evaluate.add_argument("--opponents", nargs="+", choices=["random", "heuristic-mcts", "stockfish-skill0"],
                          default=["random", "heuristic-mcts", "stockfish-skill0"])
    evaluate.add_argument("--games", type=int, default=20)
    evaluate.add_argument("--seed", type=int, default=2031112001)
    evaluate.add_argument("--device", default="cuda")
    evaluate.add_argument("--threads", type=int, default=2)
    evaluate.add_argument("--simulations", type=int, default=32)
    evaluate.add_argument("--search-depth", type=int, default=64)
    evaluate.add_argument("--stockfish-nodes", type=int, default=5000)
    evaluate.add_argument("--max-plies", type=int, default=400)
    evaluate.add_argument("--game-seconds", type=float, default=300)
    evaluate.add_argument("--seconds", type=float, default=21600)
    args = parser.parse_args(argv)
    if args.command == "setup-stockfish":
        setup_stockfish(args.output)
        return 0
    if args.games < 2 or args.games % 2:
        parser.error("--games must be even and at least two")
    if len(set(args.opponents)) != len(args.opponents):
        parser.error("--opponents cannot contain duplicates")
    if "stockfish-skill0" in args.opponents and (args.stockfish is None or not args.stockfish.is_file()):
        parser.error("--stockfish must point to an existing executable")
    for key in ("threads", "simulations", "search_depth", "stockfish_nodes", "max_plies", "game_seconds", "seconds"):
        if not math.isfinite(getattr(args, key)) or getattr(args, key) <= 0:
            parser.error(f"--{key.replace('_', '-')} must be positive and finite")
    run(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
