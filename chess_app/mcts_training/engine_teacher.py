"""Offline UCI supervision for standard chess; exact RM supervision stays separate.

No engine executable or network download is required by the playing agent.
Run with --help for create-only corpus generation from an explicitly supplied engine.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import chess
import chess.engine
import numpy as np

from chess_app.core import ChessGame
from chess_app.grammar import parse_challenge
from chess_app.mcts_training.extensive_state import atomic_json
from chess_app.mcts_training.io import suite_fingerprint, write_json
from chess_app.mcts_training.knowledge import knowledge_inputs
from chess_app.mcts_training.pretrain import load_corpus, save_corpus
from chess_app.mcts_training.search import HeuristicEvaluator
from chess_app.mcts_training.state import encode_game_observation
from chess_app.mcts_training.train import Sample
from chess_app.rl.encoding import encode_move
from chess_app.rl.mate_positions import load_suite, symmetry_group, write_suite
from chess_app.rl.opponents import MaterialAgent


def board_group(board):
    """Ignore rule identity, SELF color and clocks to prevent board memorization leakage."""
    return " ".join(board.fen(en_passant="fen").split()[:4])


def restore_game(row):
    game = ChessGame(row["grammar"], row["challenged_color"], row["initial_fen"])
    for move in row["history"]:
        game.submit_move(move)
    return game


def engine_targets(game, engine, *, nodes=60000, temperature_cp=120.0, episode=None, seconds=None, top_k=0):
    """All-legal-move MultiPV targets, always from the current player's perspective.

    Vanilla Stockfish cannot assess temporal rules. Refuse constrained games,
    even when their current allowed moves happen to equal ordinary legal moves.
    """
    if game.rules:
        raise ValueError("ordinary-chess engine labels cannot represent reward-machine objectives")
    if nodes < 1 or top_k < 0 or not np.isfinite(temperature_cp) or temperature_cp <= 0:
        raise ValueError("positive nodes and finite positive temperature required")
    board = game.board
    if game.is_over:
        raise ValueError("teacher requires a nonterminal game")
    moves = tuple(game.compliant_moves())
    requested=min(top_k,len(moves)) if top_k else len(moves)
    lines = engine.analyse(board, chess.engine.Limit(nodes=nodes, time=seconds), multipv=requested,
                           root_moves=list(moves), game=episode)
    by_move = {line["pv"][0].uci(): line for line in lines if line.get("pv")}
    if len(by_move)!=requested or not set(by_move).issubset({move.uci() for move in moves}):
        raise RuntimeError("engine did not evaluate every legal requested root move")
    scored=[move.uci() for move in moves if move.uci() in by_move]
    scores = np.asarray([by_move[move]["score"].pov(board.turn).score(mate_score=32000)
                         for move in scored], dtype=np.float64)
    # Preserve mating preferences without allowing an enormous negative exponent.
    logits = np.maximum((scores - scores.max()) / temperature_cp, -40)
    weights = np.exp(logits)
    weights /= weights.sum()
    probabilities=dict(zip(scored,weights.tolist()))
    policy=np.asarray([probabilities.get(move.uci(),0.) for move in moves])
    best_move=scored[int(scores.argmax())]
    best = by_move[best_move]
    if "wdl" not in best:
        raise RuntimeError("engine must support and enable UCI_ShowWDL")
    value = 2 * best["wdl"].pov(board.turn).expectation() - 1
    ucis = tuple(move.uci() for move in moves)
    base, base_value, features = knowledge_inputs(game, ucis)
    sample = Sample(encode_game_observation(game), [encode_move(move) for move in moves],
                    policy.tolist(), value, base, base_value, features, "teacher_search_estimate")
    return sample, {"best_move": best_move, "scores_cp": dict(zip(scored, scores.tolist())),
                    "requested_pv":requested,"legal_moves":len(moves),
                    "policy_target":"top-k truncated softmax; unscored moves receive zero target mass" if top_k else "all-legal-move softmax",
                    "depth_min": min(line.get("depth", 0) for line in lines),
                    "depth_max": max(line.get("depth", 0) for line in lines),
                    "nodes_reported": max(line.get("nodes", 0) for line in lines)}


def retained_rm_samples(corpus, manifest, *, ordinary_only=False):
    """Keep prior exact-RM/tactical labels, with stricter board-only split isolation."""
    train, validation, metadata = load_corpus(corpus)
    rows = json.loads(Path(manifest).read_text(encoding="utf-8"))["positions_index"]
    if len(rows) != len(train) + len(validation):
        raise ValueError("reward-machine manifest and corpus have different lengths")
    streams = {"train": iter(train), "validation": iter(validation)}
    entries = []
    reserved_boards = set()
    for row in rows:
        sample = next(streams[row["split"]])
        # Existing targets already contain the authoritative RM observation.
        # Replaying all monitors solely to deduplicate board geometry is costly
        # and unnecessary; reconstruct only the board here.
        board = chess.Board(row["initial_fen"])
        for move in row["history"]:
            board.push_uci(move)
        has_rules = bool(parse_challenge(row["grammar"]).rules)
        key = board_group(board)
        if row["split"] == "validation":
            reserved_boards.add(key)
        entries.append((sample, row, has_rules, key))
    kept, splits, index, assignments = [], [], [], {}
    for sample, row, has_rules, key in entries:
        if ordinary_only and has_rules:
            continue
        if row["split"] == "train" and key in reserved_boards:
            continue
        # Ordinary game states receive new engine labels rather than weak targets.
        if not has_rules and row["kind"] != "tactic":
            continue
        kept.append(sample)
        splits.append(row["split"])
        assignments[key] = row["split"]
        index.append({**row, "source": "exact_rm_heuristic_mcts" if has_rules else "exact_mate_mcts",
                      "board_group": key})
    return kept, splits, index, assignments, metadata


def generate(args):
    suite = load_suite(args.suite)
    samples, splits, index, assignments, original = retained_rm_samples(args.rm_corpus, args.rm_manifest,
        ordinary_only=getattr(args, "ordinary_only", False))
    if original["suite_sha256"] != suite_fingerprint(suite):
        raise ValueError("reward-machine corpus and suite differ")
    args.output.mkdir(parents=True, exist_ok=False)
    write_suite(args.output / "positions.json", suite)
    rng = random.Random(args.seed)
    forbidden = {position.group for position in suite.test}
    started = perf_counter()
    added = 0
    with chess.engine.SimpleEngine.popen_uci(str(args.engine.resolve())) as engine:
        engine.configure({"Threads": args.threads, "Hash": 128, "UCI_ShowWDL": True})
        engine_id = dict(engine.id)
        for episode in range(max(100, args.positions)):
            if added >= args.positions or perf_counter() - started >= getattr(args, "seconds", float("inf")):
                break
            split = "validation" if episode % 5 == 4 else "train"
            game = ChessGame("CHALLENGE()", bool(episode % 2))
            material = MaterialAgent(rng)
            # Rotate one teacher side against material, greedy heuristic, and
            # another teacher. Include a few mistakes without making every game random.
            mode = episode % 3
            teacher_color = bool((episode // 3) % 2)
            token = object()
            for ply in range(160):
                if game.is_over or perf_counter() - started >= getattr(args, "seconds", float("inf")):
                    break
                board = game.board
                moves = tuple(move.uci() for move in game.compliant_moves())
                key = board_group(board)
                target = None
                if (ply >= 8 and ply % 3 == 2 and key not in assignments
                        and not (split == "train" and len(board.piece_map()) == 3
                                 and symmetry_group(board) in forbidden)):
                    sample, target = engine_targets(game, engine, nodes=args.nodes,
                        temperature_cp=args.temperature_cp, episode=token,
                        seconds=getattr(args, "position_seconds", None))
                    samples.append(sample)
                    splits.append(split)
                    assignments[key] = split
                    index.append({"episode": f"engine-{episode}", "split": split, "kind": "engine_game_position",
                                  "source": "stockfish_standard_chess", "board_group": key,
                                  "initial_fen": game.snapshot().initial_fen, "history": list(game.snapshot().history),
                                  "grammar": "CHALLENGE()", "challenged_color": game.challenged_color,
                                  "teacher_value_estimate": sample.value, **target})
                    added += 1
                    if added % 128 == 0:
                        print(f"engine positions {added}/{args.positions}; {perf_counter()-started:.1f}s", flush=True)
                        if getattr(args, "progress_path", None):
                            atomic_json(args.progress_path, {"phase": "generating_teacher_corpus",
                                "positions": added, "positions_requested": args.positions,
                                "elapsed_seconds": perf_counter()-started, "rl_verified": False})
                    if added >= args.positions:
                        break
                if ply < 8 or rng.random() < .05:
                    move = rng.choice(moves)
                elif mode == 0 or board.turn == teacher_color:
                    move = (target["best_move"] if target else
                            engine.play(board, chess.engine.Limit(nodes=8000), game=token).move.uci())
                elif mode == 1:
                    move = material.choose_move(game.snapshot())
                else:
                    priors, _ = HeuristicEvaluator().evaluate(game, moves)
                    move = max(priors, key=priors.get)
                game.submit_move(move)
    if added < getattr(args, "minimum_positions", args.positions) or not {"train", "validation"}.issubset(splits):
        raise RuntimeError("insufficient teacher positions")
    metadata = {"format": "knowledge-teacher-corpus-v1", "suite_sha256": suite_fingerprint(suite),
                "positions": len(samples), "engine_positions": added, "split_counts": dict(Counter(splits)),
                "source_counts": dict(Counter(row["source"] for row in index)), "seed": args.seed,
                "engine": engine_id, "engine_sha256": hashlib.sha256(args.engine.read_bytes()).hexdigest(),
                "engine_nodes": args.nodes, "temperature_cp": args.temperature_cp,
                "ordinary_only": getattr(args, "ordinary_only", False),
                "value_target": "Engine WDL expectation or exact-RM MCTS estimate; not terminal game results",
                "rm_parent_corpus": str(args.rm_corpus.resolve()),
                "split": "Episode-disjoint, board-only deduplicated across all grammar/SELF contexts; prior validation has priority.",
                "seconds": perf_counter() - started}
    save_corpus(args.output / "teacher.npz", samples, splits, metadata)
    write_json(args.output / "teacher-manifest.json", {**metadata, "positions_index": index})
    print(json.dumps(metadata, indent=2), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--rm-corpus", type=Path, required=True)
    parser.add_argument("--rm-manifest", type=Path, required=True)
    parser.add_argument("--positions", type=int, default=2048)
    parser.add_argument("--nodes", type=int, default=60000)
    parser.add_argument("--temperature-cp", type=float, default=120)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261116)
    args = parser.parse_args(argv)
    if min(args.positions, args.nodes, args.threads) < 1 or not np.isfinite(args.temperature_cp) or args.temperature_cp <= 0:
        parser.error("positive counts and finite positive temperature required")
    generate(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
