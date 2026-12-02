"""Reachable ordinary-chess starts from training-only teacher episodes."""
import hashlib
import json
from pathlib import Path

import chess

from chess_app.mcts_training.engine_teacher import board_group
from chess_app.mcts_training.parallel_games import GameRequest


def load_starts(path):
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = document["positions_index"]
    forbidden = {row["board_group"] for row in rows if row["split"] != "train" and "board_group" in row}
    starts, seen = [], set()
    for row in rows:
        if row["split"] != "train" or row.get("source") != "stockfish_standard_chess":
            continue
        if row["grammar"] != "CHALLENGE()":
            raise ValueError("Engine curriculum starts must use ordinary chess")
        board = chess.Board(row["initial_fen"])
        for uci in row["history"]:
            board.push_uci(uci)
        key = board_group(board)
        if key in forbidden:
            raise ValueError("Training curriculum overlaps reserved teacher board")
        if key in seen or board.is_game_over():
            continue
        seen.add(key)
        starts.append({"initial_fen": row["initial_fen"], "history": tuple(row["history"]),
                       "pieces": len(board.piece_map()), "board_group": key})
    if not starts:
        raise ValueError("Curriculum requires reachable training-only engine positions")
    return sorted(starts, key=lambda row: (row["pieces"], row["board_group"]))


def request(index, spec, color, seed, starts, *, max_games):
    # Keep every fourth ordinary game at the full starting board. Progress from
    # the sparsest quarter to the whole pool; each trajectory supplies real outcomes.
    if spec.rules or not starts or index % 4 == 3:
        return GameRequest(spec.name, spec.text, color, seed)
    fraction = min(1., .25 + .75 * index / max(1, max_games // 2))
    pool = starts[:max(1, int(len(starts) * fraction))]
    choice = int.from_bytes(hashlib.sha256(str(seed).encode()).digest()[:8], "big") % len(pool)
    row = pool[choice]
    return GameRequest(spec.name, spec.text, color, seed, row["initial_fen"], row["history"])
