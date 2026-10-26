"""Validated, reproducible mate-in-one positions for a small learning diagnostic.

Synthetic king/queen/king and king/rook/king positions are generated locally,
optionally with an extra defending minor piece for larger datasets.
No project data or external puzzle collection is read or modified.
"""

from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import chess

SUITE_VERSION = 1
# There are 306 queen and 189 rook symmetry groups under the restrictions
# below. Both colors need disjoint groups: 189 // 2 per rook/color bucket,
# rounded down to a multiple of five for the exact 80/20 split.
MAX_BARE_POSITIONS = 360


@dataclass(frozen=True)
class MatePosition:
    name: str
    fen: str
    mating_moves: tuple[str, ...]
    group: str


def symmetry_group(board: chess.Board) -> str:
    """Group geometric symmetries and color-swapped counterparts together.

    Used for splitting only, never to alter a policy observation. For the
    generated pawnless positions all eight board symmetries preserve chess.
    """
    normalized = board if board.turn == chess.WHITE else board.mirror()
    keys = []
    for transpose in (False, True):
        base = normalized.transform(chess.flip_diagonal) if transpose else normalized
        for horizontal in (False, True):
            for vertical in (False, True):
                candidate = base.transform(chess.flip_horizontal) if horizontal else base
                candidate = candidate.transform(chess.flip_vertical) if vertical else candidate
                keys.append(candidate.board_fen())
    return min(keys)


@lru_cache(maxsize=4096)
def mating_moves(fen: str) -> tuple[str, ...]:
    board = chess.Board(fen)
    if not board.is_valid() or board.is_game_over():
        raise ValueError("mate position must be a valid, nonterminal standard-chess board")
    winners = []
    for move in list(board.legal_moves):
        board.push(move)
        if board.is_checkmate():
            winners.append(move.uci())
        board.pop()
    return tuple(sorted(winners))


def position_from_fen(name: str, fen: str) -> MatePosition:
    board = chess.Board(fen)
    moves = mating_moves(board.fen())
    if not name.strip() or not moves or len(moves) == board.legal_moves.count():
        raise ValueError("each named position needs both a mating and a nonmating legal move")
    return MatePosition(name, board.fen(), moves, symmetry_group(board))


@dataclass(frozen=True)
class PositionSuite:
    train: tuple[MatePosition, ...]
    test: tuple[MatePosition, ...]
    generator_seed: int | None = None

    def __post_init__(self) -> None:
        if not self.train or not self.test:
            raise ValueError("training and held-out position sets must both be nonempty")
        names = [item.name for item in self.train + self.test]
        if len(names) != len(set(names)):
            raise ValueError("position IDs must be unique across both splits")
        if {p.group for p in self.train} & {p.group for p in self.test}:
            raise ValueError("symmetry-equivalent positions cannot cross the train/test split")


def generate_suite(count: int = 100, seed: int = 0, *, extra_defender: bool = False) -> PositionSuite:
    """Return an 80/20 split balanced by side and queen/rook material.

    Defending kings start on an edge, and the attacking king is nearby. These
    are intentionally simple synthetic endings, not a broad chess benchmark.
    An optional defending knight or bishop expands the finite three-piece pool
    without weakening symmetry deduplication or leaking groups across splits.
    """
    if count < 20 or count % 20:
        raise ValueError("position count must be a positive multiple of 20 (at least 20)")
    if not extra_defender and count > MAX_BARE_POSITIONS:
        raise ValueError(
            f"the balanced three-piece generator supports at most {MAX_BARE_POSITIONS} positions; "
            "use --extra-defender (extra_defender=True in Python) for larger datasets"
        )
    rng = random.Random(seed)
    edges = [s for s in chess.SQUARES if chess.square_file(s) in (0, 7) or chess.square_rank(s) in (0, 7)]
    seen: set[str] = set()
    training, held_out = [], []
    per_bucket = count // 4
    for color in (chess.WHITE, chess.BLACK):
        for piece_type in (chess.QUEEN, chess.ROOK):
            bucket: list[MatePosition] = []
            for _ in range(100000):
                enemy_king = rng.choice(edges)
                king = rng.choice([s for s in chess.SQUARES if 2 <= chess.square_distance(s, enemy_king) <= 3])
                piece = rng.randrange(64)
                if piece in (king, enemy_king):
                    continue
                board = chess.Board.empty()
                board.turn = color
                board.set_piece_at(enemy_king, chess.Piece(chess.KING, not color))
                board.set_piece_at(king, chess.Piece(chess.KING, color))
                board.set_piece_at(piece, chess.Piece(piece_type, color))
                if extra_defender:
                    defender_square = rng.choice([s for s in chess.SQUARES if s not in (king, enemy_king, piece)])
                    defender_type = rng.choice((chess.KNIGHT, chess.BISHOP))
                    board.set_piece_at(defender_square, chess.Piece(defender_type, not color))
                if not board.is_valid() or not mating_moves(board.fen()):
                    continue
                group = symmetry_group(board)
                if group in seen:
                    continue
                item = position_from_fen(f"M{len(seen) + 1:04d}", board.fen())
                bucket.append(item)
                seen.add(group)
                if len(bucket) == per_bucket:
                    break
            else:
                raise ValueError(
                    f"generated only {len(bucket)}/{per_bucket} unique {chess.COLOR_NAMES[color]} "
                    f"{chess.piece_name(piece_type)} positions within the search budget; "
                    "request fewer positions or try a different --dataset-seed"
                )
            rng.shuffle(bucket)
            test_count = per_bucket // 5
            held_out.extend(bucket[:test_count])
            training.extend(bucket[test_count:])
    rng.shuffle(training)
    rng.shuffle(held_out)
    return PositionSuite(tuple(training), tuple(held_out), seed)


def write_suite(path: Path, suite: PositionSuite) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump({"schema_version": SUITE_VERSION, "generator_seed": suite.generator_seed,
                   "train": [asdict(p) for p in suite.train], "test": [asdict(p) for p in suite.test]}, stream, indent=2)
        stream.write("\n")


def load_suite(path: Path) -> PositionSuite:
    document = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(document, dict) or document.get("schema_version") != SUITE_VERSION:
        raise ValueError("unknown mate-position suite format")
    splits = []
    for split in ("train", "test"):
        rows = document.get(split)
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"suite {split} must be a nonempty list")
        positions = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("name"), str) or not isinstance(row.get("fen"), str):
                raise ValueError("position records require string name and fen fields")
            position = position_from_fen(row["name"], row["fen"])
            if "mating_moves" in row and tuple(row["mating_moves"]) != position.mating_moves:
                raise ValueError(f"incorrect mating-move labels for {position.name}")
            if "group" in row and row["group"] != position.group:
                raise ValueError(f"incorrect symmetry group for {position.name}")
            positions.append(position)
        splits.append(tuple(positions))
    return PositionSuite(splits[0], splits[1], document.get("generator_seed"))
