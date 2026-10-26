"""Fixed, absolute-coordinate 8 x 8 x 73 move encoding for standard chess.

Queen promotions share ray actions with ordinary moves. Nine additional planes
encode knight/bishop/rook promotions. Board coordinates never rotate for Black.
This is our own versioned layout, not PettingZoo's exact indexing convention.
"""

from __future__ import annotations

from collections.abc import Iterable

import chess
import numpy as np

ACTION_ENCODING_VERSION = 1
PLANES = 73
ACTION_COUNT = 64 * PLANES
DIRECTIONS = ((0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1))
KNIGHT_STEPS = ((1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2))
UNDERPROMOTIONS = (chess.KNIGHT, chess.BISHOP, chess.ROOK)


def encode_move(move: chess.Move) -> int:
    if not move or move.drop is not None:
        raise ValueError("null moves and drops have no standard-chess action")
    df = chess.square_file(move.to_square) - chess.square_file(move.from_square)
    dr = chess.square_rank(move.to_square) - chess.square_rank(move.from_square)
    if move.promotion in UNDERPROMOTIONS:
        if abs(dr) != 1 or abs(df) > 1 or chess.square_rank(move.to_square) not in (0, 7):
            raise ValueError("invalid underpromotion geometry")
        plane = 64 + UNDERPROMOTIONS.index(move.promotion) * 3 + df + 1
    elif move.promotion not in (None, chess.QUEEN):
        raise ValueError("invalid promotion type")
    elif (df, dr) in KNIGHT_STEPS:
        plane = 56 + KNIGHT_STEPS.index((df, dr))
    else:
        distance = max(abs(df), abs(dr))
        direction = (int(np.sign(df)), int(np.sign(dr)))
        if not distance or (df and dr and abs(df) != abs(dr)) or direction not in DIRECTIONS:
            raise ValueError("move has neither ray nor knight geometry")
        plane = DIRECTIONS.index(direction) * 7 + distance - 1
    return move.from_square * PLANES + plane


def decode_action(action: int, board: chess.Board) -> chess.Move:
    """Decode geometry; callers must still check legality or the action mask."""
    if not isinstance(action, (int, np.integer)) or not 0 <= action < ACTION_COUNT:
        raise ValueError(f"action must be an integer in [0, {ACTION_COUNT})")
    origin, plane = divmod(int(action), PLANES)
    promotion = None
    if plane < 56:
        direction, distance = divmod(plane, 7)
        df, dr = DIRECTIONS[direction]
        df, dr = df * (distance + 1), dr * (distance + 1)
    elif plane < 64:
        df, dr = KNIGHT_STEPS[plane - 56]
    else:
        piece_index, file_index = divmod(plane - 64, 3)
        promotion = UNDERPROMOTIONS[piece_index]
        df, dr = file_index - 1, 1 if board.turn == chess.WHITE else -1
    file_index = chess.square_file(origin) + df
    rank_index = chess.square_rank(origin) + dr
    if not (0 <= file_index < 8 and 0 <= rank_index < 8):
        raise ValueError("action points outside the board")
    if promotion is None and board.piece_type_at(origin) == chess.PAWN and rank_index in (0, 7):
        promotion = chess.QUEEN
    return chess.Move(origin, chess.square(file_index, rank_index), promotion=promotion)


def moves_to_mask(moves: Iterable[chess.Move | str]) -> np.ndarray:
    mask = np.zeros(ACTION_COUNT, dtype=np.bool_)
    for move in moves:
        mask[encode_move(chess.Move.from_uci(move) if isinstance(move, str) else move)] = True
    return mask
