"""Seeded random and one-ply material baselines; no external engine required."""

from __future__ import annotations

import random

import chess

from chess_app.agents.random_agent import RandomAgent
from chess_app.core.player import GameSnapshot, MoveSelector

PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


class MaterialAgent:
    def __init__(self, rng: random.Random | None = None) -> None:
        self.rng = rng or random.Random()

    def choose_move(self, state: GameSnapshot) -> str:
        moves = state.compliant_moves if state.turn == state.challenged_color else state.legal_moves
        if not moves:
            raise ValueError("no available moves")
        board = state.board()
        scores: dict[str, float] = {}
        for uci in moves:
            board.push_uci(uci)
            if board.is_checkmate():
                score = 1000.0
            elif board.is_stalemate() or board.is_insufficient_material():
                score = 0.0
            else:
                score = sum(value * (len(board.pieces(kind, state.turn)) - len(board.pieces(kind, not state.turn)))
                            for kind, value in PIECE_VALUES.items())
            board.pop()
            scores[uci] = score
        best = max(scores.values())
        return self.rng.choice([uci for uci in moves if scores[uci] == best])


def make_opponent(kind: str, seed: int) -> MoveSelector:
    rng = random.Random(seed)
    if kind == "random":
        return RandomAgent(rng)
    if kind == "material":
        return MaterialAgent(rng)
    raise ValueError(f"unknown opponent {kind!r}")
