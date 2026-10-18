"""Frontend-neutral player interface and immutable state snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import chess


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    fen: str
    turn: chess.Color
    legal_moves: tuple[str, ...]
    compliant_moves: tuple[str, ...]
    challenged_color: chess.Color | None

    def board(self) -> chess.Board:
        return chess.Board(self.fen)


class MoveSelector(Protocol):
    """Automated players implement this; UIs may submit directly to ChessGame."""

    def choose_move(self, state: GameSnapshot) -> str:
        """Return a UCI move without mutating the supplied snapshot."""
        ...
