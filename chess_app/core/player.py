"""Frontend-neutral player interface and immutable state snapshots."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import chess

from chess_app.grammar.ast import Challenge, Rule
from chess_app.grammar.reward_machine import RuleProgress


@dataclass(frozen=True, slots=True)
class GameSnapshot:
    fen: str
    turn: chess.Color
    legal_moves: tuple[str, ...]
    compliant_moves: tuple[str, ...]
    challenged_color: chess.Color | None
    rules: tuple[Rule, ...] = ()
    challenge: Challenge = Challenge(())
    challenge_progress: tuple[RuleProgress, ...] = ()
    challenge_failed: bool = False
    challenge_satisfied: bool = True
    initial_fen: str | None = None
    history: tuple[str, ...] = ()

    def board(self) -> chess.Board:
        """Rebuild a defensive board, preserving repetition history when available."""
        if self.initial_fen is None:
            return chess.Board(self.fen)
        board = chess.Board(self.initial_fen)
        for uci in self.history:
            board.push_uci(uci)
        return board


class MoveSelector(Protocol):
    """Automated players implement this; UIs may submit directly to ChessGame."""

    def choose_move(self, state: GameSnapshot) -> str:
        """Return a UCI move without mutating the supplied snapshot."""
        ...
