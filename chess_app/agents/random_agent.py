"""Uniform random baseline player."""

from __future__ import annotations

import random

from chess_app.core.player import GameSnapshot


class RandomAgent:
    def __init__(self, rng: random.Random | None = None) -> None:
        self._rng = rng or random.Random()

    def choose_move(self, state: GameSnapshot) -> str:
        choices = state.compliant_moves if state.turn == state.challenged_color else state.legal_moves
        if not choices:
            raise ValueError("no available moves")
        return self._rng.choice(choices)
