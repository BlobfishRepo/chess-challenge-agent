"""One-decision chess diagnostic: checkmate now, or finish unsuccessfully."""

from __future__ import annotations

from collections.abc import Sequence

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from chess_app.core import ChessGame
from chess_app.rl.encoding import ACTION_COUNT, decode_action, moves_to_mask
from chess_app.rl.mate_positions import MatePosition
from chess_app.rl.observations import encode_observation, observation_space


class MateInOneEnv(gym.Env):
    """Every action ends the task; there is no opponent move and no truncation.

    Rules are empty (standard chess), and the mask contains ALL legal moves.
    Correct answers are used for reporting only, never policy observations.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, positions: Sequence[MatePosition], render_mode: str | None = None) -> None:
        super().__init__()
        self.positions = tuple(positions)
        if not self.positions:
            raise ValueError("at least one mate-in-one position is required")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or ansi")
        self.render_mode = render_mode
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = observation_space()
        self._game: ChessGame | None = None
        self._done = True

    @property
    def game(self) -> ChessGame:
        if self._game is None:
            raise RuntimeError("reset the environment first")
        return self._game

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        index = (options or {}).get("position_index")
        if index is None:
            index = int(self.np_random.integers(len(self.positions)))
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.positions):
            raise ValueError("position_index is out of range")
        self.position = self.positions[int(index)]
        board = chess.Board(self.position.fen)
        self._game = ChessGame(challenged_color=board.turn, fen=self.position.fen)
        self._done = False
        return encode_observation(self.game.snapshot()), {"position": self.position.name}

    def action_masks(self) -> np.ndarray:
        if self._done:
            return np.zeros(ACTION_COUNT, dtype=np.bool_)
        return moves_to_mask(self.game.legal_moves())

    def step(self, action: int):
        if self._done:
            raise RuntimeError("episode is finished; call reset()")
        if not self.action_space.contains(action):
            raise ValueError("action is outside the discrete action space")
        mask = self.action_masks()
        valid = bool(mask[int(action)])
        move = None
        if valid:
            move = decode_action(int(action), self.game.board)
            self.game.submit_move(move)
        success = valid and self.game.board.is_checkmate()
        self._done = True
        return encode_observation(self.game.snapshot()), float(success), True, False, {
            "position": self.position.name, "is_success": success,
            "reason": "checkmate" if success else ("not_mate" if valid else "invalid_action"),
            "move": move.uci() if move is not None else None,
        }

    def render(self) -> str:
        return str(self.game.board)
