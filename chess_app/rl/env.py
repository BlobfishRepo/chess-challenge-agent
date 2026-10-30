"""Single-learner Gymnasium environment backed by the chess game controller."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import chess
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from chess_app.core import ChessGame, MoveSelector, TerminationReason
from chess_app.rl.challenges import ChallengeSpec, load_challenges
from chess_app.rl.encoding import ACTION_COUNT, decode_action, moves_to_mask
from chess_app.rl.observations import encode_observation, observation_space, reward_machine_potential
from chess_app.rl.opponents import make_opponent


class ChallengeChessEnv(gym.Env):
    """One step is the learner's move followed by the opponent's reply.

    Only SELF's actions are challenge-masked. Opponents may cause SELF to fail.
    Draws are automatic only; neither baseline claims optional draws. External
    step limits truncate episodes, allowing PPO to bootstrap the final value.
    """

    metadata = {"render_modes": ["ansi"]}

    def __init__(
        self,
        challenges: Sequence[ChallengeSpec] | None = None,
        *,
        learner_color: str = "random",
        opponent_kind: str = "random",
        max_steps: int = 200,
        fen: str | None = None,
        opponent: MoveSelector | None = None,
        render_mode: str | None = None,
        progress_reward_scale: float = 0.05,
        progress_discount: float = 0.995,
    ) -> None:
        super().__init__()
        self.challenges = tuple(load_challenges() if challenges is None else challenges)
        if not self.challenges:
            raise ValueError("at least one challenge is required")
        if len({item.name for item in self.challenges}) != len(self.challenges):
            raise ValueError("challenge names must be unique")
        if learner_color not in ("white", "black", "random"):
            raise ValueError("learner_color must be white, black, or random")
        if opponent_kind not in ("random", "material"):
            raise ValueError("opponent_kind must be random or material")
        if max_steps < 1:
            raise ValueError("max_steps must be positive")
        if progress_reward_scale < 0 or not 0 < progress_discount <= 1:
            raise ValueError("progress reward scale must be nonnegative and discount must be in (0, 1]")
        if render_mode not in (None, "ansi"):
            raise ValueError("render_mode must be None or ansi")
        if fen is not None and not chess.Board(fen).is_valid():
            raise ValueError("starting FEN must describe a valid standard-chess position")
        self.color_mode = learner_color
        self.opponent_kind = opponent_kind
        self.max_steps = max_steps
        self.initial_fen = fen
        self.render_mode = render_mode
        self._custom_opponent = opponent
        self.progress_reward_scale = progress_reward_scale
        self.progress_discount = progress_discount
        self.action_space = spaces.Discrete(ACTION_COUNT)
        self.observation_space = observation_space()
        self._game: ChessGame | None = None
        self._done = True

    @property
    def game(self) -> ChessGame:
        if self._game is None:
            raise RuntimeError("reset the environment before accessing the game")
        return self._game

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if seed is not None:
            self.action_space.seed(seed)
        options = options or {}
        index = options.get("challenge_index")
        if index is None:
            index = int(self.np_random.integers(len(self.challenges)))
        if not isinstance(index, (int, np.integer)) or not 0 <= index < len(self.challenges):
            raise ValueError("challenge_index is out of range")
        color = options.get("learner_color", self.color_mode)
        if color == "random":
            color = "white" if self.np_random.integers(2) else "black"
        if color not in ("white", "black"):
            raise ValueError("learner_color must be white, black, or random")
        self.learner_color = color == "white"
        self.challenge = self.challenges[int(index)]
        self.learner_steps = 0
        self._violation_actor: str | None = None
        self._done = True
        self._game = ChessGame(self.challenge.challenge, self.learner_color, self.initial_fen)
        self._opponent = self._custom_opponent or make_opponent(
            self.opponent_kind, int(self.np_random.integers(2**31)),
        )
        if not self.game.is_over and self.game.board.turn != self.learner_color:
            self._play_opponent()
        if self.game.is_over:
            raise ValueError(
                f"episode ends before the learner's first decision ({self.game.result.reason.value}); "
                "choose a different challenge, learner color, or starting FEN"
            )
        self._done = False
        return encode_observation(self.game.snapshot()), self._info()

    def action_masks(self) -> np.ndarray:
        if self._done:
            return np.zeros(ACTION_COUNT, dtype=np.bool_)
        return moves_to_mask(self.game.compliant_moves())

    def step(self, action: int):
        if self._done:
            raise RuntimeError("episode is finished; call reset()")
        if not self.action_space.contains(action):
            raise ValueError("action is outside the discrete action space")
        if not self.action_masks()[int(action)]:
            # check_env and faulty callers can sample without respecting masks.
            # Treat this as an invalid attempt; never silently substitute a move.
            self._done = True
            self.learner_steps += 1
            info = self._info()
            info.update(reason="invalid_action", outcome="loss", winner="black" if self.learner_color else "white")
            return encode_observation(self.game.snapshot()), -1.0, True, False, info
        self.learner_steps += 1
        potential_before = reward_machine_potential(self.game.snapshot())
        self.game.submit_move(decode_action(int(action), self.game.board))
        if not self.game.is_over:
            self._play_opponent()
        terminated = self.game.is_over
        truncated = not terminated and self.learner_steps >= self.max_steps
        self._done = terminated or truncated
        info = self._info()
        if truncated:
            info.update(reason="time_limit", outcome="truncated")
        reward = 0.0
        if terminated and self.game.result.winner is not None:
            reward = 1.0 if self.game.result.winner == self.learner_color else -1.0
        progress_reward = self.progress_reward_scale * (
            self.progress_discount * reward_machine_potential(self.game.snapshot()) - potential_before
        )
        reward += progress_reward
        info["rm_progress_reward"] = progress_reward
        return encode_observation(self.game.snapshot()), reward, terminated, truncated, info

    def _play_opponent(self) -> None:
        state = self.game.snapshot()
        outcome = self.game.submit_move(self._opponent.choose_move(state))
        if outcome.result is not None and outcome.result.reason == TerminationReason.CHALLENGE_VIOLATION:
            self._violation_actor = "opponent"

    def _info(self) -> dict[str, Any]:
        result = self.game.result
        winner = None if result is None or result.winner is None else ("white" if result.winner else "black")
        outcome = None
        if result is not None:
            outcome = "draw" if result.winner is None else ("win" if result.winner == self.learner_color else "loss")
        return {
            "challenge": self.challenge.name,
            "learner_color": "white" if self.learner_color else "black",
            "learner_steps": self.learner_steps,
            "plies": len(self.game.history),
            "reason": None if result is None else result.reason.value,
            "outcome": outcome,
            "winner": winner,
            "result": None if result is None else result.result_code,
            "violation_actor": self._violation_actor,
            "rm_progress_reward": 0.0,
        }

    def render(self) -> str:
        return str(self.game.board)
