"""Saved masked-PPO policy implementing the existing MoveSelector interface.

Import this module explicitly; ordinary chess agents do not require RL packages.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from chess_app.core.player import GameSnapshot
from chess_app.rl.encoding import ACTION_ENCODING_VERSION, decode_action, moves_to_mask
from chess_app.rl.observations import OBSERVATION_VERSION, encode_observation

if TYPE_CHECKING:
    from sb3_contrib import MaskablePPO

CHECKPOINT_SCHEMA = {"action_encoding": ACTION_ENCODING_VERSION, "observation": OBSERVATION_VERSION}


def validate_checkpoint(model: MaskablePPO) -> None:
    if getattr(model, "chess_schema", None) != CHECKPOINT_SCHEMA:
        raise ValueError("checkpoint uses an unknown or incompatible chess encoding/observation schema")


class PPOAgent:
    def __init__(self, model: MaskablePPO, *, deterministic: bool = True) -> None:
        validate_checkpoint(model)
        self.model = model
        self.deterministic = deterministic

    @classmethod
    def load(cls, path: str | Path, *, device: str = "cpu", deterministic: bool = True) -> PPOAgent:
        from sb3_contrib import MaskablePPO

        return cls(MaskablePPO.load(path, device=device), deterministic=deterministic)

    def choose_move(self, state: GameSnapshot) -> str:
        if state.challenged_color is not None and state.turn != state.challenged_color:
            raise ValueError("PPOAgent must play the challenged side")
        choices = state.compliant_moves if state.turn == state.challenged_color else state.legal_moves
        if not choices:
            raise ValueError("no available moves")
        mask = moves_to_mask(choices)
        action, _ = self.model.predict(
            encode_observation(state), action_masks=mask, deterministic=self.deterministic,
        )
        move = decode_action(int(action), state.board()).uci()
        if move not in choices:
            raise RuntimeError("policy returned a move outside its supplied action mask")
        return move
