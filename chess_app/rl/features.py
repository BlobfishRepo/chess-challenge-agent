"""Small CNN board encoder plus a byte-level grammar encoder for masked PPO."""

from __future__ import annotations

import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from torch import nn

from chess_app.rl.observations import METADATA_SIZE


class ChessFeaturesExtractor(BaseFeaturesExtractor):
    """Grammar bytes retain order; padding is zero, not an unknown token.

    This is a trainable task representation, not a natural-language model. The
    deterministic evaluator remains responsible for enforcing the grammar.
    """

    def __init__(self, observation_space: spaces.Dict, features_dim: int = 256):
        super().__init__(observation_space, features_dim)
        self.board_encoder = nn.Sequential(
            nn.Conv2d(13, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Flatten(), nn.Linear(32 * 8 * 8, 128), nn.ReLU(),
        )
        self.grammar_embedding = nn.Embedding(256, 16, padding_idx=0)
        self.grammar_encoder = nn.Sequential(
            nn.Conv1d(16, 32, 5, padding=2), nn.ReLU(),
            nn.AdaptiveMaxPool1d(16), nn.Flatten(), nn.Linear(32 * 16, 64), nn.ReLU(),
        )
        self.metadata_encoder = nn.Sequential(nn.Linear(METADATA_SIZE, 32), nn.ReLU())
        self.combined = nn.Sequential(nn.Linear(128 + 64 + 32, features_dim), nn.ReLU())

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        grammar = self.grammar_embedding(observations["grammar"].long()).transpose(1, 2)
        return self.combined(torch.cat([
            self.board_encoder(observations["board"]),
            self.grammar_encoder(grammar),
            self.metadata_encoder(observations["metadata"]),
        ], dim=1))
