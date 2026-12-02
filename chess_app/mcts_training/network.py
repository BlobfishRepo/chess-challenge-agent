"""Small policy/value network, independent of SB3/PPO checkpoint formats."""

from __future__ import annotations

from pathlib import Path
import math

import chess
import numpy as np
import torch
from torch import nn

from chess_app.core import ChessGame, GameSnapshot
from chess_app.rl.encoding import ACTION_COUNT, ACTION_ENCODING_VERSION, encode_move
from chess_app.rl.observations import (MAX_REWARD_MACHINE_RULES, METADATA_SIZE, OBSERVATION_VERSION,
                                       REWARD_MACHINE_FEATURES, RM_GLOBAL_SIZE, encode_observation)

SCHEMA = {"format": "reward-machine-mcts-v1", "actions": ACTION_ENCODING_VERSION,
          "observations": OBSERVATION_VERSION, "rm_slots": MAX_REWARD_MACHINE_RULES}
KNOWLEDGE_SCHEMA = {**SCHEMA, "format": "reward-machine-mcts-residual-v2", "move_features": 16,
                    "policy_limit": 1.0, "value_limit": .25}
SPATIAL_SCHEMA = {**KNOWLEDGE_SCHEMA, "format": "reward-machine-mcts-residual-v3",
                  "spatial_channels": 16, "square_embedding": 8}
ENGINE_SCHEMA = {**SPATIAL_SCHEMA, "format": "reward-machine-mcts-residual-v4",
                 "policy_limit": 4.0, "value_limit": 1.0}
LEARNED_VALUE_SCHEMA = {**ENGINE_SCHEMA, "format": "reward-machine-mcts-policy-value-v5",
                        "value_evaluator": "neural_tanh"}
BLENDED_VALUE_SCHEMA = {**LEARNED_VALUE_SCHEMA, "format": "reward-machine-mcts-blended-value-v6",
                        "value_evaluator": "convex_heuristic_neural", "value_training": "neural_tanh"}
RESIDUAL_VALUE_SCHEMA = {**BLENDED_VALUE_SCHEMA, "format": "reward-machine-mcts-residual-value-v7",
                         "value_training": "heuristic_logit_plus_neural_correction_tanh"}


class PolicyValueNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.board = nn.Sequential(nn.Conv2d(13, 32, 3, padding=1), nn.ReLU(),
                                   nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
                                   nn.Flatten(), nn.Linear(2048, 128), nn.ReLU())
        self.embedding = nn.Embedding(256, 8, padding_idx=0)
        self.grammar = nn.Sequential(nn.Conv1d(8, 16, 5, padding=2), nn.ReLU(),
                                     nn.AdaptiveMaxPool1d(16), nn.Flatten(), nn.Linear(256, 64), nn.ReLU())
        # Preserve rule-slot order rather than pooling away rule/progress binding.
        size = METADATA_SIZE + MAX_REWARD_MACHINE_RULES * REWARD_MACHINE_FEATURES + RM_GLOBAL_SIZE
        self.context = nn.Sequential(nn.Linear(size, 64), nn.ReLU())
        self.shared = nn.Sequential(nn.Linear(256, 128), nn.ReLU())
        self.policy = nn.Linear(128, ACTION_COUNT)
        self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1), nn.Tanh())

    def features(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        grammar = self.embedding(observations["grammar"].long()).transpose(1, 2)
        context = torch.cat([observations["metadata"], observations["reward_machine"].flatten(1),
                             observations["rm_global"]], dim=1)
        return self.shared(torch.cat([self.board(observations["board"]), self.grammar(grammar),
                                      self.context(context)], dim=1))

    def forward(self, observations: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.features(observations)
        return self.policy(features), self.value(features).squeeze(-1)


class KnowledgePolicyValueNet(PolicyValueNet):
    """Zero-initialized, bounded corrections to the unchanged heuristic foundation.

    A shared move scorer generalizes chess features across squares/actions. The
    board/grammar/RM encoders condition that scorer on the complete observation.
    """
    policy_limit = 1.0
    value_limit = 0.25

    def __init__(self, policy_scale=1.0, value_scale=1.0):
        super().__init__()
        if not 0 <= policy_scale <= 1 or not 0 <= value_scale <= 1:
            raise ValueError("correction scales must be in [0, 1]")
        self.policy_scale, self.value_scale = float(policy_scale), float(value_scale)
        del self.policy
        self.move_head = nn.Sequential(nn.Linear(128 + 16, 64), nn.ReLU(), nn.Linear(64, 1))
        self.value = nn.Sequential(nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, 1))
        for head in (self.move_head[-1], self.value[-1]):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def forward(self, observations, move_features):
        features = self.features(observations)
        expanded = features[:, None, :].expand(-1, move_features.shape[1], -1)
        corrections = self.move_head(torch.cat([expanded, move_features], dim=-1)).squeeze(-1)
        return corrections, self.value(features).squeeze(-1)


class SpatialKnowledgePolicyValueNet(KnowledgePolicyValueNet):
    """Bind shared chess features to the actual origin/destination board squares."""
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.move_board = nn.Sequential(nn.Conv2d(13, 16, 3, padding=1), nn.ReLU(),
                                        nn.Conv2d(16, 16, 3, padding=1), nn.ReLU())
        self.squares = nn.Embedding(64, 8)
        self.move_head = nn.Sequential(nn.Linear(128 + 16 + 32 + 16, 64), nn.ReLU(), nn.Linear(64, 1))
        nn.init.zeros_(self.move_head[-1].weight)
        nn.init.zeros_(self.move_head[-1].bias)

    def forward(self, observations, move_features, move_squares):
        features = self.features(observations)
        board_map = self.move_board(observations["board"]).flatten(2).transpose(1, 2)
        batch = torch.arange(len(features), device=features.device)[:, None]
        origin, destination = move_squares[..., 0], move_squares[..., 1]
        context = features[:, None, :].expand(-1, move_features.shape[1], -1)
        inputs = torch.cat([context, move_features, board_map[batch, origin], board_map[batch, destination],
                            self.squares(origin), self.squares(destination)], dim=-1)
        return self.move_head(inputs).squeeze(-1), self.value(features).squeeze(-1)


class EngineKnowledgePolicyValueNet(SpatialKnowledgePolicyValueNet):
    """Allow a stronger offline teacher to correct large heuristic mistakes.

    Still starts at exactly the heuristic; v1-v3 limits/checkpoints are unchanged.
    The engine supplies training labels only and is never invoked by this model.
    """
    policy_limit = 4.0
    value_limit = 1.0


class LearnedValuePolicyValueNet(EngineKnowledgePolicyValueNet):
    """Retain the chess-informed policy, but predict position values entirely with the NN."""

    def __init__(self, policy_scale=1.0, value_scale=1.0):
        if value_scale != 1.0:
            raise ValueError("the learned value model requires value_scale=1")
        super().__init__(policy_scale=policy_scale, value_scale=value_scale)


class BlendedValuePolicyValueNet(LearnedValuePolicyValueNet):
    """Train the full neural value; independently control its influence on search."""

    def __init__(self, policy_scale=1.0, value_scale=1.0, value_neural_weight=.25,
                 value_parameterization="direct"):
        if not math.isfinite(value_neural_weight) or not 0 <= value_neural_weight <= 1:
            raise ValueError("value-neural-weight must be finite and in [0, 1]")
        if value_parameterization not in ("direct", "heuristic_residual"):
            raise ValueError("Unknown value parameterization")
        super().__init__(policy_scale=policy_scale, value_scale=value_scale)
        self.value_neural_weight = float(value_neural_weight)
        self.value_parameterization = value_parameterization


def with_value_blend(model, weight, *, value_parameterization=None):
    """Copy an already enabled value head without resetting weights or the source model."""
    if not isinstance(model, LearnedValuePolicyValueNet):
        raise ValueError("value blending needs a v5/v6 learned-value checkpoint; first enable and calibrate its value head")
    parameterization = value_parameterization or getattr(model, "value_parameterization", "direct")
    converted = BlendedValuePolicyValueNet(policy_scale=model.policy_scale, value_neural_weight=weight,
                                          value_parameterization=parameterization)
    converted = converted.to(next(model.parameters()).device)
    converted.load_state_dict(model.state_dict())
    converted.train(model.training)
    return converted


def value_neural_weight(model):
    if isinstance(model, BlendedValuePolicyValueNet):
        return model.value_neural_weight
    return 1.0 if isinstance(model, LearnedValuePolicyValueNet) else None


def enable_learned_value(model):
    """Copy a v4 policy into v5; the previously disabled value output starts neutral."""
    if isinstance(model, LearnedValuePolicyValueNet):
        return model
    if not isinstance(model, EngineKnowledgePolicyValueNet):
        raise ValueError("--learn-value conversion requires a v4 engine-knowledge checkpoint")
    converted = LearnedValuePolicyValueNet(policy_scale=model.policy_scale).to(next(model.parameters()).device)
    converted.load_state_dict(model.state_dict())
    # A head trained under another evaluator, or disabled during policy training,
    # is not calibrated to these policy features. Fit it before using its values.
    nn.init.zeros_(converted.value[-1].weight)
    nn.init.zeros_(converted.value[-1].bias)
    return converted


def value_evaluator_name(model):
    if isinstance(model, BlendedValuePolicyValueNet):
        return "blended"
    if isinstance(model, LearnedValuePolicyValueNet) or not isinstance(model, KnowledgePolicyValueNet):
        return "neural"
    return "learned_residual" if model.value_scale else "heuristic"


def combine_knowledge(model, corrections, value_correction, base_policy, base_value, *, for_search=False):
    """Training fits the full value head; only search mixes in the heuristic."""
    logits = base_policy.clamp_min(1e-30).log() + model.policy_limit * model.policy_scale * corrections.tanh()
    if isinstance(model, LearnedValuePolicyValueNet):
        if getattr(model, "value_parameterization", "direct") == "heuristic_residual":
            value = (base_value.clamp(-.999999, .999999).atanh() + value_correction).tanh()
        else:
            value = value_correction.tanh()
        if for_search and isinstance(model, BlendedValuePolicyValueNet):
            weight = model.value_neural_weight
            value = (1 - weight) * base_value + weight * value
    else:
        value = (base_value.clamp(-.999999, .999999).atanh()
                 + model.value_limit * model.value_scale * value_correction.tanh()).tanh()
    return logits, value


def tensor_batch(observations: list[dict[str, np.ndarray]], device: str) -> dict[str, torch.Tensor]:
    return {key: torch.as_tensor(np.stack([item[key] for item in observations]), device=device)
            for key in observations[0]}


class NeuralEvaluator:
    def __init__(self, model: PolicyValueNet, *, device: str = "cpu", ordinary_actor_context=False):
        self.model = model.to(device)
        self.device = device
        self.ordinary_actor_context=ordinary_actor_context

    def observation(self,game):
        from chess_app.mcts_training.state import encode_game_observation
        observation=encode_game_observation(game)
        if self.ordinary_actor_context and not game.rules:
            # With no rules, an arbitrary challenge-owner designation must not
            # distinguish otherwise identical agents in a color-paired match.
            observation["metadata"]=observation["metadata"].copy()
            observation["metadata"][1]=observation["metadata"][0]
        return observation

    @torch.inference_mode()
    def evaluate(self, game: ChessGame, moves: tuple[str, ...]) -> tuple[dict[str, float], float]:
        self.model.eval()
        if isinstance(self.model, KnowledgePolicyValueNet):
            from chess_app.mcts_training.knowledge import knowledge_inputs

            if not self.model.policy_scale and not self.model.value_scale:
                from chess_app.mcts_training.search import HeuristicEvaluator

                return HeuristicEvaluator().evaluate(game, moves)

            base, base_value, features = knowledge_inputs(game, moves)
            inputs = [tensor_batch([self.observation(game)], self.device),
                      torch.as_tensor(features[None], device=self.device)]
            if isinstance(self.model, SpatialKnowledgePolicyValueNet):
                squares = [(move.from_square, move.to_square) for move in map(chess.Move.from_uci, moves)]
                inputs.append(torch.tensor([squares], device=self.device))
            corrections, value_correction = self.model(*inputs)
            # Exact parity (including tie breaking) before any learning.
            if (not isinstance(self.model, LearnedValuePolicyValueNet)
                    and not torch.count_nonzero(corrections).item()
                    and not torch.count_nonzero(value_correction).item()):
                return dict(zip(moves, base)), base_value
            logits, value = combine_knowledge(self.model, corrections, value_correction,
                                              torch.tensor([base], device=self.device),
                                              torch.tensor([base_value], device=self.device), for_search=True)
            probabilities = logits[0].softmax(0).cpu().tolist() if self.model.policy_scale else base
            return dict(zip(moves, probabilities)), float(value.item()) if self.model.value_scale else base_value
        logits, value = self.model(tensor_batch([self.observation(game)], self.device))
        actions = [encode_move(chess.Move.from_uci(move)) for move in moves]
        probabilities = logits[0, actions].softmax(0).cpu().tolist()
        return dict(zip(moves, probabilities)), float(value.item())

    def choose_move(self, state: GameSnapshot) -> str:
        # Deliberately no tree search or immediate-mate scan: measures learning.
        from chess_app.mcts_training.state import from_snapshot

        game = from_snapshot(state)
        if game.is_over:
            raise ValueError("cannot play a terminal game")
        moves = tuple(move.uci() for move in game.compliant_moves())
        priors, _ = self.evaluate(game, moves)
        return max(priors, key=priors.get)


def save_checkpoint(path: Path, model: PolicyValueNet, *, optimizer=None, metadata: dict | None = None):
    schema = (RESIDUAL_VALUE_SCHEMA if isinstance(model, BlendedValuePolicyValueNet)
              and model.value_parameterization == "heuristic_residual"
              else BLENDED_VALUE_SCHEMA if isinstance(model, BlendedValuePolicyValueNet)
              else LEARNED_VALUE_SCHEMA if isinstance(model, LearnedValuePolicyValueNet)
              else ENGINE_SCHEMA if isinstance(model, EngineKnowledgePolicyValueNet)
              else SPATIAL_SCHEMA if isinstance(model, SpatialKnowledgePolicyValueNet)
              else KNOWLEDGE_SCHEMA if isinstance(model, KnowledgePolicyValueNet) else SCHEMA)
    document = {"schema": dict(schema), "state_dict": model.state_dict(), "metadata": metadata or {}}
    if isinstance(model, KnowledgePolicyValueNet):
        document["model_config"] = {"policy_scale": model.policy_scale, "value_scale": model.value_scale}
    if isinstance(model, BlendedValuePolicyValueNet):
        document["model_config"]["value_neural_weight"] = model.value_neural_weight
        document["model_config"]["value_parameterization"] = model.value_parameterization
    if optimizer is not None:
        document["optimizer"] = optimizer.state_dict()
    with path.open("xb") as stream:
        torch.save(document, stream)


def load_checkpoint(path: Path, *, device: str = "cpu") -> tuple[PolicyValueNet, dict]:
    document = torch.load(path, map_location=device, weights_only=True)
    if document.get("schema") not in (SCHEMA, KNOWLEDGE_SCHEMA, SPATIAL_SCHEMA, ENGINE_SCHEMA,
                                       LEARNED_VALUE_SCHEMA, BLENDED_VALUE_SCHEMA, RESIDUAL_VALUE_SCHEMA):
        raise ValueError("incompatible MCTS checkpoint schema (PPO checkpoints are separate)")
    model_type = (BlendedValuePolicyValueNet if document["schema"] in (BLENDED_VALUE_SCHEMA, RESIDUAL_VALUE_SCHEMA)
                  else LearnedValuePolicyValueNet if document["schema"] == LEARNED_VALUE_SCHEMA
                  else EngineKnowledgePolicyValueNet if document["schema"] == ENGINE_SCHEMA
                  else SpatialKnowledgePolicyValueNet if document["schema"] == SPATIAL_SCHEMA
                  else KnowledgePolicyValueNet if document["schema"] == KNOWLEDGE_SCHEMA else PolicyValueNet)
    if (document["schema"] == RESIDUAL_VALUE_SCHEMA and
            document.get("model_config", {}).get("value_parameterization") != "heuristic_residual"):
        raise ValueError("Residual checkpoint is missing its value prediction formula")
    model = model_type(**document.get("model_config", {})).to(device)
    model.load_state_dict(document["state_dict"])
    return model, document
