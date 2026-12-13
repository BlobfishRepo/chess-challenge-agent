"""Extensible construction and metadata registry for move selectors."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from chess_app.agents.random_agent import RandomAgent
from chess_app.core.player import MoveSelector


@dataclass(frozen=True, slots=True)
class AgentParameter:
    name: str
    type: str
    required: bool = False
    description: str = ""


@dataclass(frozen=True, slots=True)
class AgentDefinition:
    type: str
    label: str
    description: str
    parameters: tuple[AgentParameter, ...]
    factory: Callable[[dict[str, Any], int | None], MoveSelector]


class AgentRegistry:
    def __init__(self) -> None:
        self._definitions: dict[str, AgentDefinition] = {}

    def register(self, definition: AgentDefinition) -> None:
        if definition.type in self._definitions:
            raise ValueError(f"agent type {definition.type!r} is already registered")
        self._definitions[definition.type] = definition

    def definitions(self) -> tuple[AgentDefinition, ...]:
        return tuple(self._definitions.values())

    def create(self, config: dict[str, Any], *, seed: int | None = None) -> MoveSelector:
        agent_type = config.get("type")
        if not isinstance(agent_type, str) or agent_type not in self._definitions:
            raise ValueError(f"unknown agent type {agent_type!r}")
        parameters = config.get("parameters", {})
        if not isinstance(parameters, dict):
            raise ValueError("agent parameters must be an object")
        definition = self._definitions[agent_type]
        allowed = {parameter.name for parameter in definition.parameters}
        unknown = set(parameters) - allowed
        if unknown:
            raise ValueError(f"unknown parameters for {agent_type}: {', '.join(sorted(unknown))}")
        return definition.factory(parameters, seed)


def _random_factory(parameters: dict[str, Any], seed: int | None) -> MoveSelector:
    return RandomAgent(random.Random(seed))


@lru_cache(maxsize=4)
def _load_ppo(path: str, device: str) -> MoveSelector:
    from chess_app.agents.ppo_agent import PPOAgent

    checkpoint = Path(path)
    if not checkpoint.is_file():
        raise ValueError(
            f"PPO checkpoint not found at {checkpoint}. Train it into runs/web-ppo-v1 "
            "or set CHESS_PPO_MODEL to a compatible observation-v3 checkpoint."
        )
    return PPOAgent.load(checkpoint, device=device)


def _ppo_factory(parameters: dict[str, Any], seed: int | None) -> MoveSelector:
    path = os.environ.get("CHESS_PPO_MODEL", "runs/web-ppo-v1/final_model.zip")
    device = os.environ.get("CHESS_PPO_DEVICE", "cpu")
    return _load_ppo(str(Path(path).resolve()), device)


def _mcts_factory(parameters: dict[str, Any], seed: int | None) -> MoveSelector:
    from chess_app.agents.mcts_agent import CheckpointMCTSAgent, default_nnue_path

    checkpoint = Path(str(parameters.get("checkpoint") or os.environ.get(
        "CHESS_MCTS_MODEL", "artifacts/mcts/final-agent/final-agent.pt"))).resolve()
    nnue = Path(parameters.get("nnue") or default_nnue_path()).resolve()
    device = str(parameters.get("device") or os.environ.get("CHESS_MCTS_DEVICE", "cpu"))
    simulations = int(parameters.get("simulations", 64))
    if simulations < 1 or simulations > 100000:
        raise ValueError("MCTS simulations must be between 1 and 100000")
    return CheckpointMCTSAgent(checkpoint, nnue, device=device,
                               simulations=simulations, seed=seed or 0)


agent_registry = AgentRegistry()
agent_registry.register(AgentDefinition(
    type="random",
    label="Full random",
    description="Chooses uniformly from the available legal moves.",
    parameters=(),
    factory=_random_factory,
))
agent_registry.register(AgentDefinition(
    type="ppo",
    label="Reward-machine PPO",
    description="A trained MaskablePPO policy conditioned on Grammar v1.1.0 and reward-machine progress.",
    parameters=(),
    factory=_ppo_factory,
))
agent_registry.register(AgentDefinition(
    type="mcts-checkpoint",
    label="Final Core MCTS agent",
    description="The evaluated policy checkpoint with frozen NNUE value and reward-machine-aware MCTS.",
    parameters=(
        AgentParameter("checkpoint", "path", description="Compatible reward-machine MCTS .pt checkpoint."),
        AgentParameter("nnue", "path", description="Frozen Stockfish helper implementing frozen_eval."),
        AgentParameter("device", "string", description="PyTorch device (cpu or cuda)."),
        AgentParameter("simulations", "integer", description="MCTS simulations per move."),
    ),
    factory=_mcts_factory,
))
