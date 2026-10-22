"""Extensible construction and metadata registry for move selectors."""

from __future__ import annotations

import random
from dataclasses import dataclass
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


agent_registry = AgentRegistry()
agent_registry.register(AgentDefinition(
    type="random",
    label="Full random",
    description="Chooses uniformly from the available legal moves.",
    parameters=(),
    factory=_random_factory,
))
