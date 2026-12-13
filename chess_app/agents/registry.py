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


def _rollout_factory(parameters: dict[str, Any], seed: int | None) -> MoveSelector:
    from chess_app.mcts_training.rollout_opponent import rollout_opponent

    simulations, plies = int(parameters.get("simulations", 32)), int(parameters.get("plies", 8))
    if not (1 <= simulations <= 100000 and 1 <= plies <= 256):
        raise ValueError("Rollout MCTS requires 1–100000 simulations and 1–256 rollout plies")
    return rollout_opponent({"simulations": simulations, "plies": plies}, seed)


agent_registry.register(AgentDefinition(
    type="rollout-mcts", label="Rollout MCTS", description="Uniform priors with sampled continuations.",
    parameters=(AgentParameter("simulations", "integer"), AgentParameter("plies", "integer")),
    factory=_rollout_factory,
))


def _stockfish_factory(parameters: dict[str, Any], seed: int | None, *, stochastic=False) -> MoveSelector:
    import chess.engine
    from chess_app.mcts_training.core_stockfish_eval import StockfishOpponent

    executable = os.environ.get("CHESS_STOCKFISH")
    if not executable:
        raise ValueError("Set CHESS_STOCKFISH to an ordinary Stockfish executable")
    skill = int(parameters.get("skill", 10))
    nodes = int(parameters.get("nodes", 10000))
    probability = float(parameters.get("probability", .75)) if stochastic else 1.
    if not (0 <= skill <= 20 and 1 <= nodes <= 1000000 and 0 <= probability <= 1):
        raise ValueError("Stockfish requires skill 0–20, 1–1000000 nodes and probability 0–1")
    engine = chess.engine.SimpleEngine.popen_uci(executable, timeout=15)
    try:
        options = {"Skill Level": skill}
        if parameters.get("elo") is not None:
            options = {"UCI_LimitStrength": True, "UCI_Elo": int(parameters["elo"])}
        engine.configure(options)
    except BaseException:
        engine.close()
        raise

    class StockfishAgent(StockfishOpponent):
        def close(self):
            engine.quit()

    return StockfishAgent(engine, nodes, probability, seed)


if os.environ.get("CHESS_STOCKFISH"):
    engine_parameters = (AgentParameter("skill", "integer"), AgentParameter("nodes", "integer"),
                         AgentParameter("elo", "integer"))
    agent_registry.register(AgentDefinition(
        type="stockfish", label="Stockfish", description="Ordinary UCI Stockfish with a bounded search.",
        parameters=engine_parameters,
        factory=_stockfish_factory,
    ))
    agent_registry.register(AgentDefinition(
        type="stochastic-stockfish", label="Stochastic Stockfish",
        description="Mixes engine-selected moves with random compliant moves.",
        parameters=engine_parameters + (AgentParameter("probability", "number"),),
        factory=lambda parameters, seed: _stockfish_factory(parameters, seed, stochastic=True),
    ))
