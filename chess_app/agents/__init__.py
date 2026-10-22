"""Built-in chess player implementations."""

from chess_app.agents.random_agent import RandomAgent
from chess_app.agents.registry import AgentDefinition, AgentParameter, AgentRegistry, agent_registry

__all__ = ["AgentDefinition", "AgentParameter", "AgentRegistry", "RandomAgent", "agent_registry"]
