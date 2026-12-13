"""Adapter for the final reward-machine MCTS checkpoint."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from chess_app.core import GameSnapshot

BENCHMARK_NNUE = "e2f8e50330ce33126c13f8921110619986b66f3b14944e3972975e06ce694926"
# Stockfish sf_18 cb3d4ee9, prepare_frozen_nnue.py, MinGW x86-64.
WINDOWS_NNUE = "1ad6e9ce6f3bdddc7f7a6096647965d2b0990ad39da5dd4ceb453b6de20eff3f"


def default_nnue_path() -> Path:
    filename = "stockfish.exe" if os.name == "nt" else "stockfish"
    return Path(os.environ.get("CHESS_MCTS_NNUE", f"artifacts/mcts/final-agent/{filename}")).resolve()


class CheckpointMCTSAgent:
    """Load the evaluated policy and preserve its NNUE + MCTS execution path."""

    def __init__(self, checkpoint: Path, nnue: Path, *, device: str = "cpu",
                 simulations: int = 64, seed: int = 0) -> None:
        if not checkpoint.is_file():
            raise ValueError(f"MCTS checkpoint not found: {checkpoint}")
        if not nnue.is_file():
            raise ValueError(
                "Final MCTS agent requires the separately built frozen Stockfish 18 "
                f"NNUE helper with the frozen_eval command: {nnue}"
            )
        from chess_app.mcts_training.core_stockfish_eval import candidate_evaluator
        from chess_app.mcts_training.network import load_checkpoint
        from chess_app.mcts_training.research_matches import RootGuidedMCTSAgent
        from chess_app.mcts_training.search import SearchConfig

        if device != "cpu":
            raise ValueError("The evaluated final agent execution path currently requires device=cpu")
        _, document = load_checkpoint(checkpoint, device=device)
        metadata = document.get("metadata", {})
        expected = metadata.get("frozen_nnue_sha256")
        with nnue.open("rb") as stream:
            actual = hashlib.file_digest(stream, "sha256").hexdigest()
        accepted = {expected} if expected else set()
        if expected == BENCHMARK_NNUE and os.name == "nt":
            accepted.add(WINDOWS_NNUE)
        if actual not in accepted:
            raise ValueError(f"Frozen NNUE helper checksum mismatch: expected {expected}, got {actual}")
        if metadata.get("rm_residual_sha256"):
            raise ValueError("This checkpoint requires a separate reward-machine residual checkpoint")
        evaluator = candidate_evaluator(str(checkpoint), None, str(nnue))
        config = SearchConfig(simulations=simulations, move_seconds=0, reuse_tree=True,
                              solve_tree=True, minimax_weight=.25)
        self._agent = RootGuidedMCTSAgent(config, evaluator, seed=seed)

    def choose_move(self, state: GameSnapshot) -> str:
        return self._agent.choose_move(state)

    def close(self) -> None:
        close = getattr(self._agent.evaluator, "close", None)
        if callable(close):
            close()
