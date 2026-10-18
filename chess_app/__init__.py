"""Framework-independent backend for challenge-constrained chess."""

from chess_app.core.game import ChessGame, GameResult, MoveOutcome, TerminationReason

__all__ = ["ChessGame", "GameResult", "MoveOutcome", "TerminationReason"]
