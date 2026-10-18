"""Core game and player abstractions."""

from chess_app.core.game import ChessGame, GameResult, MoveOutcome, TerminationReason
from chess_app.core.player import GameSnapshot, MoveSelector

__all__ = ["ChessGame", "GameResult", "GameSnapshot", "MoveOutcome", "MoveSelector", "TerminationReason"]
