"""Shared, versioned observations for training and deployed agents."""

from __future__ import annotations

from functools import lru_cache

import chess
import numpy as np
from gymnasium import spaces

from chess_app.core.player import GameSnapshot
from chess_app.grammar.ast import Expression, FunctionCall, Literal, Rule, Symbol

OBSERVATION_VERSION = 1
MAX_GRAMMAR_BYTES = 512
METADATA_SIZE = 11


def _expression_text(expression: Expression) -> str:
    if isinstance(expression, Symbol):
        return expression.name
    if isinstance(expression, Literal):
        return str(expression.value)
    if isinstance(expression, FunctionCall):
        return expression.name + "(" + ",".join(map(_expression_text, expression.args)) + ")"
    raise TypeError(f"unsupported expression {type(expression).__name__}")


@lru_cache(maxsize=1024)
def grammar_text(rules: tuple[Rule, ...]) -> str:
    """Canonical whitespace; preserve argument and rule order."""
    return "\n".join(rule.kind + " " + _expression_text(rule.expression) for rule in rules)


def encode_grammar(rules: tuple[Rule, ...]) -> np.ndarray:
    data = grammar_text(rules).encode("ascii")
    if len(data) > MAX_GRAMMAR_BYTES:
        raise ValueError(f"challenge exceeds the {MAX_GRAMMAR_BYTES}-byte observation limit")
    result = np.zeros(MAX_GRAMMAR_BYTES, dtype=np.uint8)
    result[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    return result


def observation_space() -> spaces.Dict:
    return spaces.Dict({
        "board": spaces.Box(0.0, 1.0, shape=(13, 8, 8), dtype=np.float32),
        "metadata": spaces.Box(0.0, 1.0, shape=(METADATA_SIZE,), dtype=np.float32),
        "grammar": spaces.Box(0, 255, shape=(MAX_GRAMMAR_BYTES,), dtype=np.uint8),
    })


def encode_observation(state: GameSnapshot) -> dict[str, np.ndarray]:
    board = state.board()
    planes = np.zeros((13, 8, 8), dtype=np.float32)
    for square, piece in board.piece_map().items():
        channel = (0 if piece.color == chess.WHITE else 6) + piece.piece_type - 1
        planes[channel, chess.square_rank(square), chess.square_file(square)] = 1.0
    if board.ep_square is not None:
        planes[12, chess.square_rank(board.ep_square), chess.square_file(board.ep_square)] = 1.0
    self_color = state.challenged_color if state.challenged_color is not None else state.turn
    metadata = np.array([
        board.turn, self_color,
        board.has_kingside_castling_rights(chess.WHITE),
        board.has_queenside_castling_rights(chess.WHITE),
        board.has_kingside_castling_rights(chess.BLACK),
        board.has_queenside_castling_rights(chess.BLACK),
        min(board.halfmove_clock / 150.0, 1.0),
        min(board.fullmove_number / 1000.0, 1.0),
        board.is_repetition(2), board.is_repetition(3), board.is_repetition(4),
    ], dtype=np.float32)
    return {"board": planes, "metadata": metadata, "grammar": encode_grammar(state.rules)}
