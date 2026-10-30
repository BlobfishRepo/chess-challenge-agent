"""Shared, versioned observations for training and deployed agents."""

from __future__ import annotations

from functools import lru_cache

import chess
import numpy as np
from gymnasium import spaces

from chess_app.core.player import GameSnapshot
from chess_app.grammar.ast import Challenge
from chess_app.grammar.serializer import challenge_text

OBSERVATION_VERSION = 3
MAX_GRAMMAR_BYTES = 512
METADATA_SIZE = 11
MAX_REWARD_MACHINE_RULES = 8
REWARD_MACHINE_FEATURES = 20
RM_GLOBAL_SIZE = 4
RULE_FAMILIES = ("FORBID", "ACHIEVE", "AT_END", "BEFORE", "SEQUENCE", "WHEN",
                 "WITHIN", "WITHIN_AFTER", "EACH_BLOCK")


@lru_cache(maxsize=1024)
def grammar_text(challenge: Challenge) -> str:
    return challenge_text(challenge)


def encode_grammar(challenge: Challenge) -> np.ndarray:
    if not challenge.rules:
        return np.zeros(MAX_GRAMMAR_BYTES, dtype=np.uint8)
    data = grammar_text(challenge).encode("ascii")
    if len(data) > MAX_GRAMMAR_BYTES:
        raise ValueError(f"challenge exceeds the {MAX_GRAMMAR_BYTES}-byte observation limit")
    result = np.zeros(MAX_GRAMMAR_BYTES, dtype=np.uint8)
    result[:len(data)] = np.frombuffer(data, dtype=np.uint8)
    return result


def validate_reward_machine_capacity(challenge: Challenge) -> None:
    if len(challenge.rules) > MAX_REWARD_MACHINE_RULES:
        raise ValueError(
            f"challenge has {len(challenge.rules)} rules; PPO observations support at most "
            f"{MAX_REWARD_MACHINE_RULES} (rules are never silently truncated)"
        )


def encode_reward_machines(state: GameSnapshot) -> tuple[np.ndarray, np.ndarray]:
    validate_reward_machine_capacity(state.challenge)
    result = np.zeros((MAX_REWARD_MACHINE_RULES, REWARD_MACHINE_FEATURES), dtype=np.float32)
    ply = len(state.history)
    for index, item in enumerate(state.challenge_progress):
        row = result[index]
        row[0] = 1.0
        if item.rule.kind in RULE_FAMILIES:
            row[1 + RULE_FAMILIES.index(item.rule.kind)] = 1.0
        row[10:13] = (item.failed, item.pending, item.satisfied)
        progress = dict(item.progress)
        total = float(progress.get("total", 0) or 0)
        row[13] = min(float(progress.get("stage", 0)) / total, 1.0) if total else 0.0
        deadline = progress.get("deadline")
        if isinstance(deadline, (int, float)) and deadline > 0:
            row[14] = max(min((float(deadline) - ply) / float(deadline), 1.0), 0.0)
        row[15] = min(float(progress.get("obligation_count", len(progress.get("deadlines", ()))) or 0) / 8.0, 1.0)
        row[16] = float(bool(progress.get("prerequisite_satisfied", False)))
        row[17] = float(bool(progress.get("current_satisfied", False)))
        block_size = progress.get("block_size")
        if isinstance(block_size, (int, float)) and block_size > 0:
            row[18] = (ply % int(block_size)) / float(block_size)
        row[19] = max(min(float(item.reward), 1.0), -1.0)
    global_state = np.array([
        len(state.challenge_progress) / MAX_REWARD_MACHINE_RULES,
        state.challenge_failed,
        state.challenge_satisfied,
        any(item.pending for item in state.challenge_progress),
    ], dtype=np.float32)
    return result, global_state


def reward_machine_potential(state: GameSnapshot) -> float:
    """Conservative structural progress used for optional potential shaping."""
    values: list[float] = []
    for item in state.challenge_progress:
        progress = dict(item.progress)
        if item.failed:
            values.append(0.0)
        elif item.rule.kind == "SEQUENCE":
            total = float(progress.get("total", 0) or 0)
            values.append(float(progress.get("stage", 0)) / total if total else 0.0)
        elif item.rule.kind == "BEFORE":
            values.append(float(bool(progress.get("prerequisite_satisfied", False))))
        elif item.rule.kind in {"ACHIEVE", "AT_END", "WITHIN"}:
            values.append(float(item.satisfied))
        # Triggered and recurring rules do not have monotonic progress, so they
        # deliberately receive no shaping potential.
    return sum(values) / len(values) if values else 0.0


def observation_space() -> spaces.Dict:
    return spaces.Dict({
        "board": spaces.Box(0.0, 1.0, shape=(13, 8, 8), dtype=np.float32),
        "metadata": spaces.Box(0.0, 1.0, shape=(METADATA_SIZE,), dtype=np.float32),
        "grammar": spaces.Box(0, 255, shape=(MAX_GRAMMAR_BYTES,), dtype=np.uint8),
        "reward_machine": spaces.Box(-1.0, 1.0, shape=(MAX_REWARD_MACHINE_RULES, REWARD_MACHINE_FEATURES), dtype=np.float32),
        "rm_global": spaces.Box(0.0, 1.0, shape=(RM_GLOBAL_SIZE,), dtype=np.float32),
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
    reward_machine, rm_global = encode_reward_machines(state)
    return {"board": planes, "metadata": metadata, "grammar": encode_grammar(state.challenge),
            "reward_machine": reward_machine, "rm_global": rm_global}
