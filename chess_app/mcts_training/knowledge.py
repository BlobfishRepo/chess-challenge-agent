"""Fixed chess foundation and shared per-move features for learned corrections."""
from __future__ import annotations

import chess
import numpy as np

from chess_app.mcts_training.search import HeuristicEvaluator, PIECE_VALUES

MOVE_FEATURES = ("piece_value", "capture_value", "promotion_value", "capture", "check", "castle",
                 "attacked", "defended", "attackers", "defenders", "center", "advance",
                 "mate", "draw", "material_gain", "underpromotion")


def knowledge_inputs(game, moves):
    """Return fixed priors/value and features, preserving the exact live state."""
    priors, value = HeuristicEvaluator().evaluate(game, moves)
    board, color = game.board, game.board.turn
    rows = []
    for uci in moves:
        move = chess.Move.from_uci(uci)
        piece = board.piece_at(move.from_square)
        captured = board.piece_at(move.to_square)
        capture_value = 1.0 if board.is_en_passant(move) else PIECE_VALUES[captured.piece_type] if captured else 0.0
        promotion = PIECE_VALUES.get(move.promotion, 0.0)
        capture, castle = board.is_capture(move), board.is_castling(move)
        board.push(move)
        try:
            attackers = len(board.attackers(not color, move.to_square))
            defenders = len(board.attackers(color, move.to_square))
            center = (3.5 - (abs(chess.square_file(move.to_square) - 3.5)
                             + abs(chess.square_rank(move.to_square) - 3.5)) / 2) / 3.5
            advance = chess.square_rank(move.to_square) if color else 7 - chess.square_rank(move.to_square)
            rows.append([PIECE_VALUES[piece.piece_type] / 9, capture_value / 9, promotion / 9,
                         capture, board.is_check(), castle, bool(attackers), bool(defenders),
                         min(attackers / 4, 1), min(defenders / 4, 1), center, advance / 7,
                         board.is_checkmate(), board.is_stalemate() or board.is_insufficient_material(),
                         (capture_value + (promotion - 1 if move.promotion else 0)) / 9,
                         bool(move.promotion and move.promotion != chess.QUEEN)])
        finally:
            board.pop()
    return [priors[move] for move in moves], value, np.asarray(rows, dtype=np.float32)


def observation_group(game):
    """Conservative deduplication across episode splits, ignoring clock differences."""
    from chess_app.grammar.serializer import challenge_text
    from chess_app.rl.observations import encode_reward_machines

    machines, global_state = encode_reward_machines(game.snapshot())
    return (" ".join(game.board.fen(en_passant="fen").split()[:4]), challenge_text(game.challenge),
            game.challenged_color, machines.tobytes(), global_state.tobytes())
