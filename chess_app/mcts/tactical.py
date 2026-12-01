"""Bounded alpha-beta leaf estimates using the authoritative rule controller."""
from time import perf_counter
import math

import chess

from chess_app.mcts.state import clone_game, terminal_value


class TacticalBudget(Exception):
    pass


def refine_value(game, evaluator, fallback, *, depth, nodes, seconds, deadline=None):
    """Return a completed minimax estimate, or the unchanged neural/heuristic value.

    No estimate is a terminal proof. Every child retains repetition history and
    exact reward-machine state. A partially searched depth never replaces the
    last completed depth. The node budget covers all iterative-deepening passes.
    """
    end = perf_counter() + seconds
    if deadline is not None:
        end = min(end, deadline)
    visited = 0

    def negamax(state, remaining, alpha, beta):
        nonlocal visited
        if visited >= nodes or perf_counter() >= end:
            raise TacticalBudget
        visited += 1
        if state.is_over:
            return terminal_value(state, state.board.turn)
        if remaining == 0:
            callback = getattr(evaluator, "evaluate_value", None)
            value = (callback(state) if callable(callback) else
                     evaluator.evaluate(state, tuple(move.uci() for move in state.compliant_moves()))[1])
            if not math.isfinite(value) or not -1 <= value <= 1:
                raise ValueError("Alpha-beta value must be finite and in [-1,1]")
            return value
        moves = tuple(state.compliant_moves())
        if not moves:
            raise RuntimeError("Nonterminal alpha-beta state has no compliant move")
        board = state.board
        moves = sorted(moves, key=lambda move: (
            bool(move.promotion), board.is_capture(move), board.gives_check(move), move.uci()), reverse=True)
        best = -1.
        for move in moves:
            if visited >= nodes or perf_counter() >= end:
                raise TacticalBudget
            child = clone_game(state)
            result = child.submit_move(move)
            if not result.committed:
                raise RuntimeError("Alpha-beta selected a noncompliant move")
            value = -negamax(child, remaining - 1, -beta, -alpha)
            best = max(best, value)
            alpha = max(alpha, value)
            if alpha >= beta:
                break
        return best

    value, completed = fallback, 0
    for current_depth in range(1, depth + 1):
        try:
            estimate = negamax(game, current_depth, -1., 1.)
        except TacticalBudget:
            break
        value, completed = estimate, current_depth
    return value, {"ab_nodes": visited, "ab_completed_depth": completed}
