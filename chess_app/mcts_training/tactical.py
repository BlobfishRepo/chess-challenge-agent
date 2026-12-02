"""Bounded alpha-beta leaf estimates using the authoritative rule controller."""
from time import perf_counter
import math

import chess

from chess_app.mcts_training.state import clone_game, terminal_value


class TacticalBudget(Exception):
    pass


class CheckedFrontier(Exception):
    pass


def refine_value(game, evaluator, fallback, *, depth, nodes, seconds, deadline=None,mode='full'):
    """Return a completed minimax estimate, or the unchanged neural/heuristic value.

    No estimate is a terminal proof. Every child retains repetition history and
    exact reward-machine state. A partially searched depth never replaces the
    last completed depth. The node budget covers all iterative-deepening passes.
    """
    if mode=='quiescence':
        return quiescence_value(game,evaluator,fallback,depth=depth,nodes=nodes,seconds=seconds,deadline=deadline)
    if mode not in ('full','full-quiescence'):raise ValueError('Unknown tactical search mode')
    end = perf_counter() + seconds
    if deadline is not None:
        end = min(end, deadline)
    visited = 0
    q_calls = q_completed = q_quiet = 0

    def negamax(state, remaining, alpha, beta):
        nonlocal visited, q_calls, q_completed, q_quiet
        if visited >= nodes or perf_counter() >= end:
            raise TacticalBudget
        visited += 1
        if state.is_over:
            return terminal_value(state, state.board.turn)
        if remaining == 0:
            if mode == 'full-quiescence':
                # Quiescence shares this call's remaining total budget. Failure
                # to finish even one forcing iteration invalidates the outer
                # full-width iteration, retaining its previous completed value.
                q_calls += 1
                estimate, stats = quiescence_value(state, evaluator, 0., depth=6,
                    nodes=nodes-visited, seconds=max(0., end-perf_counter()), deadline=end)
                visited += stats['ab_nodes']
                q_completed += bool(stats['ab_completed_depth'])
                q_quiet += stats['q_fully_quiet']
                if not stats['ab_completed_depth']:
                    raise TacticalBudget
                return estimate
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
    stats = {"ab_nodes": visited, "ab_completed_depth": completed}
    if mode == 'full-quiescence':
        stats.update(q_calls=q_calls, q_completed=q_completed, q_fully_quiet=q_quiet)
    return value, stats


def quiescence_value(game,evaluator,fallback,*,depth,nodes,seconds,deadline=None):
    """Bounded capture/promotion search, with all compliant check evasions.

    Stand-pat is a board-value estimate, never an actual move or RM proof.
    Terminal returns retain the controller's meaning. An incomplete iteration
    cannot replace the last completed one; checked frontier leaves abort rather
    than pretending a player may stand pat in check.
    """
    end=perf_counter()+seconds
    if deadline is not None:end=min(end,deadline)
    visited=completed=0;value=fallback;fully_quiet=False;frontier=False
    def static(state):
        callback=getattr(evaluator,'evaluate_value',None)
        estimate=(callback(state) if callable(callback) else
            evaluator.evaluate(state,tuple(m.uci() for m in state.compliant_moves()))[1])
        if not math.isfinite(estimate) or not -1<=estimate<=1:
            raise ValueError('Quiescence value must be finite and in [-1,1]')
        return estimate
    def search(state,remaining,alpha,beta):
        nonlocal visited,frontier
        if visited>=nodes or perf_counter()>=end:raise TacticalBudget
        visited+=1
        if state.is_over:return terminal_value(state,state.board.turn)
        checked=state.board.is_check()
        if checked and remaining==0:raise CheckedFrontier
        best=-1. if checked else static(state)
        if not checked:
            if best>=beta:return best
            alpha=max(alpha,best)
        moves=tuple(state.compliant_moves())
        if not moves:raise RuntimeError('Nonterminal quiescence state has no compliant move')
        forcing=[m for m in moves if checked or state.board.is_capture(m) or m.promotion]
        if not forcing:return best
        if remaining==0:
            frontier=True
            return best
        def priority(move):
            from chess_app.mcts_training.search import PIECE_VALUES
            victim=state.board.piece_at(move.to_square)
            if state.board.is_en_passant(move):victim=chess.Piece(chess.PAWN,not state.board.turn)
            actor=state.board.piece_at(move.from_square)
            return (bool(move.promotion),10*PIECE_VALUES[victim.piece_type] if victim else 0.,
                -PIECE_VALUES[actor.piece_type],move.uci())
        for move in sorted(forcing,key=priority,reverse=True):
            child=clone_game(state)
            if not child.submit_move(move).committed:raise RuntimeError('Quiescence selected a noncompliant move')
            estimate=-search(child,remaining-1,-beta,-alpha)
            best=max(best,estimate);alpha=max(alpha,estimate)
            if alpha>=beta:break
        return best
    for current in range(1,depth+1):
        frontier=False
        try:estimate=search(game,current,-1.,1.)
        except CheckedFrontier:continue
        except TacticalBudget:break
        value,completed=estimate,current
        fully_quiet=not frontier
        if fully_quiet:break
    return value,{'ab_nodes':visited,'ab_completed_depth':completed,'q_fully_quiet':fully_quiet}
