"""Isolate the adapter to ChessGame internals; never simulate on the live game."""

from copy import copy, deepcopy
from types import SimpleNamespace

import chess

from chess_app.core import ChessGame, GameSnapshot
from chess_app.grammar.reward_machine import RewardMachine
from chess_app.mcts_training.mirrored_game import MirroredChallengeGame


class _SearchRewardMachine(RewardMachine):
    """Copy mutable monitor state without repeatedly copying the frozen rule AST.

    Transition/preview/finalize implementations remain the authoritative ones.
    deepcopy still isolates every mutable runtime field, including obligations.
    """
    def __deepcopy__(self, memo):
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        memo[id(self.rule)] = self.rule
        result.__dict__.update(deepcopy(self.__dict__, memo))
        return result


def encode_game_observation(game: ChessGame):
    """Encode the same features without recomputing masks or replaying history.

    Search already maintains an exact board stack and monitor. Only the fields
    consumed by the shared encoder are supplied; the board remains defensive.
    This internal view is never exposed as a public game snapshot.
    """
    from chess_app.rl.observations import encode_observation

    view = SimpleNamespace(
        board=lambda: game._board.copy(stack=True), turn=game._board.turn, challenge=game._challenge,
        challenged_color=game._challenged_color, history=tuple(game._history),
        challenge_progress=game._monitor.progress,
        challenge_failed=bool(game._monitor.failed_rules),
        challenge_satisfied=(game._monitor.satisfied and
                             (game._result is None or game._result.winner == game._challenged_color)),
    )
    return encode_observation(view)


class _SearchGame(ChessGame):
    def _resolve_position(self) -> None:
        # The controller normally builds the complete compliant mask just to
        # ask whether any move exists. Most simulated positions need one preview.
        # All terminal/failure cases still use the authoritative implementation.
        if (self._standard_result() is None and self._challenged_color == self._board.turn and self._rules):
            for move in self._board.legal_moves:
                if not self._monitor.preview(self._make_event(move)).would_fail:
                    self._result = None
                    return
        super()._resolve_position()


def clone_game(game: ChessGame) -> ChessGame:
    """Copy mutable state, retaining exact repetition and temporal-rule history.

    Historical events and ASTs are shared read-only, as in ChessGame itself.
    Monitor machines, board stacks, and appendable lists are independent.
    """
    if isinstance(game, MirroredChallengeGame):
        return game.clone_for_search(clone_game)
    result = copy(game)
    if type(game) is ChessGame:
        result = _SearchGame.__new__(_SearchGame)
        result.__dict__.update(game.__dict__)
    result._board = game._board.copy(stack=True)
    result._history = list(game._history)
    result._events = list(game._events)
    # Challenge/rule trees are frozen dataclasses of tuples/scalars. Sharing
    # those definitions does not share progress, deadlines, or obligations.
    memo = {id(game._challenge): game._challenge,
            **{id(machine.rule): machine.rule for machine in game._monitor.machines}}
    result._monitor = deepcopy(game._monitor, memo)
    machines = []
    for machine in result._monitor.machines:
        if type(machine) is RewardMachine:
            optimized = _SearchRewardMachine.__new__(_SearchRewardMachine)
            optimized.__dict__.update(machine.__dict__)
            machine = optimized
        machines.append(machine)
    result._monitor.machines = tuple(machines)
    return result


def from_snapshot(state: GameSnapshot) -> ChessGame:
    if state.history and state.initial_fen is None:
        raise ValueError("search requires initial_fen to restore move history")
    if state.challenge.rules and state.initial_fen is None:
        raise ValueError("challenge search requires a complete ChessGame snapshot")
    game = ChessGame(state.challenge, state.challenged_color, state.initial_fen or state.fen)
    for move in state.history:
        if game.is_over:
            raise ValueError("snapshot history continues after a terminal result")
        game.submit_move(move)
    restored = game.snapshot()
    if (restored.fen != state.fen or restored.challenge_progress != state.challenge_progress
            or restored.turn != state.turn):
        raise ValueError("snapshot board or reward-machine history is inconsistent")
    return game


def terminal_value(game: ChessGame, color: chess.Color) -> float:
    if game.result is None:
        raise ValueError("terminal_value requires a finished game")
    return 0.0 if game.result.winner is None else (1.0 if game.result.winner == color else -1.0)
