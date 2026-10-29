"""Framework-independent challenge-aware chess game controller."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import chess

from chess_app.core.player import GameSnapshot
from chess_app.grammar.ast import Challenge, Rule
from chess_app.grammar.evaluator import EvaluationContext, compliant_legal_moves
from chess_app.grammar.parser import parse_challenge
from chess_app.grammar.reward_machine import compile_reward_machines
from chess_app.grammar.validator import validate_challenge


class TerminationReason(str, Enum):
    CHALLENGE_VIOLATION = "challenge_violation"
    NO_COMPLIANT_MOVES = "no_compliant_moves"
    CHECKMATE = "checkmate"
    STALEMATE = "stalemate"
    INSUFFICIENT_MATERIAL = "insufficient_material"
    FIVEFOLD_REPETITION = "fivefold_repetition"
    SEVENTY_FIVE_MOVES = "seventy_five_moves"
    THREEFOLD_REPETITION = "threefold_repetition"
    FIFTY_MOVES = "fifty_moves"


@dataclass(frozen=True, slots=True)
class GameResult:
    winner: chess.Color | None
    reason: TerminationReason
    violated_rules: tuple[Rule, ...] = ()

    @property
    def result_code(self) -> str:
        if self.winner is None:
            return "1/2-1/2"
        return "1-0" if self.winner == chess.WHITE else "0-1"


@dataclass(frozen=True, slots=True)
class MoveOutcome:
    move: chess.Move
    committed: bool
    result: GameResult | None


class ChessGame:
    def __init__(
        self,
        challenge: str | Challenge = "CHALLENGE()",
        challenged_color: chess.Color | None = None,
        fen: str | None = None,
    ) -> None:
        if isinstance(challenge, str): challenge = parse_challenge(challenge)
        self._challenge = validate_challenge(challenge)
        self._rules = self._challenge.rules
        if self._rules and challenged_color is None:
            raise ValueError("challenged_color is required for a nonempty challenge")
        self._challenged_color = challenged_color
        self._board = chess.Board(fen) if fen is not None else chess.Board()
        self._initial_fen = self._board.fen()
        self._result: GameResult | None = None
        self._history: list[chess.Move] = []
        self._events: list[EvaluationContext] = []
        self._monitor = compile_reward_machines(self._challenge)
        self._resolve_position()

    @property
    def board(self) -> chess.Board:
        """Return a defensive copy of the current board."""
        return self._board.copy(stack=True)

    @property
    def rules(self) -> tuple[Rule, ...]: return self._rules
    @property
    def challenge(self) -> Challenge: return self._challenge

    @property
    def challenged_color(self) -> chess.Color | None: return self._challenged_color

    @property
    def result(self) -> GameResult | None: return self._result

    @property
    def history(self) -> tuple[chess.Move, ...]: return tuple(self._history)

    @property
    def is_over(self) -> bool: return self._result is not None

    def legal_moves(self) -> tuple[chess.Move, ...]:
        return tuple(self._board.legal_moves)

    def compliant_moves(self) -> tuple[chess.Move, ...]:
        if self._challenged_color is None or not self._rules:
            return self.legal_moves()
        return compliant_legal_moves(self._board, self._challenge, self._challenged_color, tuple(self._events))

    def snapshot(self) -> GameSnapshot:
        legal = tuple(move.uci() for move in self._board.legal_moves)
        compliant = tuple(move.uci() for move in self.compliant_moves())
        return GameSnapshot(
            self._board.fen(), self._board.turn, legal, compliant, self._challenged_color,
            rules=self._rules, challenge=self._challenge, challenge_progress=self._monitor.progress,
            challenge_failed=bool(self._monitor.failed_rules), challenge_satisfied=self._monitor.satisfied,
            initial_fen=self._initial_fen,
            history=tuple(move.uci() for move in self._history),
        )

    def submit_move(self, move: str | chess.Move) -> MoveOutcome:
        if self._result is not None:
            raise RuntimeError("the game is already over")
        if isinstance(move, str):
            try:
                move = chess.Move.from_uci(move)
            except ValueError as error:
                raise ValueError(f"invalid UCI move {move!r}") from error
        if move not in self._board.legal_moves:
            raise ValueError(f"illegal move {move.uci()}")
        pre = self._board.copy(stack=True)
        event = EvaluationContext(pre, move, self._challenged_color if self._challenged_color is not None else self._board.turn,
                                  turn_index=len(self._events)+1,
                                  player_turn_index=1+sum(e.actor==self._board.turn for e in self._events), history=tuple(self._events))
        if self._challenged_color is not None:
            violations = self._monitor.immediate_violations(event)
            if violations:
                self._result = GameResult(not self._challenged_color, TerminationReason.CHALLENGE_VIOLATION, violations)
                return MoveOutcome(move, False, self._result)
        self._board.push(move)
        self._history.append(move)
        self._resolve_position()
        event = EvaluationContext(pre, move, event.self_color, self._board.copy(stack=True), event.turn_index,
                                  event.player_turn_index, tuple(self._events), self._result is not None,
                                  None if self._result is None else self._result.winner)
        self._events.append(event)
        self._monitor.transition(event)
        if self._monitor.failed_rules:
            self._result = GameResult(not event.self_color, TerminationReason.CHALLENGE_VIOLATION, self._monitor.failed_rules)
        return MoveOutcome(move, True, self._result)

    def claim_draw(self) -> GameResult:
        if self._result is not None:
            raise RuntimeError("the game is already over")
        if self._board.can_claim_fifty_moves():
            self._result = GameResult(None, TerminationReason.FIFTY_MOVES)
        elif self._board.can_claim_threefold_repetition():
            self._result = GameResult(None, TerminationReason.THREEFOLD_REPETITION)
        else:
            raise ValueError("no draw can currently be claimed")
        self._monitor.finalize(None, self._events[-1] if self._events else None)
        if self._monitor.failed_rules:
            self._result = GameResult(not self._challenged_color, TerminationReason.CHALLENGE_VIOLATION, self._monitor.failed_rules)
        return self._result

    def _resolve_position(self) -> None:
        if self._board.is_checkmate():
            self._result = GameResult(not self._board.turn, TerminationReason.CHECKMATE)
        elif self._board.is_stalemate():
            self._result = GameResult(None, TerminationReason.STALEMATE)
        elif self._board.is_insufficient_material():
            self._result = GameResult(None, TerminationReason.INSUFFICIENT_MATERIAL)
        elif self._board.is_fivefold_repetition():
            self._result = GameResult(None, TerminationReason.FIVEFOLD_REPETITION)
        elif self._board.is_seventyfive_moves():
            self._result = GameResult(None, TerminationReason.SEVENTY_FIVE_MOVES)
        elif self._challenged_color == self._board.turn and self._rules and any(self._board.legal_moves) and not self.compliant_moves():
            self._result = GameResult(not self._challenged_color, TerminationReason.NO_COMPLIANT_MOVES)
