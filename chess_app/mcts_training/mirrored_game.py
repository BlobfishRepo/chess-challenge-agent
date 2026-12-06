"""Two independent views of the same challenge for symmetric evaluation."""

from dataclasses import replace

from chess_app.core import ChessGame, GameResult, MoveOutcome, TerminationReason


RULE_TERMINATIONS = {TerminationReason.CHALLENGE_VIOLATION, TerminationReason.NO_COMPLIANT_MOVES}


class MirroredChallengeGame:
    """Both sides have a SELF monitor. The model observes its trained perspective."""

    def __init__(self, challenge, candidate_color, fen=None):
        self.candidate = ChessGame(challenge, candidate_color, fen)
        self.opponent = ChessGame(challenge, not candidate_color, fen)
        self._resolve()

    def __getattr__(self, name):
        # Search and feature encoding use the candidate's board and RM history.
        return getattr(self.candidate, name)

    @property
    def is_over(self):
        return self.result is not None

    @property
    def _result(self):
        return self.result

    def _resolve(self):
        failures = [(role, game.result) for role, game in
                    (("candidate", self.candidate), ("opponent", self.opponent))
                    if game.result and game.result.reason in RULE_TERMINATIONS]
        self.rule_losers = tuple(role for role, _ in failures)
        if len(failures) == 2:
            self.result = GameResult(None, TerminationReason.CHALLENGE_VIOLATION,
                                     tuple(rule for _, failure in failures for rule in failure.violated_rules))
        else:
            self.result = failures[0][1] if failures else self.candidate.result

    def compliant_moves(self):
        view = self.candidate if self._board.turn == self.challenged_color else self.opponent
        return view.compliant_moves()

    def snapshot(self):
        state = self.candidate.snapshot()
        allowed = (state.compliant_moves if state.turn == self.challenged_color
                   else tuple(move.uci() for move in self.opponent.compliant_moves()))
        return replace(state, compliant_moves=allowed,
                       challenge_satisfied=(self._monitor.satisfied and
                                            (not self.is_over or self.result.winner == self.challenged_color)))

    def submit_move(self, move):
        if self.is_over:
            raise RuntimeError("the game is already over")
        actor, other = ((self.candidate, self.opponent) if self._board.turn == self.challenged_color
                        else (self.opponent, self.candidate))
        outcome = actor.submit_move(move)
        if outcome.committed:
            # The same event is committed as OPP in the other controller.
            other.submit_move(move)
        self._resolve()
        return MoveOutcome(outcome.move, outcome.committed, self.result)

    def clone_for_search(self, clone):
        result = type(self).__new__(type(self))
        result.candidate = clone(self.candidate)
        result.opponent = clone(self.opponent)
        result.result = self.result
        result.rule_losers = self.rule_losers
        return result
